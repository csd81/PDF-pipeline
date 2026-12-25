# REFACTOR_STATE.md

**Last updated:** 2026-12-25

## Current Architecture

Canonical 3-stage linear DAG (`core/`, `pipeline/`, `quality/`, `kb/terminology/`, `ingest/`, `translate/`, `export/`, `ui/`, `benchmarks/`, `tests/` at repository root; no phase-numbered packages). `core/` holds only stateless primitives (26 modules); `pipeline/` holds stateful workflow (phase contracts, gates, orchestrator, publication, LLM adapters, QA, KB, review, CLI) and imports from `core/` one-way. `core/__main__.py` is a compatibility shim to `pipeline.cli.main`.

| Stage | Responsibility | Main outputs |
|---|---|---|
| `ingest` | Digital (`.md/.docx/.txt`) parse or PDF/TeX extraction → vision → reconciliation; strict reconstruction + independent OCR verification + source lock when enabled | `document_model.json`, `page_gate.json`, optional PDF `source.pdf`, `inventory.json`, `extracted.json`, `vision.json`, `reconciled.json`, `source_lock.json`, `locked/document_model.json`, `rich_text.json` |
| `translate` | Pre-analysis/translation, concurrent figure-label translation + proofreading QA (regression fallback to validated draft), human-review barrier | `translation.json`, `context.json`, `pre_translation.json`, `proofread_final.json`, `figures.json` + `figures/`, `review.tsv`, `final_approved.tsv`, `page_gate.json`; review queue `project/review/translate_human_review.tsv` |
| `export` | Target assembly, DOCX/Markdown, conditional target PDF, images, deliverable QA | `target_document.json`, `target.docx`, `source.md`, `target.md`, optional `target.tex`/`target.pdf`, `assets/`, `images/`, `page_gate.json` |

`pipeline/publication.py` (`publish_project` → `publish_release`) runs after all 3 stage gates pass and atomically publishes deliverables to `results/`.

## Key Decisions

- **Directory simplification:** legacy `p1_extract`–`p9_export` packages were merged into `ingest/`, `translate/`, and `export/`; root packages are unprefixed (`core`, `ingest`, `translate`, `export`). No legacy phase specs/fallbacks remain.
- **3-stage boundary = recovery/recompute/API-cost boundary;** stages communicate only through committed artifacts/manifests and zero cross-stage imports.
- **Fail-closed gates:** atomic commit, validator + QA + required artifact manifest, strict evaluator verdicts, finite/bounded scores.
- **Stage-level resume:** `PHASE_SPECS`/`PHASE_DEPENDENCIES` in `pipeline/phase_contract.py`; config keys owned by each stage `contracts.py`; `PhaseRequest.input_path()` supports `source_document`/`source_pdf`.
- **Zero heavy infrastructure:** no SQLite/FTS5/WAL; the centralized KB stores atomic rule TSVs plus `rule_candidates.json` (no raw sentence memory). Hungarian analysis is the cached deterministic suffix analyzer (no spaCy/HuSpaCy loading). Benchmark cache is JSON (`cache.json`).
- **Validation consolidation:** each stage owns one `validator.py` exposing structural validation and QA evaluation (`validate`/`evaluate` plus page-level and component helpers); `qa.py` is a thin re-export shim. Removed unused numeric max-flow/K/M helpers, `run_segment_phase`, duplicate reconstruction OCR verification, and bytecode/closure callable fingerprint reflection.
- **Runtime speedups:** proofreading semantic QA skips unchanged drafts (already judged in translate); PDF snapshots skipped unless vision caller actually needs them; reconstruction snapshots skipped without verification caller; visual similarity skipped unless configured; reflow layout uses binary search; extract ingest no longer rasterizes 18-DPI thumbnails.
- **Test speedups:** consolidated tests by phase under `tests/{core,ingest,translate,export,ui,integration,benchmarks}/`; offline fake TeX compiler preserves textblock geometry; HTTP test servers poll at 10ms; fsync skipped under pytest; session conftest fixes test import path.

## Current Implementation Summary

- **Pipeline core:** `ingest` → `translate` → `export`, `pipeline/orchestrator.py` ready-queue scheduler, mock/offline mode, budget/concurrency/tracked calls, publication/rollback, redaction.
- **Quality engine:** `quality/` deterministic validators + policy/scoring/routing; always-offline deterministic Hungarian analyzer; `pipeline/quality_adapter.py` quality adaptation.
- **Translation memory → rule-only KB:** shared `kb/terminology/*.tsv` rules (`glossary`, `domain_rules`, `accepted_variants`, `false_friends`, `dnt`, `style_rules`) plus `rule_candidates.json`/`rule_overrides.json`; human edits and verified escalations distill atomic rules only (never aligned sentence/bitext pairs). Supported rule types are `glossary`, `domain_rule`, `false_friend`, HITL-only `variant`, `dnt` (hyphenation + optional `a`/`az` article), and `style` (optional trigger, validated regex, or lemma matching). `KnowledgeDB` and TSV schema/I/O live in `pipeline/rule_distiller.py` (SSOT); `ui/knowledge_db.py` is a re-export shim. Auto-learn mode (`off`/`stage_only`/`auto_promote`) gates escalation wins on zero deterministic + zero semantic issues, requires 3 distinct segments to auto-promote, enforces add-only human-rule precedence and cross-table conflict staging (`hitl_required`), and injects context-filtered `kb_rules` (entry metadata, domain rules, variants, priority-ordered styles) into worker prompts. `settings.json` configures `gpt-6-luna` worker + `gpt-6.1-sol` strong model and CLI `auto_learn_mode: auto_promote`; the UI ignores that key and reads `ui_auto_learn_mode` (fallback `stage_only`). Finalize/export distills once in the resumed translate phase; override telemetry lives in `rule_overrides.json`. Legacy low-level `KnowledgeStore` JSONL utilities remain available offline but are disconnected from UI/translate learning.
- **Review studio (`ui/`):** zero-dep stdlib HTTP workbench with idle startup, drag/drop upload routed through `ingest` → `translate`, aligned queue/editor, candidate diffs, live deterministic validation, page snapshots, rule promotion + auto-resolve, tracked redraft/propagation, page stepper, canonical finalize/export, and headless CLI parity. Review backend logic lives in `pipeline/` (`rule_distiller.KnowledgeDB`, `rule_learning`, `validator_api`, `review_store`, `redraft`, `review_export`); `pipeline/cli.py` has no `ui` imports, and `ui/` keeps the server/job runner/page stepper/static frontend plus thin re-export shims for compatibility.
- **Benchmarks (`benchmarks/`):** 100-case EN→HU dataset, deterministic/full eval, metrics, JSON cache, sweep.

## Verification Status

- Full offline suite: **279 passed** (`python3 -m pytest -q`, ~9s).
- No network calls; fake compiler replaces Tectonic for all default tests.
- Mock pipeline completes all 3 stages for `.md/.txt/.docx/.pdf/.tex`; headless review/export lifecycle and Studio upload return `ready_for_review`/published deliverables.

## Outstanding Limitations / Risks

- Strict PDF/TeX source verification runs LaTeX reconstruction + OCR verification by default; use `--no-strict-lock` / `strict_source_lock: false` for fast unverified ingestion.
- Stage-level resume means any config/input change inside a stage re-runs that whole stage.
- Default budget admission permits one probe when no cost estimate exists; use `strict_budget_admission` or configure pricing.
- Factual substitution detection remains heuristic; use `semantic_evaluate_all` or sampling for scientific books.
