# REFACTOR_STATE.md

**Last updated:** 2026-12-24

## Current Architecture

9 dependency-scheduled phases plus orchestrator-driven publication:

| Phase | Responsibility | Main outputs |
|---|---|---|
| `p1_extract` | Ingest/archive source + native extraction | `source.pdf`, `inventory.json`, `extracted.json`, assets |
| `p2_vision` | Layout analysis / OCR | `vision.json`, snapshots |
| `p3_document` | Reconcile native+vision, build DocumentModel | `document_model.json`, reconciliation diagnostics |
| `p4_reconstruct` | Source LaTeX/PDF reconstruction | reconstruction TeX/PDF/assets |
| `p5_verify` | Independent verification, source lock, rich text | `source_lock.json`, locked model, `rich_text.json` |
| `p6_translate` | Glossary/context/translation/semantic QA | `translation.json`, `context.json`, `pre_translation.json`, review TSV |
| `p7_figures` | Figure label translation/rendering | `figures.json`, rendered figure assets |
| `p8_proofread` | Proofreading + linguistic/semantic QA | `proofread_final.json`, `final_approved.tsv` |
| `p9_export` | Target model, Markdown, LaTeX, PDF | target model, `target.tex/pdf`, `source.md`, `target.md`, images |

`p0_core/publication.py` (`publish_project` → `publish_release`) runs after all 9 gates pass and atomically publishes deliverables to `results/`.

## Key Decisions

- **Phase boundary = recovery/recompute/API-cost boundary;** phases are independently resumable and never import each other (artifacts + manifests only).
- **Fail-closed gates:** atomic commit, validator + QA + required artifact manifest, strict evaluator verdicts, finite/bounded scores.
- **Dependency-aware resume:** `PHASE_SPECS`/`PHASE_DEPENDENCIES` in `phase_contract.py`; config keys owned by each phase `contracts.py`.
- **Independent post-translate wave:** `p7_figures` and `p8_proofread` run concurrently; all tracked provider calls share one `provider_max_workers` semaphore and global budget admission.
- **Typed config SSOT:** `p0_core/config.py` owns config groups/defaults and key tuples.
- **DocumentModel SSOT:** `p3_document` builds it, `p5_verify` locks it, `p9_export` derives target artifacts; `p0_core/schema.py` owns kinds/table metadata.
- **Lean codebase:** production Python under 1 MB; shared helpers live in `p0_core`.

## Current Implementation Summary

- **Pipeline core:** p1–p9 phases, `p0_core/orchestrator.py` ready-queue DAG, mock/offline mode, budget/concurrency/tracked calls, publication/rollback, redaction.
- **Quality engine:** `p0_core/quality/` deterministic validators (structural, math, terminology, linguistic, consistency, layout) + quality policy/scoring/routing; `quality_adapter.resolve_hungarian_analyzer()` selects cached HuSpaCy (`auto`, default) or deterministic suffix fallback.
- **Translation memory:** central `kb/` (seed terminology TSVs + `knowledge.sqlite3` WAL/FTS5) with trust tiers, contrastive rejected drafts, cross-project learned examples, few-shot retrieval in p6, bulk bitext ingest (`.tsv/.jsonl/.tmx`).
- **Review studio (`review_ui/`):** zero-dep stdlib HTTP workbench with idle startup (no default TSV until project/upload), drag/drop upload (PDF/MD/TXT/DOCX), aligned queue/editor, candidate diffs, live deterministic validation, page snapshots, rule promotion + auto-resolve, live redraft/propagation (tracked), page stepper, finalize/export (`target.docx` via zero-dep OOXML, `target.md`, `summary.json/md`, central Tier-1 lock-in), and headless CLI parity for every studio endpoint (multi-format `--source`, `queue/show/validate/save/revalidate`, `promote/redraft/propagate`, `export-decisions/export`, `kb-stats`).
- **Benchmarks (`benchmarks/`):** 100-case EN→HU dataset (gold_clean, semantic_defects, math_structure, terminology_hu, repair_traps), deterministic/full eval, metrics, cache, sweep, analyzer selection.
- **Module layout:** `review_ui/{store,redraft,exporter,job_runner,knowledge_db,page_stepper,server,validator_api}.py`; `p6_translate/prose_groups.py`; `p0_core/quality/{terminology_kb,morphology,terminology}.py`; shared helpers `iter_jsonl_objects`, `flatten_table_rows`, `MATH_SYMBOL_RE`, `row_segment_ids`/`sentence_order`; shared CLI provider args/config in `p0_core/llm.py`.
- **Recent hardening:** Hungarian ordinal refs & locale normalization, non-* negation cues, pure mock-mode gate exemption, promotion auto-resolve, prose few-shot merge, digital export pre-QA gate + summaries, contrastive draft preservation on finalize, tracked redraft/propagate, strong-model endpoint inheritance, function decompositions, `target.docx` generation/validation/publication in p9 + publication, p6 table-cell repair, idle Studio startup, strict UTF-8/integer HTTP input guards, benchmark `<document>` issue retention, benchmark severity matching, AGENTS/release script sync; coordinate-origin/rotation hardening across p1–p7, protected math extraction, vector fallback verification, reading-order Markdown/DOCX export, deterministic Hungarian morphology/plural terminology matching, p6 table escalation/override handling, and two-column spanning layout anchors.

## Verification Status

- Full offline suite: **231 passed** (`python3 -m pytest -q`, ~53s).
- Tests use injected callables/fake judges; no network calls. Real Tectonic tests remain separate.
- Mock pipeline completes all 9 phases and publishes `target.docx`; mock studio upload returns `ready_for_review` with a review TSV.
- Embedded UI JS passes `node --check`; production Python under 1 MB target.
- `workspaces/` and `kb/` are runtime-only and git-ignored; no generated locks/learned files should be committed.

## Outstanding Limitations / Risks

- Default budget admission permits one probe when no cost estimate exists; use `strict_budget_admission` or configure pricing to enforce strict pre-request admission.
- Real Tectonic integration tests are not isolated into a separate suite; `tests/_fixtures.py` covers offline paths.
- Benchmark dataset is a starter 100-case suite; threshold calibration against expert human judgments is still needed (deterministic baseline data available from `benchmarks.runner`).
- Semantic judge outputs are not cached/reused between p6 and p8 for unchanged segments.
- Factual substitution detection remains heuristic; use `semantic_evaluate_all` or sampling for scientific books.
- Shared quality package retains some large functions and optional/dead exports intentionally left unchanged.
