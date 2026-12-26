# Pipeline Contract

A strict, modular, translation-first document reconstruction and translation pipeline.

## 1. Core Pipeline (3-stage DAG)

Canonical linear stages: **`ingest` → `translate` → `export`**. No legacy phase packages exist.

| Stage | Responsibility | Key outputs |
|---|---|---|
| `ingest` | Digital `.md/.docx/.txt` parsing directly into canonical `DocumentModel`; `.pdf` extraction → vision → direct DocumentModel assembly | `document_model.json`, archived source, `inventory.json`, `extracted.json`, `vision.json`, `assets/` (multi-source: `sources/source_NNN/`) |
| `translate` | Pre-translation analysis, translation, concurrent figure-label translation and proofreading QA, regression fallback, human-review routing | `translation.json`, `context.json`, `pre_translation.json`, `proofread_final.json`, `figures.json` + `figures/`, `review.tsv`, `final_approved.tsv`, `bitext.tsv`; review queue `project/review/translate_human_review.tsv` |
| `export` | Target assembly, DOCX/Markdown, deliverable validation, publication staging | `target_document.json`, `target.docx`, `source.md`, `target.md`, `images/` |

Publication runs after all three stage gates pass: verify gates and deliverable hashes, write `summary.json`/`summary.md`, and atomically publish editable deliverables to `results/` with rollback on failure.

## 2. Architecture & Ownership

- **Zero cross-phase Python imports.** Phases communicate only through committed artifacts and stage records in `project/state.json` on disk.
- `core/` contains stateless primitives (config, I/O, execution, geometry, schema, text/TeX, formats, transport) and never imports from `pipeline/`, `quality/`, `ingest/`, `translate/`, `export/`, or `ui/`. `pipeline/` contains stateful workflows (contracts, gates, orchestrator, publication, LLM adapters, QA, KB, review, CLI) and imports from `core/` one way. `core/__main__.py` is a compatibility shim to `pipeline.cli.main`.
- Every phase exposes `phase` with `run(PhaseRequest) -> PhaseResult` and follows: read inputs → validate inputs → execute → validate output → run QA → atomic commit → record gate result.
- `pipeline/state.py` is the single stage-state/contract owner: canonical `project/state.json` records each stage, simplified linear orchestration, atomic staging, configuration fingerprints, gate reports, and `PHASE_SPECS`/`PHASE_CONFIG_KEYS` metadata. Shared key groups live in `core/config.py`.
- `REQUIRED_PHASE_OUTPUTS` in `pipeline/state.py` defines mandatory stage outputs; commit, resume, upstream validation, and publication enforce them. Never remove required descriptors or bypass state/output checks.
- `PhaseOrchestrator` owns ordering, barriers, concurrency limits, resume, and status. Records/results stay in canonical stage order; `failed_phase` follows stage order; it never imports private phase internals or synthesizes passing gates.
- Keep dependencies minimal, explicit, and acyclic; keep optional model/hardware backends behind service interfaces.

### Single Source of Truth

| Data | Authoritative owner |
|---|---|
| Source archive and canonical `DocumentModel` | `ingest` |
| Translation context/glossary, translated text, proofread text | `translate` |
| Translated figures | `translate` |
| Human overrides | `decisions.json` / reviewed TSV |
| Run state, gates, publication | Manifest, gate report, release summary |

## 3. Ingest & Source Lock

- Digital `.md/.txt/.docx` ingest parses directly to canonical `DocumentModel` and skips vision. `.pdf` runs native extraction, vision analysis, and direct DocumentModel assembly.
- PDF ingest assembles the canonical `DocumentModel` directly from native extraction plus single-pass vision regions. There is no source-lock file, LaTeX reconstruction, OCR verification, reconciliation pass, figure-caption geometry heuristics, image-layer label absorption, or `rich_text.json` pass. Figure translation uses explicit visual objects and labels only.
- Validate page geometry, IDs, reading order, numeric/protected/document fidelity, page correspondence, and lossless round-trip. Missing or invalid artifacts fail closed.
- Multi-source projects: `sources.json` records ordered source files; each source is ingested under `sources/source_NNN/` and merged into one sequentially paged model with remapped IDs/labels and an aggregate source lock. Duplicate source content is rejected by SHA-256.
- Protected kinds (code, equations, references) bypass translation dispatch and remain verbatim.

## 4. Gates, Integrity & Execution

- A `GateReport` contains `validator` and `qa` results. Only explicit `passed` passes; missing, failed, `needs_review`, `not_evaluated`, or exceptional results fail closed (`validation_failed`, exit code `1`).
- **Inter-phase barrier:** downstream phases consume only committed, validated upstream artifacts recorded in `project/state.json`. No partial handoffs.
- **Atomic commits:** write stage outputs in a temporary workspace, validate, then atomically replace committed artifacts; preserve the previous valid result on failure.
- **Resume:** per-stage config fingerprints plus input/output hashes in `project/state.json` determine reuse. Optional inputs track prior existence (deletion invalidates resume). A phase resumes only when its stage record/fingerprint and transitive ancestors are current; once a phase re-runs, dependent downstream phases lose resume for that run.
- **Metadata and logging:** stage records in `project/state.json` hold artifact identity/version/phase/schema/SHA-256/inputs/creation time. Log run state, timings, retries, API usage, costs, and blocking diagnostics to append-only project JSONL logs. Hash immutable inputs, committed outputs, and deliverables; never hash transient files.
- **Secrets and mock mode:** all diagnostics pass through centralized redaction; secrets never appear in artifacts, gate reports, logs, or CLI output. `mock_mode` is strictly offline: no automatic provider callables or network calls are constructed.
- **Concurrency and resources:** bound CPU/GPU/API work with configured workers and deterministic result ordering. Tracked provider calls share a run-scoped `provider_max_workers` semaphore and pass through budget admission, timeout/retry policy, redaction, and usage logging. Enforce pre-call budget admission, disk-capacity preflight, timeouts, transient-only retries, and budget ceilings; `BudgetExceededError` propagates. On interruption, stop scheduling new work and preserve committed results.

## 5. Translation, QA & Human Review

- **Context and terminology:** analyze segments before translation; classify translatable/protected content, extract named entities, and build the authoritative glossary/style context. Precedence: config glossary > terminology KB > optional bounded glossary mining. Workers receive read-only context, adjacent context, and compact per-segment `kb_rules`; no sentence memory or few-shot bitext is loaded from the central KB.
- **Translation:** preserve exact IDs, protected tokens, math/citations, numbers/units, named entities, and glossary terms. Contiguous prose is translated in tagged groups and mapped back by segment ID; invalid tags fall back to per-segment translation. Flagged/ambiguous segments may be escalated once to a strong model (`escalation_translator` / `--strong-model`); only strictly improved candidates are accepted. Unresolved flags go to human review and fail the stage closed.
- **Figures and proofreading:** figure-label translation and proofreading run concurrently after translation. Figures preserve non-linguistic content, label containment, readability, and source font metadata. Proofreading must not regress numbers, negation, protected tokens, or human decisions; regressions revert to the validated draft.
- **Deterministic hard gates:** IDs, reading order, content coverage, protected math/citations/links, exact numbers/signs/units/precision, named entities, terminology, and human decisions are non-negotiable. Human overrides bypass glossary/terminology gates while still enforcing numeric, math, protected-token, and negation checks.
- **Semantic QA and repair:** semantic evaluators return finite scores in `[0, 1]` and normalized verdicts (`passed` must be a real Boolean; `status` must be passing). Malformed/contradictory verdicts fail closed. Screening flags truncation/expansion and untouched source copies. Repairs are bounded, monotonic, deduplicated, and retain the best valid candidate.
- **Human review workflow:** emit a UTF-8 sentence-aligned 10-column review TSV (`alignment_id`, `source_object_ids`, `page`, `section`, `source_text`, `target_text`, `stage`, `qa_status`, `review_comment`, `proposed_target_text`). Human proposals in `decisions.json` or the TSV override AI output and are immutable constraints for downstream work. Partial multi-sentence proposals are ignored fail-closed; reviewed proposals are joined in sentence order.
- **Review studio and CLI parity:** the FastAPI/Uvicorn workbench (`python -m ui.server <project-or-input>`) exposes queue, item, live validate, save, revalidate, promote, redraft, propagate, finalize/export, and workspace routes; `pipeline.cli` provides matching headless commands (`run`, `ingest`, `translate`, `export`, `finalize`, `init`/`new`, `add`, `ui`). CLI defaults to strong-model fallback while the UI defaults to HITL review; `--resume` reapplies saved proposals and continues to publication.
- **Rule-only knowledge base:** project bitext remains in the project workspace; the central `kb/` holds only rule tables and candidate JSON. `pipeline/kb.py` owns terminology loading/hints, TSV promotion, conflict guards, and stateless rule distillation. Supported rule tables: `glossary`, `domain_rules`, `accepted_variants` (HITL-only), `false_friends`, `dnt`, and `style_rules`. Human edits auto-promote after 2 distinct segments; verified escalation wins require zero deterministic + zero semantic issues and 3 distinct segments under `auto_promote` (`stage_only` queues for approval). Auto-learn rules are add-only, never overwrite human entries, and cross-table conflicts stage as `hitl_required`.

## 6. Export & Publication

- Assemble all approved text, protected math, notes, structured tables, and translated figures by stable source ID; preserve table/note metadata. Export original and target Markdown with internal metadata/IDs stripped, relative image paths, linked TOC, and intact math/tables/notes.
- `target.docx` is produced via `python-docx` and validated as a DOCX containing `word/document.xml`; `final_approved.tsv` is part of the release. Export does not compile a target PDF.
- Deliverables must remain editable, unlocked, and unencrypted. Publication verifies gates and hashes, emits `summary.json`/`summary.md`, and atomically publishes to `results/` with rollback.

## 7. Testing & Scope Control

- Maintain focused unit, architecture, failure-injection, concurrency, offline mock-mode, and golden regression tests. Tests must not make network calls; use injected callables/fixtures.
- Preserve KISS, SoC, SSOT, DRY, fail-closed behavior, and minimal explicit abstractions. Keep production source under the 1 MB target; add complexity only for a concrete failure mode or contract requirement.
- **Out of scope:** GitHub release automation, hosted translation services, PDF reverse engineering/restoration, general code debugging, chart digitization, redaction, local GPU/COMET inference, vector databases, and batch orchestration.
