
# Pipeline Contract

A strict, modular, translation-first reconstruction and translation pipeline.

## 1. Core Pipeline (`p1_extract` – `p9_export`)

| Phase | Operations | Required Validation & QA |
|---|---|---|
| `p1_extract` | Archive immutable source PDF; build page inventory; extract native text, geometry, fonts, images, and embedded assets | Readability, page count, source SHA-256; schema, geometry, font/asset inventory, page coverage; fail cleanly on encrypted PDFs |
| `p2_vision` | Render original page snapshots and run vision analysis | Schema, page correspondence, detected elements |
| `p3_document` | Reconcile native extraction against vision; build canonical `DocumentModel` with stable object IDs and reading order | Complete content coverage; block unresolved discrepancies; unique IDs, ownership, bounds, lossless JSON round-trip |
| `p4_reconstruct` | Generate original-language LaTeX/PDF reconstruction (single primary engine) | Source integrity, compilation, textual/structural fidelity |
| `p5_verify` | Independently verify reconstruction against original; write `source_lock.json` and ID-tagged source rich text | Vision/OCR verification, then freeze source model and hashes; lossless ID, order, and protected-content round-trip |
| `p6_translate` | Run pre-translation analysis (glossary/NER/context), then translate segments | Exact IDs, protected content, terminology, semantic QA |
| `p7_figures` | Translate figure/diagram labels and render updated assets | Ownership, geometry/fit, protected values, visual/text QA |
| `p8_proofread` | Proofread translated text for terminology, drift, grammar, and academic style | Terminology/no-drift gate, protected content, linguistic QA, proofreading regression check |
| `p9_export` | Assemble target model; conditionally compile target LaTeX/PDF; export clean bilingual Markdown with images/links/TOC | Mandatory assembly/export QA; conditional PDF/layout/OCR gates if enabled; text completeness, stripped metadata, valid links/images |

Publication is performed by the orchestrator after all required phase gates pass: it verifies gates and deliverables, writes `summary.json`/`summary.md`, and atomically publishes `results/` with rollback.

---

## 2. Architecture & Ownership

### Independent Phase Packages
Each phase is an independently executable package with **zero inter-phase Python imports**:

```text
p0_core/          # Shared schemas, Phase protocol, gates, storage, LLM adapters, logging
p1_extract/ ... p9_export/
    phase.py
    contracts.py
    implementation.py
    validator.py
    qa.py

```

* Phases communicate exclusively through versioned artifact contracts on disk.
* Every phase implements the uniform `p0_core` interface:
```python
class Phase(Protocol):
    def run(self, request: PhaseRequest) -> PhaseResult: ...

```


* Lifecycle per phase: `Read inputs → Validate inputs → Execute → Validate output → Run QA → Commit atomically → Record gate result`.
* Phase `contracts.py` owns its configuration surface: `PHASE` plus `CONFIG_KEYS: tuple[str, ...]`, composed from shared key groups in `p0_core/config.py`. `p0_core/phase_contract.py` dynamically loads these declarations into `PHASE_CONFIG_KEYS` for config fingerprints and resume checks.
* `REQUIRED_PHASE_OUTPUTS` in `p0_core/artifact_contract.py` defines mandatory per-phase manifest outputs (including `page_gate`); commit, resume, upstream validation, and publication enforce their presence and hashes.
* The central orchestrator owns phase ordering, inter-phase barriers, concurrency limits, and final status. It never imports private phase internals or synthesizes passing gates.
* **Dependency-driven concurrent schedule:** `PHASE_SPECS` is the source of truth for the phase DAG. After `p3_document`, the `p4_reconstruct -> p5_verify` branch runs concurrently with `p6_translate -> p8_proofread` (`p6_translate` reads `document_model.json` directly from `p3_document`, not `p5_verify/rich_text.json`); `p7_figures` waits for `p5_verify` and `p6_translate`, and `p9_export` explicitly requires `p5_verify`, `p7_figures`, and `p8_proofread`. The orchestrator uses a dependency-driven ready-queue scheduler (`ThreadPoolExecutor` + `FIRST_COMPLETED`): every phase whose dependencies are satisfied is submitted immediately, failed phases block only their own dependents, sibling branch commits remain atomic and resumable, and records/results are emitted in canonical `CONTRACT_PHASES` order with `failed_phase` chosen by phase order. A run-scoped global `provider_max_workers` semaphore caps total in-flight tracked provider calls across concurrent phases and is released at run end.
* Keep dependencies minimal, explicit, and acyclic. Keep optional model/hardware backends behind service interfaces.

### Single Source of Truth

| Data | Authoritative Owner |
| --- | --- |
| Original document | Immutable source PDF (`p1_extract`) |
| Original representation | Locked `DocumentModel` + `source_lock.json` (`p3_document` / `p5_verify`) |
| Translation context & glossary | Versioned context artifact (`p6_translate`) |
| Translated text | ID-keyed translation document (`p6_translate`) |
| Translated figures | ID-keyed figure translation assets (`p7_figures`) |
| Proofread content | Validated proofread document (`p8_proofread`) |
| Human overrides | Versioned `decisions.json` / reviewed TSV |
| Run state & gates | Authoritative gate manifest and run summary |

Shared infrastructure ownership in `p0_core`: `artifact_contract.py` (manifest + `REQUIRED_PHASE_OUTPUTS`), `config.py` (typed config groups and key groups), `phase_contract.py` (`PhaseSpec`/`PHASE_SPECS` source of truth for versions, dependencies, and parallel wave groups plus dynamic `PHASE_CONFIG_KEYS`), `phase_helpers.py` (atomic commit, segment phase lifecycle), `budget.py`/`execution.py` (usage ledger, admission, retries, global concurrency, tracked provider calls), `llm_transport.py` (HTTP transport, wire payloads/parsers, provider profiles/pricing, `chat`) with `llm.py` (prompts and protocol-compliant adapters), `schema.py` (kinds + table/note metadata copy), `geometry.py`, `text_utils.py`, `tex_utils.py`/`tex_compiler.py`, `terminology_loader.py`, `quality_adapter.py` (quality gate/evaluator adaptation), and `publication.py`.

---

## 3. Translation-First Delivery & Conditional PDF

* **Primary deliverables:** Independently verified, proofread translation, searchable bilingual sentence-aligned TSV, and clean bilingual Markdown with images and linked TOC.
* **Conditional PDF (`p9_export`):** Target LaTeX/PDF rendering uses a single primary engine (e.g., Tectonic) and is selected based on layout feasibility, fonts, and budgets.
* Record PDF status explicitly in the release manifest: `published`, `not_feasible`, `not_requested`, or `failed`.
* If PDF rendering is infeasible and not strictly required, omit the PDF deliverable and complete the mandatory assembly, Markdown, and TSV release.
* If a run explicitly requires PDF and PDF gates fail, the run fails (`validation_failed`), while verified Markdown and TSV remain preserved.


* **Editable outputs:** Final user-facing Markdown, TSV, LaTeX, and PDF deliverables must remain editable, unlocked, and unencrypted.

---

## 4. Gates, Integrity & Execution

### Fail-Closed Gates & Barriers
- A `GateReport` contains `validator` and `qa` results. Only explicit `passed` passes; missing, failed, `needs_review`, `not_evaluated`, or exceptional results fail closed (`validation_failed`, exit code `1`).
- **Inter-phase barrier:** downstream phases consume only committed, validated upstream manifests. No streaming or partial handoffs.
- **Per-page hard gates:** page-oriented phases persist `page_NNN.json` with page status and object diagnostics. A failed or missing page blocks the phase; document averages cannot override page failures.
- **Atomic commits:** stage outputs in a temporary workspace, validate, and atomically replace committed artifacts. Preserve the previous valid result on failure.
- **Required outputs:** each phase manifest must contain its `REQUIRED_PHASE_OUTPUTS` descriptors with valid files and hashes; missing/tampered descriptors fail resume, upstream validation, commit, and publication.
- **Explicit phase versions:** `PHASE_VERSIONS` and per-phase `CONFIG_KEYS` configuration fingerprints participate in resume decisions. Optional inputs track previous existence so deleted files invalidate resume. `PHASE_DEPENDENCIES` defines the declarative phase graph; `phase_ancestors()` supplies transitive closure and a phase resumes only when its own manifest/fingerprint and all transitive ancestors are current.
- **Downstream invalidation:** once any phase re-runs, downstream resume is disabled for that orchestration run for phases depending on it. Independent parallel sibling branches (`p7_figures` / `p8_proofread`) may still resume or commit independently; a failed branch leaves the successful sibling committed for subsequent `--resume` runs.

### Metadata, Hashing & Observability
- Record minimal artifact metadata in manifests: `artifact_id`, `version`, `phase`, `schema_version`, `sha256`, `inputs`, `created_at` (UTC ISO 8601).
- Hash immutable inputs, the source lock, committed phase outputs, and final deliverables. Do not hash transient temporary files.
- Use append-only project JSONL logs for run state, timings, retries, API usage, and blocking diagnostics.
- All log writes pass through centralized secret-value redaction at the logging boundary. Gate reports, exception records, CLI/returned diagnostics, and `run.jsonl` must never contain credentials.
- Log provider, model name/version, prompt version, token usage, latency, estimated/actual cost, unknown-cost markers, and cache hits per API call.
- Mock mode is strictly offline: no automatic provider callables are constructed when `mock_mode` is enabled (even if `LLM_MODEL` is present), and CLI mock mode skips provider construction.

### Concurrency & Resource Safety
- Bound CPU, GPU, and API concurrency via configuration with immutable per-worker inputs and deterministic result ordering. `cpu_max_workers` parallelizes independent page/figure/quality work (p1_extract, p2_vision, p5_verify, p4 OCR QA, p7 figure rendering, p9 reflow/PDF inspection/markdown export, and quality-adapter chunks); `provider_max_workers` bounds semantic judge/back-translation batches and phase provider calls. All tracked provider calls acquire a shared run-scoped `provider_max_workers` semaphore before budget admission so concurrent phases cannot exceed the global API cap; semaphore state is released when the orchestration run ends.
- Enforce pre-call budget admission with estimated in-flight cost, a single first-call probe estimate (`strict_budget_admission` refuses calls when no conservative estimate is available; incomplete/empty pricing, invalid provider costs, and zero budgets reject admission), conservative request-size input estimation, retry-inclusive estimates, provider-reported-cost precedence, 12-decimal internal accounting, blocked unestimated probes, unknown-billing and uncertain-retry reservation retention, incremental persisted ledger accounting, bounded/streaming consumer submission, and shared cancellation when a budget is exhausted. Usage summaries report unknown-cost calls separately (`cost_unknown_calls`/`unknown_cost_calls`). `BudgetExceededError` must propagate rather than be swallowed.
- Enforce disk-capacity preflight before archiving and before TeX compilation.
- Enforce timeouts, transient-only retries with backoff, and cost/budget ceilings. On interruption or resource limits, stop scheduling new work, preserve committed results, and exit cleanly for resumption.

---

## 5. Content Fidelity & Quality Rules

### Deterministic vs. Probabilistic QA

**100% Exact (Hard Deterministic Gates):**
- Object IDs, reading order, and content coverage (no silent truncation; check provider finish reasons and token limits).
- Protected mathematics, citations, reference anchors, and cross-links.
- Exact numerical values, signs, units, precision, and table/matrix associations (locale formatting permitted only when value and precision are unchanged).
- Named entities (personal/author names, proper names, diacritics, initials; valid target-language inflection allowed on exact stems).

**Probabilistic QA (Triaged Gates):**
- Vision/OCR recognition, semantic equivalence, and linguistic fluency use independent evaluators where practical.
- When native extraction and vision disagree on mathematics, **vision takes precedence**, subject to verification.
- PDF verification applies page correspondence, per-page numeric multisets, context-aware numeric checks using explicit source/target locales (Hungarian decimal commas vs English separators, unique matching PDF blocks, ordered number sequence per page), one-to-one repeated-object text occurrence coverage, math-symbol/superscript checks, protected/math token checks, figure-reference checks, diacritic/glyph checks, and layout validation before fuzzy text acceptance (fuzzy threshold 0.95).
- Independent semantic evaluation supports structured bilingual judging with adequacy/completeness/terminology/fluency and critical/major/minor issues. High-risk segments (polarity/relation/quantifier changes, protected-token issues, numeric/terminology risks) are prioritized; optional deterministic sampling is supported.
- Documented visual layout edge cases permit at most 1% deviation on predefined metrics; never applies to text, math, or numbers.
- Unresolved evaluator disagreements route to bounded repair or human review rather than silent acceptance.

### Semantic Risk & Repair Policy
- Opposite-meaning and relation risk cues (increase/decrease, greater/smaller, before/after, negation, quantifiers, etc.) are risk indicators, not rigid replacement rules; they route segments to independent evaluation.
- Numeric/math/protected/terminology/human-decision constraints are deterministic and non-negotiable.
- Automatic repair is bounded (default two attempts), monotonic (candidates must strictly improve issue criticality/count), deduplicated, and preserves the best valid candidate. Proofreading must not regress numbers, negation, or protected tokens relative to the translated draft.
- Unresolved critical issues route to manual review or fail the gate; they never publish silently.

### Bidirectional Language Support
- Source and target languages (e.g., `en → hu`, `hu → en`) are explicit run configuration recorded in manifests, prompts, and cache keys. All NLP, typography, and QA checks adapt to the configured target language.

---

## 6. Translation, Proofreading & Human Overrides

### Pre-Translation Analysis & Context (`p6_translate`)
- Before translating segments, run a validated analysis pass to classify translatable vs. protected content, extract named entities, and build the authoritative document glossary and style context.
- Terminology precedence: config glossary > terminology knowledge base > automatically mined document glossary. Automatic glossary mining is optional and bounded by character/term limits; malformed/unrelated entries are filtered. Human-promoted entries from the review workbench feed these same tables/glossary on subsequent runs.
- Workers receive the read-only glossary/context, adjacent-page context (for cross-page sentences, continuations, tables, and notes), and up to `few_shot_max_examples` retrieved human-approved translation examples (`few_shot_examples`).

### Translation & Proofreading QA (`p6_translate` – `p8_proofread`)
- `p6_translate` verifies exact ID mapping, protected content, glossary compliance, numeric/mathematical fidelity, and semantic fidelity. Before translation, contiguous prose segments are assembled into sentence/paragraph units (including cross-page continuation seams) with protected segment tags; the completed translation is mapped back to the original tagged segment IDs, falling back to per-segment translation if tags are not preserved. A gap in source indices ends the group. Group requests include protected tokens, entities and glossary matches from every member and use the surrounding context outside the group. Empty segments, stray markers, nested tags and noncanonical tag IDs trigger individual translation. Prose is translated first against the prepared glossary, followed by remaining headings/captions/table cells. Reverse translation and structured semantic evaluation are available as targeted/configured checks. Selectively flagged/ambiguous segments (deterministic or semantic QA issues) may be escalated once to an optional stronger model (`escalation_translator` / `--strong-model`, with optional independent provider/base URL/API key/API surface via `--strong-provider`, `--strong-base-url`, `--strong-api-key-env`, `--strong-api`) with the validation issues attached; only candidates that improve the issue rank are accepted. Remaining unresolved flagged segments are emitted per aligned sentence to `project/review/p6_translate_human_review.tsv` (10-column review TSV, `needs_review` status/comment); humans provide corrected `proposed_target_text` via `--review-tsv` or `decisions.json`, and the phase remains fail-closed until resolved. With `--human-fallback strong` (testing mode) unresolved flagged segments fall back to the configured strong model, whose output is persisted as an authorized decision override; `--strong-model` also upgrades the semantic judge and reverse translator so the fast worker model only performs first-pass translation.
- `p7_figures` translates figure labels using the same glossary, verifying containment, readability, and non-linguistic preservation. Missing native figure labels are derived from native text blocks inside figure regions. OCR/vision text inside an embedded figure image belongs either to the image layer (attached as figure labels and removed from standalone text objects) or to the text layer, never both; translated labels replace the original label regions when re-rendered. Source font sizes, font families (serif/sans/narrow/mono mapped to metric-compatible Liberation faces with DejaVu fallback), and bold/italic metadata are preserved where available in source reconstruction and target styling.
- `p8_proofread` enforces terminology/no-drift compliance, grammar, academic register, and natural target-language flow without altering verified facts or protected tokens. It passes through protected segments and structured table translations unchanged; custom evaluator failures (`passed: false` even with empty issues) fail closed.
- When both `p7_figures` and `p8_proofread` are required in the canonical contiguous phase window, they execute concurrently as an independent wave; records/results remain in canonical phase order, a failure in one branch does not cancel the sibling atomic commit, `failed_phase` is chosen by phase order, and `--resume` reuses the successful branch. All tracked provider invocations share a run-scoped `provider_max_workers` semaphore so total in-flight API calls never exceed the configured cap across concurrent phases.
- Semantic evaluator scores must be finite and in `[0, 1]`; invalid/NaN scores fail closed. Evaluator verdicts are normalized strictly: when supplied, `passed` must be a real Boolean and `status` must be a passing string; malformed/contradictory verdicts such as `"passed": "false"` or `passed: true` with `status: needs_review` fail closed. An explicit evaluator rejection (`passed: false` / `status: failed`) is preserved by provider adapters and always produces `semantic_evaluator_failed`, even when its issue list contains only minor items.
- Character-based length heuristics are used for omission/expansion screening, with very short segments exempt.

### Bilingual Review TSV & Protected Human Decisions
- Generate a searchable UTF-8 sentence-aligned bilingual TSV (`alignment_id`, `source_object_ids`, `page`, `section`, `source_text`, `target_text`, `stage`, `qa_status`, `review_comment`, `proposed_target_text`).
- `p6_translate` also writes an optional candidate sidecar (`project/review/p6_translate_candidates.json`) for flagged segments with distinct drafts labelled `Worker Draft`, `Repair #<n>`, and `Strong Model`; it is removed when no segments remain flagged.
- Local browser review workbench (`review_ui/`): a zero-dependency stdlib `ThreadingHTTPServer` bound to `127.0.0.1` (`python -m review_ui.server --project <workspace>`) serves a single-page queue/editor showing each flagged sentence with aligned source/target text, live deterministic validation (numbers, protected tokens, glossary, hard QA, negation), candidate word-diff compare/select, adjacent context, PDF page snapshots, and an optional `decisions.json` export. Saves update `proposed_target_text` atomically under `locked_path()`; generated artifacts are read-only inputs to the workbench.
- Knowledge DB promotion (`review_ui/knowledge_db.py`): every non-empty save auto-logs the reviewed `(source_en, draft_hu, approved_hu, issues, page)` record to `learned_v1.jsonl` (deduplicated, atomic locked write). The inline promotion bar (`+ Glossary`, `+ Allow Variant`, `+ False Friend`; `POST /api/promote`, `GET /api/knowledge-stats`) appends/updates `glossary.tsv`, `accepted_variants.tsv`, or `false_friends.tsv` using the same schemas consumed by `TerminologyKnowledgeBase.from_directory()`; `--terminology-dir` and `--learned-jsonl` override default locations. Promoted rules take effect on the next page/wave/resume without code changes.
- Live in-session feedback: after a promotion, `POST /api/promote` immediately re-validates all pending TSV rows against the updated terminology directory and reports `revalidation.now_clean_ids` (`POST /api/revalidate` also available; live `/api/validate` uses the same terminology directory). On demand, the UI **Re-draft with KB** button (`POST /api/redraft`) calls the translator configured with server `--model`/`--provider`/`--base-url` using the latest Knowledge DB glossary plus centralized FTS5 memory (falling back to `learned_v1.jsonl`) few-shot examples, validates the result, and stores it as a `Live Redraft (KB)` candidate in `p6_translate_candidates.json` without modifying the TSV until the reviewer saves it. No automatic provider spend occurs on save or promote. Review-server requests snapshot the active workspace store once and workspace switches are lock-protected; background upload jobs report the failing phase and issue codes instead of silently presenting a stale TSV.
- Forward propagation (`POST /api/propagate`, UI **Propagate Fix**): selects remaining pending rows affected by a just-approved item or promoted rule (matching source term, forbidden target phrase, or token-overlap similarity with the approved source sentence), re-drafts them in parallel with `run_bounded` using the updated glossary + learned examples, stores `Propagated Fix (KB)` candidates, and optionally auto-applies only candidates that pass live deterministic validation (`auto_apply_clean`). Unrelated pending rows stay untouched.
- Strict page-by-page driver (`review_ui/page_stepper.py`, `python -m review_ui.page_stepper --source-pdf ... --pages ...`): runs upstream phases and `p6_translate` for the growing page window (`[page 1]`, `[page 1, 2]`, ...), stops at a human-review barrier when `p6_translate` flags rows (launching the local review workbench and waiting until all pending rows are saved), exports reviewed proposals to `decisions.json`, and locks each completed page's approved translations into `decisions.json` + `learned_v1.jsonl` before starting the next page. Locked pages are reused verbatim when the Knowledge DB changes while the next page translates with the updated rules and few-shot memory. After selected pages complete, `p7_figures`–`p9_export` and publication run unless `--skip-export` is used; review handlers are injectable for offline tests.
- Reviewed-TSV proposals for a segment split into multiple sentence rows are joined in row order only when every row for that segment has a proposal; partial proposals are ignored fail-closed.
- `p6_translate` loads approved examples from `learned_v1.jsonl` (configurable via `learned_jsonl`, bounded by `few_shot_max_examples`, default 3) and attaches the top token-overlap matches per segment as `few_shot_examples` (Jaccard over alphanumeric tokens, exact matches and human-edited pairs prioritized). The translation prompt payload includes these approved past translations so earlier human corrections guide later pages/waves. `learned_*.jsonl` files are excluded from benchmark-case dataset validation because they use the few-shot memory schema.
- Authorized human edits (via `decisions.json` or edited TSV) take precedence over AI outputs in every phase.
- Downstream workers and retries must treat approved human decisions as immutable constraints and never overwrite them. When a global terminology decision changes, invalidate and re-run affected segments and downstream exports.

### Central Knowledge Home, Bulk Bitext & Multi-Format Studio
- **Central Knowledge Home (`p0_core/knowledge_home.py`):** One persistent home (default `<repo>/kb`, overridden by `PIPELINE_KB_DIR` or config `kb_dir`/`knowledge_db_path`) holds global `terminology/*.tsv` and `knowledge.sqlite3` (WAL mode, FTS5 `unicode61` external-content table with insert/update/delete triggers). First-run `ensure_kb_home()` seeds the central terminology directory from the built-in TSVs. `terminology_loader.kb_dir()` uses explicit `terminology_dir`, then configured/env central KB, then an existing `<repo>/kb/terminology`, then built-ins. Read-only path resolution never creates a Knowledge Home on disk.
- **FTS5 translation memory:** `KnowledgeStore` upserts by `(source_en, domain)` with `trust_tier` (`1` human-reviewed, `2` curated gold, `3` bulk aligned bitext); lower-trust writes never overwrite higher-trust rows. `retrieve_few_shot()` uses FTS5 BM25 with exact-match first, then trust tier, then relevance, and returns contrastive `rejected_draft` for edited human examples. `record_examples_batch()` bulk-upserts in one transaction; existing databases migrate `trust_tier` in place; `import_jsonl()` migrates JSONL memories; `stats()` reports totals and per-tier counts.
- **`p6_translate` integration:** `retrieve_central_few_shot()` queries the central FTS5 store first and falls back to configured `learned_v1.jsonl`; `kb_dir` and `knowledge_db_path` join p6 config/fingerprints. Review saves write both the JSONL audit record and the central SQLite memory tagged with `project_id`; promoted rules write central terminology TSVs.
- **Bulk bitext importer (`python -m p0_core.kb_ingest`):** Accepts `.tsv`, `.jsonl`, or streaming `.tmx` files/folders and applies deterministic admission filters before batch upsert: emptiness, min/max length, untranslated copy, length ratio, LaTeX math preservation, numeric equality, and optional EN↔HU negation polarity. Supports `--domain`, `--trust-tier {1,2,3}`, `--batch-size`, `--allow-negation-mismatch`, and `--dry-run`.
- **Multi-format ingest (`p0_core/multiformat_ingest.py`):** `.md` (headings, paragraphs, pipe tables, fenced code, display math, figure placeholders), `.txt`, and `.docx` (stdlib `zipfile` + WordprocessingML paragraphs/headings/tables with XML size and DTD/entity guards) normalize into the canonical `DocumentModel`; `seed_digital_document_artifacts()` commits `p3_document` so `.md`/`.txt`/`.docx` skip vision/reconstruction and enter `p6_translate`. Protected kinds (code/equation/references) bypass translator dispatch and stay verbatim. PDFs use the normal `p1`–`p6` path.
- **Drag-and-drop studio (`review_ui/server.py`, `review_ui/job_runner.py`, `review_ui/static/index.html`):** `POST /api/upload` (base64 JSON, 50 MB body cap) validates extension and creates an isolated workspace under the workspaces directory; `UploadJobRunner` runs ingest → draft → QA asynchronously, `GET /api/job/<id>` reports stage/status, and the server switches its store/queue to the new workspace TSV when ready. The UI provides a full-window drag/drop overlay, upload button, and live job banner. `--project` is optional in studio mode and `--kb-dir` targets a custom central Knowledge Home; when `--model` is supplied the server builds full tracked pipeline providers so PDF uploads and live redraft both work. Studio CLI accepts the same provider/strong-model options as the main CLI (`--provider`, `--base-url`, `--api-key-env`, `--api`, `--service-tier`, `--effort`, `--strong-model`, `--strong-provider`, `--strong-base-url`, `--strong-api-key-env`, `--strong-api`, `--max-output-tokens`) via shared `p0_core.llm.add_provider_args()` / `build_provider_config()`, and `pipeline_config` includes the resolved `kb_dir` plus strong-model callables for upload drafting and live redraft.
- **Finalize & export (`POST /api/export`, `GET /api/download/<filename>`, UI **Finalize & Export**):** `ReviewStore.finalize_and_export()` refuses to finalize while flagged TSV rows remain unresolved, exports reviewed proposals to `decisions.json`, assembles the target document from committed `p3_document`/`p6_translate` artifacts and human decisions, and writes deliverables under `results/`. Digital-only workspaces export `target.md`, `source.md`, `final_approved.tsv`, and `target.docx` directly; full PDF workspaces (with `p5_verify/source_lock.json`) run the remaining phases through publication and fail closed with the failing phase/issue codes instead of silently falling back to a draft export. Only approved segments (`passed` rows or human-proposed/decision segments) are batch-locked into central `kb/knowledge.sqlite3` as `trust_tier=1`; `stats`/`locked_examples` report the result. Downloads are restricted to safe basenames directly under `results/` (path traversal and header-unsafe names rejected with 400).
- **Zero-dependency DOCX export (`p0_core/docx_export.py`):** `render_docx_bytes()`/`export_docx()` serialize a canonical `DocumentModel`/`target_document` into minimal OOXML using stdlib `zipfile` (title/heading/paragraph/table styles, notes section, XML-illegal control/surrogate stripping, atomic write). Output round-trips through `multiformat_ingest.ingest_to_document_model()`.
- **Production Hungarian analyzer (`p0_core/quality_adapter.py`):** `resolve_hungarian_analyzer(mode, model_name)` is `lru_cache`d and shared by production QA, `p6_translate`/`p8_proofread` config (`hungarian_analyzer`, `huspacy_model`), and the benchmark adapter. `auto` (default) uses HuSpaCy (`hu_core_news_lg`) when installed and falls back to the deterministic offline suffix stripper; `huspacy` fails fast if unavailable; `deterministic` forces the offline analyzer. Both `TerminologyValidator` and `ChapterConsistencyAnalyzer` (including chunked-consistency merge) use the same resolved instance.
- **Review-knowledge audit hardening:** re-locking an existing human-edited pair through `KnowledgeStore` batch upserts or `finalize_and_export()` preserves `draft_hu`/`was_edited` (finalize supplies the original machine draft from `translation.json`), so contrastive `rejected_draft` memory survives finalization. Live `redraft_item()` and `propagate_fixes()` route translator calls through `invoke_tracked_callable(..., phase="review_redraft", config=server.pipeline_config)`, giving them usage logging in `project/logs/run.jsonl`, budget admission, retry/timeout policy, secret redaction, and the shared provider semaphore. `--strong-model`/`--strong-api` on the same provider as the main model inherit the main custom `base_url` and `api_key_env` instead of reverting to provider profile defaults.
- **Modular boundaries:** `review_ui/store.py` owns TSV/queue/candidate/decision storage and delegates live re-drafting/propagation to `review_ui/redraft.py` and finalization/export to `review_ui/exporter.py`; `p6_translate/prose_groups.py` owns prose assembly and tagged group translation (implementation.py keeps private aliases for compatibility); `p0_core/quality/terminology_kb.py` owns immutable terminology tables/loaders and `morphology.py` owns analyzers/suffix helpers while `terminology.py` remains the validator + re-export facade; `p0_core.review_tsv.row_segment_ids()`/`sentence_order()` are the SSOT row helpers used by `decisions.py`, store, and exporter (multi-sentence rows join in `:s<N>` order even when TSV rows are out of order).
- **QA false-positive and Studio workflow hardening:** `StructuralValidator`/numeric validation normalize locale case (`EN`/`HU`), recognize Hungarian ordinal reference suffixes (`(9)-es egyenlet`, `1. és a 2. egyenlet`), and treat `1.500` in Hungarian target as 1 500; `NEG_EN_RE` recognizes `non-*` prefixes and `negation_mismatch` normalizes language codes. In pure mock skeleton mode (`mock_mode` with no translator callable), `p6_translate` skips translation-fidelity gates and `semantic_evaluator_missing` so offline Studio uploads open a review queue; `mock_mode` never emits `semantic_evaluator_missing`. Promoting a rule revalidates pending rows and marks newly deterministic-clean rows resolved (`POST /api/promote` returns `queue_stats`); stitched prose groups merge/deduplicate `few_shot_examples` from all members (bounded by `few_shot_max_examples × group size`); digital direct export writes `results/summary.json` + `summary.md` and exposes them through `/api/download/`.

---

## 7. Export & Publication (`p9_export` + orchestrator publication)

- **Target Assembly (`p9_export`):** Assemble all approved text, protected math, notes (footnotes/sidenotes kept distinct from prose), structured tables, and translated figures by stable source ID. Preserve table row/cell metadata and note metadata through the model; apply cell-level translations.
- **Conditional Target PDF (`p9_export`):** When enabled, generate safe target LaTeX (shell escape disabled), allow a default 25% text-expansion planning budget while preserving main layout, verify target font/diacritic coverage (e.g., Hungarian `ő`/`ű`) and table/label fit (no clipping/overlap), and run independent OCR/extraction verification on the compiled PDF. Complex/vector-ruled source equations may use cropped vector PDF fallback assets when target math is unchanged. Compiler injection resolves `target_pdf_compiler` first and falls back to `tex_compiler`, with both keys participating in p9 resume fingerprints.
- **Clean Bilingual Markdown (`p9_export`):** Export original and target clean Markdown with all internal IDs/metadata stripped, relative image paths, linked TOC, and intact math/tables/notes. Verify paragraph and image alignment against the approved models.
- **Publication (`p0_core/publication.py`, invoked by the orchestrator):** After all 9 phases pass, verify all required phase gates and deliverable hashes, generate `summary.json` and `summary.md` (document stats, timings, API usage/costs, discrepancies), and atomically publish editable deliverables into `results/` with rollback on failure. Publication exceptions are caught by the orchestrator, redacted, reported as structured `publication_exception` failures, and abandoned staging directories are discarded.

---

## 8. Testing & Scope Control

- **Testing:** Maintain focused unit, architecture (behavioral `Phase.run()` interface, per-phase `CONFIG_KEYS` contract ownership, zero cross-phase imports, parallel-wave dependency independence), failure-injection (gate blocking, atomic rollback, truncation, credential redaction, human-override protection, deleted-optional-input invalidation, required-output removal), concurrency (parallel wave overlap, global provider cap, branch failure/resume), offline mock-mode, and golden regression tests. Keep offline tests independent of external TeX/network where possible; run real Tectonic compilation as a separate integration check.
- **QA benchmark and calibration (`benchmarks/`):** A development-only suite (never imported by production packages) measures the shared `p0_core.quality` and semantic QA engine against 100 curated EN→HU cases across five buckets (`gold_clean`, `semantic_defects`, `math_structure`, `terminology_hu`, `repair_traps`). `benchmarks.schema` is the strict JSONL SSOT; `QualityEngineAdapter` runs deterministic validators and optional injected/configured semantic hooks; `benchmarks.metrics` reports 3×3 routing confusion, critical-miss/over-flag rates, per-category precision/recall/F1, deterministic catch rate, repair regressions, and run diffs; `BenchmarkCache` (SQLite, keyed by content/model/prompt/policy/analyzer digest) makes re-runs and `benchmarks.sweep` threshold calibration zero-cost. CLI: `validate`, `eval --mode deterministic|full`, `diff`, `sweep`. The Hungarian analyzer backend is selectable via `--analyzer auto|huspacy|deterministic` (`--huspacy-model`, default `hu_core_news_lg`): `auto` attempts the cached HuSpaCy analyzer and falls back to the offline suffix stripper; cache keys include the resolved analyzer id. Tests stay offline using injected judge callables.
- **Engineering constraints:** Preserve KISS, SoC, SSOT, DRY, and minimal explicit abstractions. Keep production source under the 1 MB target; add complexity only when required by a failure mode or contract requirement.
- **Out of Scope (Deferred):** GitHub release automation, external/hosted translation review services, PDF reverse engineering/restoration, scientific/math consistency or code debugging workflows, chart digitization, redaction, local GPU/COMET inference, vector databases, and batch orchestration.
