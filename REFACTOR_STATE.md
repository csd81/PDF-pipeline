# REFACTOR_STATE.md

**Last updated:** 2026-12-24

## Current Architecture

The pipeline uses **9 sequential phases** plus orchestrator-driven publication:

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

Publication lives in `p0_core/publication.py` and is invoked by `PhaseOrchestrator` after all 9 gates pass. Deliverables and summaries are atomically published to `results/`.

## Key Decisions

- **Phase boundary = real recovery/recomputation/API-cost boundary.** Vision, reconstruction, translation, figures, proofreading, and export remain independently resumable.
- **Merged transformations:** ingest+native extraction, reconcile+model, verify+rich text, build+Markdown export.
- **Publication is orchestration, not a phase:** one `publish_project()` call after full phase success, using the shared `publish_release()` / `rollback_release()` / `discard_release_backup()` implementation.
- **Zero cross-phase Python imports:** phases consume committed artifacts through paths/manifests.
- **Fail-closed gates:** each phase commits atomically and must pass validator + QA + artifacts manifest + gate barrier.
- **Dependency-aware resume:** `PHASE_DEPENDENCIES` in `phase_contract.py` defines the phase graph. A phase resumes only when its own manifest/config fingerprint and direct dependencies are current; an independent downstream phase (e.g. `p8_proofread` when only `p7_figures` config changes) can still resume.
- **Typed configuration groups:** `p0_core/config.py` owns `SemanticConfig`, `ProviderConfig`, `BudgetConfig`, `VerificationConfig`; defaults are finite-checked and key names are shared with validation and fingerprinting.
- **Lean codebase:** no mandatory six-file phase packages; production source stays below 1 MB.
- **Independent post-translate wave:** `p7_figures` and `p8_proofread` run concurrently as a declared independent wave with a shared global `provider_max_workers` semaphore; CPU/API work inside phases is bounded with `cpu_max_workers`/`provider_max_workers`.

## Completed Work

### 9-Phase Refactor
- Removed `SWE_audit/`, `TODO_CHECKLIST.md`, and old 14 phase packages.
- Created the 9-phase layout, updated contracts, config fingerprints, implementation versions, packaging, tests, `CONTRACT.md`, and `AGENTS.md`.
- Publication moved from the old finalize phase to `p0_core/publication.py` + orchestrator.

### Correctness and Security
- Per-page PDF verification with page correspondence, numeric multiset checks, protected/math token checks, figure-reference checks, and 95% fuzzy text threshold.
- Locale-aware numeric verification (Hungarian `1,234` decimal vs English separator); explicit source/target languages passed into verification.
- Context-aware numeric validation: unique PDF block comparisons, ordered per-page number sequence, and one-to-one repeated-object text coverage.
- Math-symbol/superscript verification (`10⁻³` vs `10³`, `≤` vs `≥`, `−42` vs `42`) in addition to numeric and protected-token checks.
- Source-to-reconstruction page mapping; unmapped objects fail closed.
- Deleted previously existing optional inputs invalidate resume; all config fingerprint keys that affect behavior (including budget estimates and verification DPI) participate in resume.
- Centralized secret redaction at log boundary and before all diagnostics.
- Callable fingerprints include code constants/names/closures/state.
- Pre-call budget admission, in-flight reservations, probe estimate, in-memory spend cache, bounded/streaming scheduling, `BudgetExceededError` propagation; NaN/infinite budgets and estimates are rejected.
- `strict_budget_admission` refuses calls when no conservative cost estimate is configured.
- OpenAI chat uses `max_completion_tokens`; Markdown fence parsing preserves inner triple backticks; lock failures fail closed; weak lock registry; cost clamps cached-token overrun.
- Semantic QA finite/range-checked scores; explicit evaluator rejection (`passed: false` / `status: failed`) is preserved by LLM adapters and always fails; factual predicates are risk-flagged; char-based length screening; negation/risk flags; structured bilingual judge; monotonic deduplicated repair; proofreading regression checks.
- HU→EN structural validation uses dataclass locale fields instead of a broken frozen-dataclass subclass.
- Table/note metadata propagation, cell-level table translation, embedded figure labels, glossary/protected label validation, vector-equation fallback, TeX Unicode fallback, disk preflight.
- Early furniture detection, born-digital vs scanned page strategy, math font/baseline metadata in p2.

### KISS / Maintainability Refactor
- Added typed config groups in `p0_core/config.py`; wired semantic QA, budget/provider helpers, and semantic fingerprint keys.
- Added `apply_page_gate()` in `page_gate.py` and replaced repeated page-report/merge blocks across phases.
- Unified custom evaluator verdict handling in `quality_adapter.run_custom_evaluators()` for p6/p8 QA.
- Split oversized pipeline functions:
  - `semantic_qa.evaluate_semantic_qa` → screening, target selection, evaluator, back-translation helpers
  - `p6_translate.translate` → context, segment preparation, table translation, repair, assembly helpers
  - `p2_vision.run_vision` → payload rendering, page analysis, verification, assembly helpers
  - `p3_document.reconcile` → furniture, native coverage, discrepancy, per-page helpers
  - `p5_verify.verify_and_lock` → math, provider verification, OCR check, similarity, lock helpers
  - `p7_figures.translate_images` → context, targets, label translation, asset save, verification helpers
  - `p9_export._verify_pdf` / `_layout_reflow_entries` / `build_target` → focused helpers
  - `p1_extract.native.extract_native` → embedded/page/furniture/coverage helpers
  - `layout_adapter.snapshot_from_pdf` → block/match/page helpers
- Remaining >100-LOC functions are confined to the reused `p0_core/quality` package (7 functions), intentionally left unchanged to avoid forking shared quality logic.

## Verification Status

- Test suite: **142 passed** (`python3 -m pytest -q`, ~28s).
- `tests/_fixtures.py` provides `fake_tex_compiler` for non-typesetting pipeline tests; tests asserting real LaTeX/PDF output still use Tectonic.
- Minimal mock end-to-end run completes all 9 phases plus publication and writes `results/`.
- Production Python source: ~860.7 KB across 132 files (under the 1 MB target).

## Final Localized Fixes (2026-12-24)

- **Strict budget pricing:** `_estimate_call_cost()` now requires explicit finite `input` and `output` prices; empty/incomplete pricing returns no estimate and strict mode rejects the request.
- **Zero-budget probe rejection:** `_budget_before()` rejects requests when the configured budget is `<= 0`, including non-strict probe mode.
- **Request-size estimation:** `invoke_tracked_callable` / `invoke_tracked_mapping` derive an input-token estimate from the serialized request when `estimated_input_tokens` is not configured.
- **Unknown billing reservation:** reservations are retained when a request outcome has no known actual cost, rather than being released optimistically.
- **Lint cleanup:** removed unused/duplicate imports and moved misplaced imports; Ruff `F401/F811/E402` checks pass.
- **Regression tests:** added strict incomplete-pricing and zero-budget admission tests plus request-size estimate coverage (66 tests total).

## Budget Accounting Hardening (2026-12-24)

- **Unknown billing metadata:** `cost_usd=None` from provider responses is distinguished from explicit zero; the estimated reservation is retained instead of being treated as free.
- **Provider cost validation:** `record_api_call()` and tracked invocation wrappers reject non-finite or negative costs with `ConfigurationError("invalid_provider_cost")`; `cost_unknown` is recorded in API events.
- **Retry reservations:** estimates include the retry multiplier; when retries were attempted, the uncertain retry portion of the reservation is retained after success.
- **Conservative token bounds:** when no explicit input-token estimate is configured, request-size estimation uses the UTF-8 byte bound (including payload JSON) rather than a 4-characters-per-token guess.
- **Regression tests:** unknown-cost reservation retention and invalid-cost rejection added (68 tests total).

## Billing Boundary Fixes (2026-12-24)

- **LLM unknown cost:** `_cost_usd()` returns `None` when pricing is absent/incomplete instead of `$0`; usage remains `cost_unknown` through the tracker.
- **Provider-reported cost priority:** actual provider-reported `usage.cost` is preferred over configured pricing estimates (also parsed from Responses API usage when present).
- **Microtransaction precision:** internal spend/accounting keeps 12-decimal precision (no 6-decimal truncation); displayed summary totals retain normal formatting.
- **Repeated unknown-cost probes blocked:** a first probe with no billing result blocks further budgeted requests until an estimate is available.
- **Explicit retry estimates:** `estimated_call_cost_usd` covers the full retry sequence via `(1 + max_retries)` consistently with pricing-derived estimates.
- **Regression tests:** added LLM unknown-cost/provider-cost-priority and microtransaction/blocked-probe cases (70 tests total).

## Final Fingerprint / Resume Hardening (2026-12-24)

- **p2_vision fingerprint key:** added `verification_vision_caller` to `PHASE_CONFIG_KEYS["p2_vision"]` (the phase reads it as an alias).
- **p9_export fingerprint keys:** added `tex_engine`, `source_language`, `target_language` to `PHASE_CONFIG_KEYS["p9_export"]`.
- **Transitive dependency invalidation:** `phase_ancestors()` computes the transitive closure of `PHASE_DEPENDENCIES`; orchestrator resume now checks all transitive ancestors, covering non-contiguous partial runs.
- **Architecture guard test:** `tests/test_architecture.py` now AST-scans phase packages for `config.get(...)` keys not present in `PHASE_CONFIG_KEYS` (with `run_id` allowlisted) and asserts transitive dependency ancestry.
- **Regression assertions:** fingerprints for `verification_vision_caller`, `tex_engine`, and target language now covered (71 tests total).

## Final Correctness Fixes (2026-12-24)

- **Missing token usage is unknown cost:** LLM adapters compute cost only when token usage is explicitly reported (or a valid provider cost exists); missing usage yields `cost_usd: null` rather than `$0`.
- **Persisted budget reservations:** unresolved billing estimates, retry reserves, and blocked-probe markers are written to `run.jsonl` (`budget_reservation`, `budget_blocked`) and reconstructed on process restart; admission combines ledger reservations with active in-flight estimates.
- **Stale ancestors rejected across partial runs:** orchestrator resume validates every transitive ancestor's manifest/config/inputs and fails closed with `stale_upstream_artifacts` when an ancestor is stale, rather than accepting a resumed downstream phase.
- **Regression tests:** missing-token-cost, process-restart reservation/blocking, and partial-run stale resume tests added (74 tests total).

## Final Localized Bug Fixes (2026-12-24)

- **CLI provider defaults:** fixed CLI description to 9 phases; `--api chat` no longer gets the default `flex` service tier (`flex` default applies only to Responses API), while explicit base URLs are preserved.
- **p2 empty-regions verification:** scanned/vision-required pages with an empty primary `regions: []` now run the independent verifier task and fail closed (`vision_primary_regions_missing` / `vision_regions_missing`).
- **p5 language-aware number verification:** `p5_verify` uses `numeric__values(..., lang=source_language)` instead of a language-agnostic regex, fixing hu→en space-separated thousands checks; `source_language` added to p5 fingerprints.
- **p9 build QA tofu:** `build_qa.evaluate()` now rejects `published_pdf_missing_glyph` when verification reports tofu.
- **Tests:** added CLI, p2 empty-region verifier, p5 hu number, and p9 tofu regression tests (78 tests total).

## Final Bug Fixes (2026-12-24)

- **Token-limit keys are not secrets:** added `llm_max_output_tokens` and `estimated_input_tokens` to `_USAGE_METRIC_KEYS` so redaction no longer scrubs their numeric values.
- **Budget reservation race:** `_budget_after()` now persists `budget_reservation`/`budget_blocked` events inside the condition lock before `notify_all()`.
- **Markdown duplicate headings:** `md_validator` tracks duplicate slug counters identically to `markdown_export`, fixing false `broken_toc_anchor` failures.
- **TeX fallback duplication:** removed the second `TEX_UNICODE_FALLBACK_PREAMBLE` definition; the export again includes `×`.
- **Layout overflow:** `_flow_placements()` reports unplaced flow items and raises `LayoutOverflowError`; p9 export catches it as `layout_flow_overflow` and build validation reports it explicitly.
- **Release script self-inclusion:** corrected the exclusion to `./$ARCHIVE_PATH.txt` and added `*.zip.txt` exclusion.
- **Tests:** added unit/regression coverage for these fixes (83 tests total).

## Latest Edge-Case Fixes (2026-12-24)

- **Non-blocking parallel abort:** `run_bounded()` manages the executor explicitly and aborts with `shutdown(wait=False, cancel_futures=True)`, so an error no longer waits for slow in-flight workers.
- **Protected-only copy false positives:** `_GenericLinguisticValidator` strips protected tokens and proper-noun candidates and requires at least three lowercase prose tokens before flagging `LING_UNTRANSLATED_COPY`.
- **Parallel table-cell translation:** p6 batches all eligible table cells into one `run_bounded(..., provider_max_workers)` call instead of serializing each cell.
- **Document register mixing:** `quality_qa_issues()` now invokes `LinguisticValidator.validate_segments()` for Hungarian targets, surfacing `LING_REGISTER_DOC_MIXED` across segments.
- **Phase variable cleanup:** removed redundant `p2_dir`/`p1_dir` duplicates in p2_vision and legacy variable names in p7_figures.
- **Release archive cleanup:** `release.sh` now excludes `*.zip` / `*.zip.txt` and cache directories from both zip and text dumps.
- **Dead code:** removed unreferenced `_NullStructural` from `quality_adapter.py`.
- **Tests:** added regression tests for executor early abort, protected-only copy handling, register mixing, table batching, and release excludes (87 tests total).

## Correctness Hardening from Latest Assessment (2026-12-24)

- **Atomic commit rollback:** manifest is generated/written in staging before the directory swap; the previous committed directory stays backed up until gate persistence succeeds, and is restored on failure.
- **Strict semantic verdicts:** explicit non-passing evaluator statuses are rejected; every supplied score/subscores (`score`, `similarity`, `adequacy`, `completeness`, `terminology`, `fluency`) is validated independently for finiteness and `[0,1]` range.
- **Gate diagnostic redaction:** reports/detail are sanitized with known secret values before gate persistence; `GateManifest` methods also redact at the persistence boundary.
- **Partial-run branch staleness:** resume now validates every ancestor not re-run in the current execution (even when another ancestor re-ran), rejecting stale branches such as an updated proofreading provider.
- **Fingerprint collisions:** `Path` values serialize by path string; `functools.partial` serializes its function, positional args, and keywords.
- **Budget admission:** exact-exhaustion (`spent >= budget`) rejects unestimated probes; probe admission also requires remaining budget for reserved amounts.
- **CLI budget options:** exposed `--budget-usd`, `--estimated-call-cost-usd`, `--strict-budget-admission`, pricing-per-million flags, and `--max-output-tokens`.
- **Conservative estimation:** request-size bound now includes system-prompt and image reserves.
- **Tests:** added atomic rollback, gate redaction, malformed evaluator, fingerprint, exhausted budget, CLI options, and partial stale-branch regressions (94 tests total).

## Outstanding Limitations / Risks

- Default budget admission still permits one probe call when no cost estimate is configured; set `strict_budget_admission: true` or configure `estimated_call_cost_usd` / pricing + `llm_max_output_tokens` for strict pre-request admission.
- Cross-branch concurrency now runs `p4_reconstruct -> p5_verify` concurrently with `p6_translate -> p8_proofread` via the dependency-driven ready-queue scheduler; `p7_figures` waits on p5+p6 and `p9_export` waits on p5+p7+p8. External LLM/vision calls inside phases remain bounded by the global `provider_max_workers` semaphore.
- Real Tectonic integration tests are not yet separated into their own directory/suite; `tests/_fixtures.py` covers offline non-typesetting paths, but a few tests intentionally invoke the real engine.
- No permanent EN–HU semantic regression corpus yet (meaning reversals, omissions, hallucinations, numeric/math corruption, terminology, style); current coverage is 142 pytest tests plus targeted smoke checks.
- Translation semantic evaluation is not cached/reused between p6 and p8 for unchanged segments.
- Factual substitution detection remains heuristic; recommend `semantic_evaluate_all` or high sampling for scientific books.
- Optional legacy/dead-code items in the reused quality package (`policy_digest`, optional spaCy backend, unused exports) and remaining large quality functions were intentionally left untouched.

## SSOT / Geometry / p9_export Decomposition (2026-12-24)

- **Shared geometry:** added `p0_core/geometry.py` (`parse_bbox`, `bbox_area`, `bbox_intersection`, `bbox_overlap_ratio`, `x_overlap_ratio`, `boxes_overlap`) and replaced duplicated geometry in p2_vision, p3_document, p7_figures, and p9_export.
- **Shared TeX/markdown rules:** centralized `UNSAFE_TEX_RE` (including `lstinputlisting`, `verbatiminput`, `inputminted`), `TEX_UNICODE_FALLBACK_PREAMBLE`, `FORBIDDEN_MARKDOWN_MARKERS`, `HEADING_RE`, `TOC_LINK_RE`, `slugify`, `is_equation_line`, and `mask_math_spans`; publication and export validators now share these definitions.
- **TOC anchor fix:** `publication.py` now resolves TOC links against `slugify(heading_text, used_slugs)` and matches duplicate heading slugs like `markdown_export`.
- **Shared math masking / visual kinds:** `quality/structural.py` and `quality/linguistic.py` use `mask_math_spans`; `layout_render.py` imports `VISUAL_KINDS` from `p0_core.schema`.
- **Shared segment page gate:** added `apply_segment_page_gate()` in `p0_core/page_gate.py`, used by p6_translate and p8_proofread phases.
- **p9_export split:** split the former `implementation.py` into `reflow_latex.py` (layout + LaTeX rendering), `pdf_verifier.py` (PDF inspection/verification), `assembler.py` (target assembly/compilation), with `implementation.py` retaining a backwards-compatible facade (`build_target`, `normalize_pdf_mode`, `render_target_latex`, `LayoutOverflowError`, `_inspect_pdf`, `_verify_pdf`, etc.; `verify_target_pdf` alias exported by `pdf_verifier.py`).
- **Tests:** added publication TOC duplicate-anchor regression and shared security/equation-helper assertions (96 tests total).

## Budget/Execution and TeX Compiler Decomposition (2026-12-24)

- **Budget/accounting split:** extracted `p0_core/budget.py` (usage aggregation, provider-cost validation, budget admission/ledger, first-call probes, request-size estimates) and `p0_core/execution.py` (timeout/retry policy, bounded thread-pool scheduling, tracked provider invocation with shared `_invoke_tracked` helper).
- **Backwards compatibility:** `p0_core/usage_tracker.py` is now a thin facade re-exporting both public helpers and private budget state/callables (`_BUDGET_*`, `_budget_*`, `_estimate_call_cost`, `_with_request_estimate`, `_validate_provider_cost`, `_call_with_policy`, `_is_transient`, `_logs_dir`, `DEFAULT_MAX_WORKERS`).
- **TeX compiler split:** extracted `p0_core/tex_compiler.py` (`find_executable`, `compile_tex_to_pdf`) from `p0_core/tex_utils.py`; `tex_utils.py` remains a formatting/math module and re-exports compiler helpers for existing imports.
- **Tests:** full suite remains **96 passed**; Ruff `F401/F811/E402` clean.

## Final SSOT Cleanup and Helper Splits (2026-12-24)

- **File locking SSOT:** `p0_core/text_utils.py::file_lock()` now delegates to `p0_core.concurrency.locked_path()` (rejects `nonblocking=True` explicitly instead of maintaining a second `fcntl` implementation).
- **Filename sanitization SSOT:** added `safe_filename_stem()` in `p0_core/text_utils.py`; p4_reconstruct, p7_figures, p9_export markdown export, and reflow comments use it instead of repeated regexes.
- **Decision inputs SSOT:** added `optional_decision_inputs()` in `p0_core/decisions.py`; p6_translate, p7_figures, and p8_proofread phases share it for manifest optional-input tracking.
- **LLM chat split:** `p0_core/llm.py::chat()` now delegates to `_chat_completions_payload`, `_send_request`, and `_parse_chat_completions` (Responses path unchanged).
- **Figure bbox split:** `p0_core/layout_render.py::expand_figure_bbox()` now uses `_collect_figure_obstacles`, `_clip_box_at_native_lines`, and `_expand_axis` (same behavior, smaller functions).
- **Tests:** full suite remains **96 passed**; Ruff `F401/F811/E402` clean.

## Publication Integrity / Offline Mock / Budget Scalability Fixes (2026-12-24)

- **Mandatory manifest outputs:** added `REQUIRED_PHASE_OUTPUTS` in `p0_core/artifact_contract.py` (source/inventory/extracted, vision, document_model, reconstruction outputs, lock/locked model/rich text, translation/context, figures, proofread/final TSV, target document/Markdown + page_gate). Validation derives requirements from the manifest phase by default, and commit/resume/upstream/publication call sites pass the expected phase's required outputs explicitly so removed descriptors cannot bypass validation.
- **Mock mode offline guarantee:** `build_provider_callables()` returns `{}` when `mock_mode` is true (even if `LLM_MODEL` is set), CLI skips provider construction in mock mode and ignores `--model` there; semantic QA also avoids tracked provider wrapping in mock mode.
- **Strict evaluator verdict normalization:** added shared `evaluator_verdict_failure()` in `p0_core/gates.py`; `passed` must be a real Boolean when supplied, `status` must be a passing string, and contradictory/malformed verdicts fail in both semantic QA and custom evaluators.
- **Incremental budget ledger:** `budget_ledger()` now consumes new `run.jsonl` bytes from a cached offset under the condition lock (no repeated full-file scans) and safely ignores partial trailing lines; usage summaries now count unknown-cost calls (`cost_unknown_calls` / `unknown_cost_calls`) at document/phase/provider level.
- **Release packaging:** `release.sh` once again includes `release.sh` itself in zip/text archives while still excluding caches and prior archives.
- **Tests:** added manifest-required-output, mock-mode provider, verdict-normalization, and unknown-cost/incremental-ledger regressions (100 tests total).

## Config Ownership Decentralization and Terminology Loader Split (2026-12-24)

- **Shared configuration key groups:** `p0_core/config.py` now defines `PROVIDER_CONFIG_KEYS`, `LLM_CONFIG_KEYS`, `BUDGET_CONFIG_KEYS`, and `VERIFICATION_CONFIG_KEYS` alongside `SEMANTIC_CONFIG_KEYS` for phase contracts to compose.
- **Per-phase config ownership:** every `pN_*/contracts.py` declares `CONFIG_KEYS` for its phase; `p0_core/phase_contract.py` loads/deduplicates them dynamically (by file path to avoid package-init cycles) into the unchanged `PHASE_CONFIG_KEYS` registry/fingerprints. The p8 contract retains `llm_proofread_prompt_version`.
- **Architecture guard:** `tests/test_architecture.py` now asserts every phase contract exports `CONFIG_KEYS` as a tuple and continues to verify AST coverage of `config.get(...)` keys.
- **Terminology loader split:** added `p0_core/terminology_loader.py` (`DEFAULT_KB_DIR`, `kb_dir`, `load_knowledge_base`, `terminology_hints`, `terminology_input_files`); `p0_core/quality_adapter.py` now focuses on quality/evaluator adaptation and re-exports the old helpers/private names for compatibility.
- **Tests:** full suite remains **100 passed**; Ruff `F401/F811/E402` clean.

## SSOT Metadata, Token Overlap, Segment Lifecycle and Reflow Helpers (2026-12-24)

- **Schema metadata SSOT:** added `TABLE_METADATA_KEYS`, `NOTE_METADATA_KEYS`, and `copy_object_metadata()` in `p0_core/schema.py`; `p3_document/model.py` and `p5_verify/rich_text.py` now share them instead of duplicating key loops.
- **Token overlap SSOT:** added `alnum_tokens()` and `token_overlap_ratio()` in `p0_core/text_utils.py`; p2_vision, p3_document, and p9_export reflow use these instead of local `_tokens`/`_overlap_tokens` implementations.
- **Segment phase lifecycle:** added `run_segment_phase()` in `p0_core/phase_helpers.py`; p6_translate and p8_proofread phase wrappers now provide only phase-specific inputs/outputs/TSV settings, eliminating duplicated orchestration/gating flow.
- **Reflow decomposition:** split p9_export reflow anchor collection into `_match_figure_caption_box`, `_collect_image_caption_anchors`, `_collect_equation_and_standalone_captions`, and `_collect_fixed_anchors`; split flow placement into `_object_has_content`, `_compute_column_intervals`, and `_flow_placements` while preserving signatures/behavior.
- **Tests:** full suite remains **100 passed**; Ruff `F401/F811/E402` clean.

## Parallel p7_figures / p8_proofread Wave and Global API Semaphore (2026-12-24)

- **Independent parallel wave (historical):** earlier orchestrator used `_PARALLEL_WAVES`/`_execution_waves()`; current orchestrator uses the dependency-driven ready-queue scheduler described below (`_PARALLEL_WAVES` remains derived from `parallel_wave_groups()` for compatibility/architecture checks).
- **Single-phase lifecycle extraction:** `_run_one_phase()` centralizes resume/stale checks, preflight, execution, phase outcome, and `phase_end` logging; wave execution snapshots `rerun_phases` before launch and updates it after join.
- **Failure/resume semantics:** a failing branch does not cancel the sibling branch's atomic commit; `failed_phase` follows required phase order; successful branch artifacts remain resumable. Cleanup (`discard_phase_staging`, `release_run_api_semaphore`) runs in `finally`.
- **Run-scoped global provider cap:** `p0_core/execution.py` adds `_api_semaphore()` keyed by `(project, run_id, max_workers)` and `release_run_api_semaphore()` (re-exported by `usage_tracker.py`); `_invoke_tracked()` acquires it before budget admission, so concurrent phases share one `provider_max_workers` limit and queued calls do not hold budget reservations.
- **Tests:** added architecture independence guard, concurrency barrier test proving p7/p8 overlap while respecting global cap, and branch-failure/resume regression (103 tests total). `CONTRACT.md` documents the parallel wave and shared semaphore.

## Final Four SSOT Cleanups (2026-12-24)

- **Numeric reconciliation SSOT:** added `reconcile_numeric_deltas()` in `p0_core/numeric_validation.py` for spelled-out numeral tolerances and repeated source-year allowances; `numeric__compare()` and `DeterministicStructuralValidator` (in `p0_core/quality/structural.py`) share it and local `_YEAR_RE`/word logic was removed.
- **Trimmed duplicate re-exports:** removed unused `review_tsv` re-exports from `p6_translate/implementation.py` and `p8_proofread/implementation.py` (`__all__` now only exposes `translate`/`proofread`); `p0_core.review_tsv` and `p0_core.decisions` remain the only owners.
- **Missing-glyph SSOT:** exported `MISSING_GLYPH_CHARS` from `p0_core/quality/layout_validation.py` and `p0_core/quality/__init__.py`; `layout_adapter.py` and `p9_export/pdf_verifier.py` use it instead of inline character tuples.
- **Numeric helper SSOT:** added `is_number()` in `p0_core/geometry.py` (used by `parse_bbox`) and replaced local `_is_number` definitions in p1_extract, p2_vision, and p3_document validators.
- **Tests:** full suite remains **103 passed**; Ruff `F401/F811/E402` clean.

## Type-Contract Fixes (2026-12-24)

- **PhaseRequest typing:** `PhaseRequest.project` is typed `Path` with a custom `__init__` accepting `Path | str` and normalizing inputs/config copies; `validate_phase_config()` accepts `Any` with its runtime Mapping guard.
- **PhaseResult defaults:** `manifest` defaults to `None`; `gate` defaults to an empty `GateReport`.
- **Decision helpers:** `decisions_file`, `review_tsv_file`, `load_decisions`, and `optional_decision_inputs` accept `Path | str` and read-only `Mapping` configs.
- **Provider protocols/validators:** `TranslationProvider.__call__` glossary defaults to `None`; text provider result validation returns a concrete `Mapping`; vision result validation returns `dict[str, Any]`.
- **Phase helpers:** `commit_phase_result()` and `upstream_failed_result()` accept `Path | str` project paths and normalize internally; duplicate annotation removed.
- **Mypy:** production-package errors reduced from **93 to 65** (remaining are localized nullability/type-narrowing issues); full suite remains **103 passed**.

## Six-Bug Correctness Batch (2026-12-24)

- **Caption bbox guard:** `p9_export/reflow_latex.py` validates candidate caption bboxes with `parse_bbox()` before `_boxes_overlap`, ignoring `None`/malformed/non-numeric bboxes.
- **Per-page geometry:** `render_target_latex` (p9_export) and `render_latex` (p4_reconstruct) emit `\pdfpagewidth`/`\pdfpageheight` when a page's dimensions differ from the previous page, supporting mixed portrait/landscape or variable-size documents.
- **Exact reconstruction page count:** p5_verify now fails on both missing and extra pages (`len(pages) != model_page_count`), reporting `expected_pages`/`actual_pages`.
- **Raster format coverage:** p9_export `_check_figure_refs` counts `.png/.jpg/.jpeg/.webp/.bmp/.tif/.tiff/.gif` assets.
- **CLI explicit flags:** `--service-tier`/`--effort` are preserved even without `--model` (while chat omits the default tier).
- **Tests:** added caption bbox, mixed-page geometry, non-PNG raster, and CLI flag regressions (**107 tests total**).

## PhaseSpec Consolidation, LLM Transport Split, Protocols, and Compiler Fallback (2026-12-24)

- **Single authoritative phase metadata:** added frozen `PhaseSpec` + `PHASE_SPECS` in `p0_core/phase_contract.py` (version, dependencies, `parallel_group`); `CONTRACT_PHASES`, `PHASE_VERSIONS`, `PHASE_DEPENDENCIES`, and `parallel_wave_groups()` are derived from it. `_PARALLEL_WAVES` in orchestrator is derived via `parallel_wave_groups()`.
- **LLM transport split:** extracted HTTP transport, payload builders/parsers, provider profiles/pricing, settings, and `chat()` into `p0_core/llm_transport.py` (with URL scheme validation for `http(s)` before `urlopen`); `p0_core/llm.py` now holds prompts and protocol-compatible provider adapters, re-exporting public/private compatibility names.
- **Protocol alignment:** provider adapter parameter names now match `TranslationProvider`, `ProofreadingProvider`, `VisionProvider`, and `ReverseTranslationProvider` keyword signatures; phase implementations annotate provider variables/parameters with the protocols when consumed. Added an architecture signature-compatibility regression test.
- **Compiler injection precedence:** `p9_export` resolves `target_pdf_compiler` then falls back to `tex_compiler`; `tex_compiler` added to p9 `CONFIG_KEYS` for fingerprints. Offline fake compiler now preserves Unicode with a DejaVu font and strips TeX comments; real-typesetting tests explicitly disable injected compilers and are skipped without Tectonic. Added fallback regression test.
- **Tests/mypy:** **109 passed**; mypy remaining errors 65 → 63; Ruff selected rules clean; Bandit B310 cleared.

## Szabo 10-page E2E Test Fixes (2026-12-24)

- **Embedded image assets:** p4_reconstruct now matches visual objects to extracted p1 image assets by IoU (not min-area overlap) and copies the embedded PDF image (owl watermark `p1_r6` = 25937 bytes, crest `p1_r10` = 6680 bytes) instead of rasterizing a page snapshot/crop. p7_figures likewise crops extracted image bytes when needed rather than rendering snapshots. Visual blocks are emitted before text layers in p4 so text stays legible over background watermarks.
- **Blank pages:** `page_strategy.analyze_page()` flags deterministically blank pages (`is_blank`) and p2_vision accepts empty primary regions only on such blank pages, avoiding false `vision_regions_missing` failures while keeping fail-closed checks for non-blank scanned pages.
- **Layout overlap rule:** shared layout validator ignores overlaps involving figure/image blocks (cover/background art may intentionally overlap text).
- **p6 repair bug:** fixed loop variable `_issues` shadowing the local `_issues()` function in p6 translation repair, which caused `TypeError: 'list' object is not callable`.
- **10-page test result:** p1_extract, p2_vision, p3_document, p4_reconstruct, and p5_verify pass; p6_translate fails closed on semantic QA (31 issues: length/negation screening and evaluator major issues/omissions), so downstream phases were not run.

## Runtime / Contract Fix Batch (2026-12-24)

- **p9 export tex_path:** `_compile_target_pdf()` sets `result["tex_path"]` only after `target.tex` is actually written; disk-preflight failure leaves it `None`.
- **CLI custom base URL:** `--provider` defaults to unset; an explicit `--base-url` without a provider selects `openai-compatible` + `chat` (no OpenAI `responses`/`flex` defaults).
- **Minor linguistic QA:** `quality_qa_issues()` now keeps `MINOR` linguistic/style/register findings (only `NEUTRAL` is filtered), so colloquial/calque/suffix rules surface in p8 QA.
- **Budget race:** `record_api_call()` appends the event and updates `_BUDGET_SPENT` atomically under `_BUDGET_CONDITION`, preventing double counting when `budget_spent()` reads an event before cache update.
- **Mock numeric verification:** p5 mock-mode verification now runs `_missing_numbers()` and records `numbers_verified: True`.
- **Tests:** added disk-preflight, CLI custom base URL, minor linguistic QA, and mock numeric check regressions (**113 tests total**).

## Layer Ownership, Font Fidelity, and Parallel Worker Queues (2026-12-24)

- **Image vs text layer ownership:** p3_document binds visual/figure objects to embedded image assets (including raw `visual` regions when matched) and absorbs OCR/vision text inside the asset into figure `labels`, removing it from standalone text objects; native text blocks overlapping the asset bbox are preserved in the text layer. Figure bbox expands to the asset/label union. p7 derives native labels only for blocks that are not standalone page text, translates/renders labels once, and erases original label regions before overlay. Font metadata is preserved into the model.
- **Font fidelity:** p4 reconstruction uses exact source font sizes when the text fits its box, maps source families to Liberation Serif/Sans/Sans Narrow/Mono (DejaVu fallback) with bold/italic flags from source font names, measures with the matching family, and widens source text boxes slightly to avoid metric-induced wrapping. Target reflow preserves bold/italic flags and the preamble exposes the same family switches.
- **Unified parallel queues:** p6_translate batches prose segments and table cells into one `run_bounded(provider_max_workers)` queue (with compatibility `_translate_tables` helper); p7_figures batches all label translations and all visual verifications into bounded worker pools.
- **CPU page pools:** p1_extract, p2_vision, and p5_verify use `cpu_max_workers` via `run_bounded` for per-page extraction/rendering/similarity with deterministic page ordering; contracts include `cpu_max_workers` in phase fingerprints.
- **Additional parallel pools:** semantic QA judge/back-translation calls, p4 reconstruction OCR page rendering/calls, p7 figure PNG rendering, p9 per-page target reflow and PDF inspection, markdown asset copying/source+target rendering, and quality-adapter chunk evaluation all run via `run_bounded` under `provider_max_workers` or `cpu_max_workers` with deterministic ordering; `p4_reconstruct`, `p6_translate`, `p7_figures`, `p8_proofread`, and `p9_export` declare `cpu_max_workers` where needed.
- **Selective escalation & human queue:** p6 re-evaluates semantic QA once (cached for the phase QA), escalates only QA-flagged/ambiguous segments to an optional stronger translator (`--strong-model` / `escalation_translator`, with optional independent `--strong-provider`/`--strong-base-url`/`--strong-api-key-env`/`--strong-api` for cross-provider models such as OpenRouter DeepSeek) with attached issues, accepts only rank-improving candidates, and writes still-unresolved flagged segments per aligned sentence to `project/review/p6_translate_human_review.tsv`; `--review-tsv` feeds human `proposed_target_text` back as decisions. Phase version p6=6; strong-model/escalation/review keys are fingerprinted in p6.
- **Additional concurrency (latest):** semantic QA runs judge and reverse-translation pools concurrently; p2_vision streams each page's verifier call as its primary vision result completes; orchestrator uses dependency-driven ready-queue scheduling with `p6_translate` decoupled from `p5_verify` (`p6` reads `p3_document/document_model.json`); cross-branch failure preserves successful sibling commits for `--resume`.
- **Sentence/paragraph assembly layer:** p6 now assembles contiguous prose segments into sentences/paragraphs before translation, fixing cross-page seams and line-fragment splits; assembled units carry `[[SEG#]]...[[/SEG#]]` segment markers (also protected in the payload) so translated prose maps back deterministically to original tagged segment IDs, with per-segment fallback when a provider drops markers. Prose is translated first against the prepared glossary, then remaining headings/captions/table cells are sent after prose. Translation segments retain `bbox`/`reading_order` for seam detection.
- **Latest bug fixes:** CLI strong-provider initialization order fixed (no `UnboundLocalError`); p2 abort pools non-blocking; budget request estimate masks base64 image payloads; fallback verification records fallback decisions only when semantic QA passes; PDF diacritic check uses NFC normalization; structural cross-reference regex supports Hungarian subfigure forms (`1.a ábra`) without consuming trailing caption punctuation.
- **Tests:** added unified p6 queue, batched p7, CPU worker, image-layer ownership, source font metadata, narrow font-family, parallel-pool parity/overlap, selective escalation, human review queue, CLI flag, streaming vision, concurrent semantic pools, cross-branch DAG overlap, branch failure/resume, and sentence-assembly mapping/fallback regressions (**142 tests total**).
