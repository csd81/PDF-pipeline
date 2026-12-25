# AGENTS.md — Engineering Principles & Coding Instructions

This repository is a **3-stage PDF/TeX/document reconstruction and translation pipeline** (`ingest` → `translate` → `export`) plus shared `core` infrastructure. All former granular engines are merged inside those three stage packages; there are no legacy phase-numbered packages. Agents working here must preserve correctness, fail-closed gates, and the lean architecture.

## Core Engineering Principles

- **KISS:** Prefer the smallest implementation that solves the real failure mode. Do not add frameworks, abstractions, or phases without a concrete need.
- **SoC (Separation of Concerns):** Each phase owns its inputs, processing, validation, QA, and outputs. Stateless primitives live in `core`; stateful workflow (contracts, gates, orchestrator, QA, KB, review, CLI) lives in `pipeline`; phase-specific logic stays in the phase package.
- **SRP (Single Responsibility):** One function/module should have one reason to change. Keep validators structural, QA behavioral/evaluative, and implementation operational.
- **SSOT (Single Source of Truth):** `ingest` owns the canonical source `DocumentModel` and its strict PDF/TeX lock; `translate` derives translated/proofread artifacts; `export` owns the derived target model and deliverables. Do not create competing canonical copies. Shared stateless primitives live in `core/`: config key groups (`config.py`), object kinds/metadata (`schema.py`), geometry (`geometry.py`), text/token/file helpers (`text_utils.py`), TeX/Markdown rules (`tex_utils.py`, `text_utils.py`), budget/execution (`budget.py`, `execution.py`), and format/transport helpers. Stateful workflow definitions live in `pipeline/`: artifact requirements (`artifact_contract.py`), phase lifecycle (`phase_contract.py`), gates, orchestrator/publication, terminology loading (`terminology_loader.py`), rule distillation, review store/export, and CLI. The deterministic MTQA quality engine lives in `quality/`, built-in terminology TSV tables under `kb/terminology/` (part of the centralized Knowledge Base), and the review studio package is `ui/`.
- **DRY:** Reuse shared primitives in `core` (I/O, config, execution, layout, numeric validation, redaction) and shared workflow helpers in `pipeline` (gates, manifests, semantic QA, artifacts, phase lifecycle helpers). Do not copy-paste logic across phases. Each phase declares its own configuration surface in `<phase>/contracts.py` (`CONFIG_KEYS`) and owns its domain logic.
- **SOLID / clear contracts:** Depend on explicit interfaces (`Phase.run`, artifact manifests, data schemas) rather than phase internals. Keep modules open for extension via injected callables/configuration, not by editing downstream phases.
- **Fail closed:** Missing, invalid, unverified, or truncated artifacts must fail the phase. Never let an unhandled exception or empty evaluator result pass silently.
- **Least surprise:** Keep phase names, artifact paths, schema versions, and configuration keys explicit and documented.

## Repository Architecture Rules

- **Zero cross-phase Python imports.** Phases communicate only through committed artifacts and manifests on disk.
- **Two-folder core/pipeline boundary:** `core/` contains only stateless primitives (config, I/O, execution, geometry, schema, formats, LLM transport) and must not import from `pipeline/`, `quality/`, `ingest/`, `translate/`, `export/`, or `ui/`. `pipeline/` contains all stateful workflows (contracts, gates, orchestrator, publication, LLM adapters, pre-translation/QA, Knowledge Base, rule learning, review store/export/redraft, CLI) and imports from `core/`. `core/__main__.py` is only a compatibility entrypoint shim delegating to `pipeline.cli.main`.
- **Phase packages:** `phase.py` must expose `phase` with `run(PhaseRequest) -> PhaseResult`. Standard helpers (`validator.py`, `qa.py`, `contracts.py`, `implementation.py`) are encouraged but not mandatory beyond the behavioral interface.
- **Phase contracts & config ownership:** each `contracts.py` exposes `PHASE` and a deduplicated `CONFIG_KEYS: tuple[str, ...]`. Shared key groups (`PROVIDER_CONFIG_KEYS`, `LLM_CONFIG_KEYS`, `BUDGET_CONFIG_KEYS`, `VERIFICATION_CONFIG_KEYS`, `SEMANTIC_CONFIG_KEYS`) live in `core/config.py`. `pipeline/phase_contract.py` owns the `PhaseSpec`/`PHASE_SPECS` single source of truth (version, dependencies, parallel group), deriving `CONTRACT_PHASES`, `PHASE_VERSIONS`, `PHASE_DEPENDENCIES`, and parallel waves from it; it also dynamically loads phase contracts into `PHASE_CONFIG_KEYS` for resume fingerprints. Do not reintroduce parallel hardcoded metadata/key mappings.
- **Artifact manifests:** `REQUIRED_PHASE_OUTPUTS` in `pipeline/artifact_contract.py` defines mandatory outputs per phase (including `page_gate`). Commit, resume, upstream validation, and publication enforce them; never remove required descriptors or bypass manifest validation.
- **Dependency-driven execution:** `PHASE_SPECS` in `pipeline/phase_contract.py` is the source of truth for the canonical linear stage DAG `ingest → translate → export`. `ingest` dispatches digital formats directly to `DocumentModel` and runs PDF/TeX extraction → vision → reconciliation plus strict reconstruction/OCR verification/locking inside one stage. `translate` runs translation, then executes figure translation and proofreading concurrently, reverting proofread regressions to the validated draft and routing unresolved segments to `translate_human_review.tsv`. `export` builds all deliverables, conditionally compiles target PDF, and publication runs after all stage gates pass. `PhaseOrchestrator` keeps the dependency-driven ready-queue scheduler (`ThreadPoolExecutor` + `FIRST_COMPLETED`): `OrchestrationResult.records`/`results` stay in canonical `CONTRACT_PHASES` order, `failed_phase` follows stage order, and atomic commits remain resumable. All tracked provider calls share a run-scoped global `provider_max_workers` semaphore, released when the run ends.
- **3 stages (authoritative canonical list):**
  1. `ingest` — load/parse/archive + DocumentModel + PDF/TeX extraction, vision, reconciliation, strict reconstruction, verification and source lock
  2. `translate` — translation + concurrent figures/proofreading QA + human review barrier
  3. `export` — target assembly, DOCX/Markdown, conditional PDF, images and publication staging
- **Publication is not a stage.** `pipeline/publication.py` is called by the orchestrator after all required stages pass; it validates gates/deliverables and atomically publishes `results/`.
- **Dependency direction:** canonical stages are linear: `translate` depends on `ingest`; `export` depends on `translate` (and transitively `ingest`). `PHASE_DEPENDENCIES` (derived from `PHASE_SPECS`) defines the graph; `phase_ancestors()` provides transitive closure for resume/staleness checks. `PhaseRequest.input_path()` accepts `source_document` with `source_pdf` as an alias.

## Coding Instructions

- Use Python 3.10+ type hints and small, testable functions.
- Preserve existing public interfaces and artifact schemas unless the task explicitly changes them.
- Read files before editing; use `Edit` for targeted changes and `Write` only when creating/replacing whole files.
- Keep production source under the **1 MB** target; avoid generated artifacts in source directories.
- Never log, persist, or include API keys/passwords/secrets in artifacts, errors, gate reports, CLI output, or `run.jsonl`. Route diagnostics through `core/redaction.py` and `core/run_log.py`.
- Use safe atomic writes (`core/io_utils.py` / `write_*_atomic`) and content hashes for artifacts.
- Respect concurrency limits and budget enforcement; do not bypass `core/budget.py` budget admission. Provider calls must go through `invoke_tracked_callable`/`invoke_tracked_mapping` so timeout/retry policy, budget reservation, the run-scoped global concurrency semaphore, secret redaction, and usage logging apply consistently.
- Mock mode must remain completely offline: `build_provider_callables()` returns no callables when `mock_mode` is true and the CLI must not construct providers in mock mode. Explicit test-injected callables remain supported where intended.
- Normalize evaluator verdicts strictly through `evaluator_verdict_failure()` / `run_custom_evaluators()`: `passed` must be a real Boolean when supplied and `status` must be a passing string; malformed/contradictory rejection must fail closed.
- Reuse shared SSOT helpers instead of local copies: `copy_object_metadata`/`table_rows` (`schema.py`), geometry helpers, `alnum_tokens`/`token_overlap_ratio`/`safe_filename_stem`/`slugify` (`text_utils.py`), `locked_path`, and `optional_decision_inputs` (`decisions.py`). Provider adapters in `pipeline/llm.py` must keep keyword parameter names compatible with `core/protocols.py`; transport/serialization/pricing lives in `core/llm_transport.py`.
- Do not add network calls in tests. Use injected provider callables/transport fixtures.
- Keep release packaging clean (`release.sh` excludes caches, prior archives, `__pycache__`, and includes `release.sh` itself). Remove temporary/debug files and generated `.pytest_cache`/`.ruff_cache`/`__pycache__` noise when finishing work.

## Change & Verification Workflow

1. Inspect `CONTRACT.md` and `REFACTOR_STATE.md` before changing behavior.
2. Make a focused change with tests covering the failure mode you are fixing.
3. Run:
   ```bash
   python3 -m pytest -q
   ```
4. For runtime checks:
   ```bash
   python3 -m pipeline run <file.pdf> --pages 1 --mock-mode --json
   ```
   (Use a real provider/model and `--pdf-mode required` only when intentional; do not spend API budget unnecessarily.)
5. Update `CONTRACT.md` for functional/architecture changes and `REFACTOR_STATE.md` for progress, decisions, and outstanding bugs.

## Maintainability Guidelines

Use these as review indicators, not rigid mechanical limits:

| Metric | Preferred | Review when |
|---|---:|---:|
| Function length | <50 LOC | >80 LOC |
| Module length | <400 LOC | >600 LOC |
| Nesting depth | ≤3 | >4 |
| Function parameters | ≤5 | >7 |
| Duplicate business rules | 0 | Any |
| Production source | <1 MB | >1 MB |
| Cross-phase imports | 0 | Any |

- Prefer small focused helpers and typed configuration groups (`core/config.py`) over repeating raw config lookups/defaults.
- Keep shared configuration defaults in one place so implementations, validation, and resume fingerprints cannot drift; per-phase `CONFIG_KEYS` declarations are the ownership boundary and are checked by `tests/core/test_architecture.py`.
- Reuse one publication path (`publish_project` → `publish_release`) and one evaluator-verdict normalizer (`evaluator_verdict_failure` + `run_custom_evaluators`).
- Keep tests consolidated by phase under `tests/{core,ingest,translate,export,ui,integration,benchmarks}/` and add regression coverage for every confirmed bug.
- Optional production metrics check (scoped to production packages, excluding tests and caches):
  ```bash
  ruff check core ingest translate export && \
  radon cc core ingest translate export -s -a -n C && \
  vulture core ingest translate export --min-confidence 90
  ```

## Quality Bar

- Hard deterministic gates: IDs, reading order, content coverage, numbers, protected tokens, math, citations, human decisions, page correspondence.
- Independent evaluator results must be respected (`passed: false` cannot pass even with empty issue lists); scores must be finite and bounded; malformed Boolean/string verdicts fail closed.
- Mandatory manifest outputs per phase must be present and hash-valid; publication, resume, upstream checks, and commit fail closed on missing descriptors.
- Repairs must be bounded, monotonic, deduplicated, and preserve the best valid candidate.
- Verify Markdown/TSV/PDF deliverables for editability, hash integrity, and no internal markers.
- Mock-mode runs must never construct or invoke automatic providers; concurrent phase waves must preserve deterministic record order and respect the global provider concurrency cap.
