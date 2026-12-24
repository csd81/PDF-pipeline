# AGENTS.md — Engineering Principles & Coding Instructions

This repository is a **9-phase PDF reconstruction and translation pipeline** (`p1_extract` → `p9_export`) plus shared `p0_core` infrastructure. Agents working here must preserve correctness, fail-closed gates, and the lean architecture.

## Core Engineering Principles

- **KISS:** Prefer the smallest implementation that solves the real failure mode. Do not add frameworks, abstractions, or phases without a concrete need.
- **SoC (Separation of Concerns):** Each phase owns its inputs, processing, validation, QA, and outputs. Shared logic belongs in `p0_core`; phase-specific logic stays in the phase package.
- **SRP (Single Responsibility):** One function/module should have one reason to change. Keep validators structural, QA behavioral/evaluative, and implementation operational.
- **SSOT (Single Source of Truth):** `p3_document` owns the canonical source `DocumentModel`; `p5_verify` freezes it; `p9_export` owns the derived target model and deliverables. Do not create competing canonical copies. Shared authoritative definitions live in `p0_core`: config key groups (`config.py`), artifact requirements (`artifact_contract.py`), object kinds/metadata (`schema.py`), geometry (`geometry.py`), text/token/file helpers (`text_utils.py`), TeX/Markdown rules (`tex_utils.py`, `text_utils.py`), terminology loading (`terminology_loader.py`), and budget/execution (`budget.py`, `execution.py`).
- **DRY:** Reuse shared helpers in `p0_core` (gates, manifests, layout, numeric validation, semantic QA, redaction, artifacts, phase lifecycle helpers). Do not copy-paste logic across phases. Each phase declares its own configuration surface in `<phase>/contracts.py` (`CONFIG_KEYS`) and owns its domain logic; cross-cutting helpers stay in `p0_core`.
- **SOLID / clear contracts:** Depend on explicit interfaces (`Phase.run`, artifact manifests, data schemas) rather than phase internals. Keep modules open for extension via injected callables/configuration, not by editing downstream phases.
- **Fail closed:** Missing, invalid, unverified, or truncated artifacts must fail the phase. Never let an unhandled exception or empty evaluator result pass silently.
- **Least surprise:** Keep phase names, artifact paths, schema versions, and configuration keys explicit and documented.

## Repository Architecture Rules

- **Zero cross-phase Python imports.** Phases communicate only through committed artifacts and manifests on disk.
- **Phase packages:** `phase.py` must expose `phase` with `run(PhaseRequest) -> PhaseResult`. Standard helpers (`validator.py`, `qa.py`, `contracts.py`, `implementation.py`) are encouraged but not mandatory beyond the behavioral interface.
- **Phase contracts & config ownership:** each `contracts.py` exposes `PHASE` and a deduplicated `CONFIG_KEYS: tuple[str, ...]`. Shared key groups (`PROVIDER_CONFIG_KEYS`, `LLM_CONFIG_KEYS`, `BUDGET_CONFIG_KEYS`, `VERIFICATION_CONFIG_KEYS`, `SEMANTIC_CONFIG_KEYS`) live in `p0_core/config.py`. `p0_core/phase_contract.py` owns the `PhaseSpec`/`PHASE_SPECS` single source of truth (version, dependencies, parallel group), deriving `CONTRACT_PHASES`, `PHASE_VERSIONS`, `PHASE_DEPENDENCIES`, and parallel waves from it; it also dynamically loads phase contracts into `PHASE_CONFIG_KEYS` for resume fingerprints. Do not reintroduce parallel hardcoded metadata/key mappings.
- **Artifact manifests:** `REQUIRED_PHASE_OUTPUTS` in `p0_core/artifact_contract.py` defines mandatory outputs per phase (including `page_gate`). Commit, resume, upstream validation, and publication enforce them; never remove required descriptors or bypass manifest validation.
- **Dependency-driven concurrent execution:** `PHASE_SPECS` in `p0_core/phase_contract.py` is the source of truth for the phase DAG. After `p3_document`, the `p4_reconstruct -> p5_verify` branch runs concurrently with `p6_translate -> p8_proofread` (`p6_translate` reads `p3_document/document_model.json` directly), and `p7_figures` runs concurrently with `p8_proofread` once both `p5_verify` and `p6_translate` pass. `PhaseOrchestrator` uses a dependency-driven ready-queue scheduler (`ThreadPoolExecutor` + `FIRST_COMPLETED`): every phase whose dependencies are satisfied is submitted immediately, `OrchestrationResult.records`/`results` stay in canonical `CONTRACT_PHASES` order, `failed_phase` follows phase order, and a failure in one branch does not cancel a sibling branch's atomic commit so the successful branch stays resumable. All tracked provider calls share a run-scoped global `provider_max_workers` semaphore, released when the run ends.
- **9 phases (authoritative list):**
  1. `p1_extract` — archive + inventory + native extraction
  2. `p2_vision` — page rendering + vision analysis
  3. `p3_document` — reconcile + canonical DocumentModel
  4. `p4_reconstruct` — source LaTeX/PDF reconstruction
  5. `p5_verify` — verification + lock + rich-text segments
  6. `p6_translate` — analysis, glossary, translation
  7. `p7_figures` — figure label translation and rendering
  8. `p8_proofread` — proofreading and final QA
  9. `p9_export` — target assembly, DOCX, Markdown, conditional PDF, images
- **Publication is not a phase.** `p0_core/publication.py` is called by the orchestrator after all required phases pass; it validates gates/deliverables and atomically publishes `results/`.
- **Dependency direction:** `p2_vision` depends on `p1_extract`; `p3_document` depends on `p1_extract` and `p2_vision`; `p4_reconstruct` and `p6_translate` both depend on `p3_document`; `p5_verify` depends on `p3_document` and `p4_reconstruct`; `p7_figures` depends on `p1_extract`, `p5_verify`, and `p6_translate`; `p8_proofread` depends on `p6_translate`; `p9_export` requires `p5_verify`, `p7_figures`, and `p8_proofread`. `PHASE_DEPENDENCIES` (derived from `PHASE_SPECS`) defines the graph; `phase_ancestors()` provides transitive closure for resume/staleness checks.

## Coding Instructions

- Use Python 3.10+ type hints and small, testable functions.
- Preserve existing public interfaces and artifact schemas unless the task explicitly changes them.
- Read files before editing; use `Edit` for targeted changes and `Write` only when creating/replacing whole files.
- Keep production source under the **1 MB** target; avoid generated artifacts in source directories.
- Never log, persist, or include API keys/passwords/secrets in artifacts, errors, gate reports, CLI output, or `run.jsonl`. Route diagnostics through `p0_core/redaction.py` and `p0_core/run_log.py`.
- Use safe atomic writes (`p0_core/io_utils.py` / `write_*_atomic`) and content hashes for artifacts.
- Respect concurrency limits and budget enforcement; do not bypass `p0_core/usage_tracker.py` budget admission. Provider calls must go through `invoke_tracked_callable`/`invoke_tracked_mapping` so timeout/retry policy, budget reservation, the run-scoped global concurrency semaphore, secret redaction, and usage logging apply consistently.
- Mock mode must remain completely offline: `build_provider_callables()` returns no callables when `mock_mode` is true and the CLI must not construct providers in mock mode. Explicit test-injected callables remain supported where intended.
- Normalize evaluator verdicts strictly through `evaluator_verdict_failure()` / `run_custom_evaluators()`: `passed` must be a real Boolean when supplied and `status` must be a passing string; malformed/contradictory rejection must fail closed.
- Reuse shared SSOT helpers instead of local copies: `copy_object_metadata`/`table_rows` (`schema.py`), geometry helpers, `alnum_tokens`/`token_overlap_ratio`/`safe_filename_stem`/`slugify` (`text_utils.py`), `locked_path`/`file_lock`, `run_segment_phase` (`phase_helpers.py`), and `optional_decision_inputs` (`decisions.py`). Provider adapters in `p0_core/llm.py` must keep keyword parameter names compatible with `p0_core/protocols.py`; transport/serialization/pricing lives in `p0_core/llm_transport.py`.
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
   python3 -m p0_core.cli run --source-pdf <file.pdf> --pages 1 --mock-mode --json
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

- Prefer small focused helpers and typed configuration groups (`p0_core/config.py`) over repeating raw config lookups/defaults.
- Keep shared configuration defaults in one place so implementations, validation, and resume fingerprints cannot drift; per-phase `CONFIG_KEYS` declarations are the ownership boundary and are checked by `tests/test_architecture.py`.
- Reuse one publication path (`publish_project` → `publish_release`), one evaluator-verdict normalizer (`evaluator_verdict_failure` + `run_custom_evaluators`), and shared segment lifecycle (`run_segment_phase`).
- Keep `tests/test_audit_regressions.py` and add regression coverage for every confirmed bug.
- Optional production metrics check (scoped to production packages, excluding tests and caches):
  ```bash
  ruff check p0_core p1_extract p2_vision p3_document p4_reconstruct p5_verify p6_translate p7_figures p8_proofread p9_export && \
  radon cc p0_core p1_extract p2_vision p3_document p4_reconstruct p5_verify p6_translate p7_figures p8_proofread p9_export -s -a -n C && \
  vulture p0_core p1_extract p2_vision p3_document p4_reconstruct p5_verify p6_translate p7_figures p8_proofread p9_export --min-confidence 90
  ```

## Quality Bar

- Hard deterministic gates: IDs, reading order, content coverage, numbers, protected tokens, math, citations, human decisions, page correspondence.
- Independent evaluator results must be respected (`passed: false` cannot pass even with empty issue lists); scores must be finite and bounded; malformed Boolean/string verdicts fail closed.
- Mandatory manifest outputs per phase must be present and hash-valid; publication, resume, upstream checks, and commit fail closed on missing descriptors.
- Repairs must be bounded, monotonic, deduplicated, and preserve the best valid candidate.
- Verify Markdown/TSV/PDF deliverables for editability, hash integrity, and no internal markers.
- Mock-mode runs must never construct or invoke automatic providers; concurrent phase waves must preserve deterministic record order and respect the global provider concurrency cap.
