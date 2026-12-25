"""Strict page-by-page translation driver with human-review barrier & Knowledge DB lock-in.

Ensures Page N is fully reviewed, promoted to the Knowledge DB, and locked into
``decisions.json`` before Page N+1 begins translation.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.cli import build_config as build_pipeline_config
from core.cli import build_parser as build_pipeline_parser
from core.cli import normalize_argv
from core.concurrency import locked_path
from core.decisions import decisions_file
from core.io_utils import read_json, write_json
from core.learned_memory import resolve_learned_jsonl
from core.llm import build_provider_callables, llm_translate_callable
from core.orchestrator import PhaseOrchestrator
from core.phase_contract import CONTRACT_PHASES
from core.phase_helpers import resolve_translation_path
from ui.knowledge_db import KnowledgeDB
from ui.server import create_server
from ui.store import ReviewStore

ReviewHandler = Callable[[Path, Path, int], bool]


@dataclass(frozen=True, slots=True)
class PageStepOutcome:
    page: int
    passed: bool
    review_triggered: bool = False
    locked_segments: int = 0
    failed_phase: str | None = None
    status: str = "passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "passed": self.passed,
            "review_triggered": self.review_triggered,
            "locked_segments": self.locked_segments,
            "failed_phase": self.failed_phase,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class StepReport:
    passed: bool
    completed_pages: tuple[int, ...] = ()
    failed_page: int | None = None
    failed_phase: str | None = None
    outcomes: tuple[PageStepOutcome, ...] = ()
    final_status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "completed_pages": list(self.completed_pages),
            "failed_page": self.failed_page,
            "failed_phase": self.failed_phase,
            "final_status": self.final_status,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def lock_page_translations(
    project: Path | str,
    page_numbers: Sequence[int],
    *,
    config: Mapping[str, Any] | None = None,
    knowledge_db: KnowledgeDB | None = None,
) -> dict[str, Any]:
    """Lock approved translations for ``page_numbers`` into decisions.json & learned_v1.jsonl.

    Locking prevents previously finished pages from being re-translated when
    glossary.tsv changes on later pages, while feeding verified pairs into
    ``learned_v1.jsonl`` for few-shot retrieval on Page N+1.
    """
    project_path = Path(project).resolve()
    cfg = dict(config or {})
    trans_path = resolve_translation_path(project_path)
    if not trans_path.is_file():
        return {"locked_segments": 0, "decisions_path": str(decisions_file(project_path, cfg))}

    doc = read_json(trans_path)
    target_pages = {int(p) for p in page_numbers}
    updates: dict[str, str] = {}
    learned_rows: list[dict[str, Any]] = []

    for seg in doc.get("segments") or ():
        if not isinstance(seg, Mapping) or seg.get("furniture"):
            continue
        try:
            pno = int(seg.get("page") or 0)
        except (TypeError, ValueError):
            continue
        if pno not in target_pages:
            continue
        sid = str(seg.get("segment_id") or "").strip()
        src = str(seg.get("source_text") or "").strip()
        tgt = str(seg.get("target_text") or "").strip()
        if not sid or not tgt:
            continue
        updates[sid] = tgt
        if src:
            learned_rows.append({"sid": sid, "page": pno, "src": src, "tgt": tgt})

    dec_path = decisions_file(project_path, cfg)
    with locked_path(dec_path):
        existing: dict[str, str] = {}
        if dec_path.is_file():
            raw = read_json(dec_path)
            if isinstance(raw, dict):
                existing = {str(k): str(v) for k, v in raw.items()}
        # Preserve explicit human overrides already in decisions.json; fill in clean auto-passed segments.
        merged = {**updates, **existing}
        write_json(dec_path, merged, compact=False)

    kb = knowledge_db or KnowledgeDB(
        kb_dir=cfg.get("kb_dir"),
        terminology_dir=cfg.get("terminology_dir"),
        learned_jsonl=resolve_learned_jsonl(cfg),
        knowledge_db_path=cfg.get("knowledge_db_path"),
    )
    for row in learned_rows:
        kb.record_learned_example(
            alignment_id=f"{row['sid']}:locked",
            source_en=row["src"],
            draft_hu=row["tgt"],
            approved_hu=row["tgt"],
            page=row["page"],
            domain=str(cfg.get("terminology_domain") or cfg.get("domain") or "ml"),
            project_id=project_path.name,
        )

    return {
        "locked_segments": len(updates),
        "decisions_path": str(dec_path),
        "total_decisions": len(merged),
    }


def interactive_review_barrier(
    project: Path,
    tsv_path: Path,
    page: int,
    *,
    config: Mapping[str, Any] | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    poll_interval_s: float = 1.0,
) -> bool:
    """Launch the local ui server and block until all flagged rows are resolved."""
    cfg = dict(config or {})
    translator_fn = cfg.get("translator")
    if not callable(translator_fn) and cfg.get("llm_model") and not cfg.get("mock_mode"):
        translator_fn = llm_translate_callable(cfg, project)

    server = create_server(
        project,
        tsv_path=tsv_path,
        kb_dir=cfg.get("kb_dir"),
        terminology_dir=cfg.get("terminology_dir"),
        learned_jsonl=resolve_learned_jsonl(cfg),
        knowledge_db_path=cfg.get("knowledge_db_path"),
        translator_fn=translator_fn,
        host=host,
        port=port,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://{host}:{server.server_port}/"
    print(f"\n[Page {page} Barrier] Flagged sentences require human review.")
    print(f"Open {url} — waiting until all pending rows are saved (Ctrl+C to abort)...")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            q = server.store.get_queue()
            if q["total"] > 0 and q["pending"] == 0:
                print(f"[Page {page} Barrier] All {q['total']} flagged row(s) resolved. Resuming...")
                return True
            time.sleep(poll_interval_s)
    except KeyboardInterrupt:
        print(f"\n[Page {page} Barrier] Review aborted by user.")
        return False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def step_pages(
    project: Path | str,
    *,
    pages: Sequence[int],
    config: Mapping[str, Any],
    phases: Mapping[str, Any] | None = None,
    required_translate_phases: Sequence[str] | None = None,
    review_handler: ReviewHandler | None = None,
    run_final_export: bool = True,
    max_review_rounds: int = 3,
) -> StepReport:
    """Translate pages strictly one at a time, locking each page before starting the next."""
    project_path = Path(project).resolve()
    ordered_pages = sorted(dict.fromkeys(int(p) for p in pages))
    if not ordered_pages:
        raise ValueError("pages must contain at least one 1-based page number.")

    base_cfg = dict(config)
    kb = KnowledgeDB(
        kb_dir=base_cfg.get("kb_dir"),
        terminology_dir=base_cfg.get("terminology_dir"),
        learned_jsonl=resolve_learned_jsonl(base_cfg),
        knowledge_db_path=base_cfg.get("knowledge_db_path"),
    )
    translate_phases = tuple(required_translate_phases or ("ingest", "translate"))
    review_tsv_path = project_path / "project" / "review" / "translate_human_review.tsv"
    translate_failed_phase = "translate"

    completed: list[int] = []
    outcomes: list[PageStepOutcome] = []

    for page_no in ordered_pages:
        window = [*completed, page_no]
        page_cfg = {**base_cfg, "pages": window}
        review_triggered = False

        result = PhaseOrchestrator(
            project_path,
            phases=phases,
            required_phases=translate_phases,
            config=page_cfg,
            resume=True,
        ).run()

        rounds = 0
        while (
            not result.passed
            and result.failed_phase == translate_failed_phase
            and review_tsv_path.is_file()
            and rounds < max_review_rounds
        ):
            rounds += 1
            review_triggered = True
            handler = review_handler or (
                lambda proj, tsv, p, _cfg=page_cfg: interactive_review_barrier(
                    proj, tsv, p, config=_cfg
                )
            )
            proceed = handler(project_path, review_tsv_path, page_no)
            if not proceed:
                outcomes.append(
                    PageStepOutcome(
                        page=page_no,
                        passed=False,
                        review_triggered=True,
                        failed_phase=translate_failed_phase,
                        status="review_aborted",
                    )
                )
                return StepReport(
                    passed=False,
                    completed_pages=tuple(completed),
                    failed_page=page_no,
                    failed_phase=translate_failed_phase,
                    outcomes=tuple(outcomes),
                    final_status="review_aborted",
                )

            # Export resolved proposals and re-run translate with the reviewed TSV
            ReviewStore(project_path, tsv_path=review_tsv_path, knowledge_db=kb).export_decisions_json()
            page_cfg = {**page_cfg, "review_tsv_path": str(review_tsv_path)}
            result = PhaseOrchestrator(
                project_path,
                phases=phases,
                required_phases=translate_phases,
                config=page_cfg,
                resume=True,
            ).run()

        if not result.passed:
            outcomes.append(
                PageStepOutcome(
                    page=page_no,
                    passed=False,
                    review_triggered=review_triggered,
                    failed_phase=result.failed_phase,
                    status=result.status,
                )
            )
            return StepReport(
                passed=False,
                completed_pages=tuple(completed),
                failed_page=page_no,
                failed_phase=result.failed_phase,
                outcomes=tuple(outcomes),
                final_status=result.status,
            )

        locked = lock_page_translations(
            project_path,
            [page_no],
            config=page_cfg,
            knowledge_db=kb,
        )
        completed.append(page_no)
        outcomes.append(
            PageStepOutcome(
                page=page_no,
                passed=True,
                review_triggered=review_triggered,
                locked_segments=int(locked["locked_segments"]),
                status="passed",
            )
        )

    final_status = "pages_complete"
    if run_final_export:
        final_cfg = {**base_cfg, "pages": list(completed)}
        final_res = PhaseOrchestrator(
            project_path,
            phases=phases,
            required_phases=CONTRACT_PHASES,
            config=final_cfg,
            resume=True,
        ).run()
        final_status = final_res.status
        if not final_res.passed:
            return StepReport(
                passed=False,
                completed_pages=tuple(completed),
                failed_page=None,
                failed_phase=final_res.failed_phase,
                outcomes=tuple(outcomes),
                final_status=final_status,
            )

    return StepReport(
        passed=True,
        completed_pages=tuple(completed),
        outcomes=tuple(outcomes),
        final_status=final_status,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = build_pipeline_parser()
    parser.prog = "python -m ui.page_stepper"
    parser.description = (
        "Step through PDF pages strictly one by one with human-review barriers "
        "and automatic Knowledge DB lock-in."
    )
    parser.add_argument(
        "--skip-export",
        action="store_true",
        help="Stop after translate for all selected pages without running p7-p9.",
    )
    parser.add_argument(
        "--review-port",
        type=int,
        default=8765,
        help="Port for the interactive ui server when a page is flagged.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open browser when launching ui.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(normalize_argv(raw_argv))
    target = getattr(args, "target", None)
    if target is None:
        build_parser().error("An input document positional argument is required")
    source_pdf = Path(target).resolve()
    if not source_pdf.is_file():
        build_parser().error(f"Input document not found: {source_pdf}")
    project = source_pdf.with_suffix("")
    project.mkdir(parents=True, exist_ok=True)
    args.source_path = source_pdf
    cfg = build_pipeline_config(args)
    if not args.mock_mode and not cfg.get("llm_model"):
        build_parser().error("Pass --model with credentials or --mock-mode.")
    if not cfg.get("mock_mode"):
        cfg.update(build_provider_callables(cfg, project))

    pages = cfg.get("pages")
    if not pages:
        import pymupdf
        with pymupdf.open(str(source_pdf)) as doc:
            pages = list(range(1, doc.page_count + 1))

    report = step_pages(
        project,
        pages=pages,
        config=cfg,
        review_handler=lambda proj, tsv, p: interactive_review_barrier(
            proj,
            tsv,
            p,
            config=cfg,
            port=args.review_port,
            open_browser=not args.no_browser,
        ),
        run_final_export=not args.skip_export,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"passed={report.passed} final_status={report.final_status} completed_pages={list(report.completed_pages)}")
        for o in report.outcomes:
            print(f"  page {o.page}: {o.status} (review={o.review_triggered}, locked={o.locked_segments})")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
