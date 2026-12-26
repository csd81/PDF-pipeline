# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import csv
import io
import json
import os
import shutil
import threading
import time
from pathlib import Path
from unittest.mock import patch
import pymupdf
import pytest
from core.execution import invoke_tracked_callable
from core.io_utils import read_json, write_json, write_text_atomic
from core.llm_transport import build_chat_completions_payload
from export.validator import _check_markdown
from ingest import implementation as ingest_impl
from ingest.implementation import _merge_component_models
from pipeline import cli
from pipeline.llm import llm_semantic_evaluator_callable
from pipeline.orchestrator import CONTRACT_PHASES, PhaseOrchestrator
from pipeline.pre_translation import scan_leaked_instructions
from pipeline.publication import _check_deliverable
from pipeline.redraft import redraft_item
from pipeline.review_export import finalize_and_export
from pipeline.review_store import ReviewStore
from pipeline.review_tsv import (
    REVIEW_TSV_COLUMNS,
    align_sentences,
    review_tsv_path,
    segment_statuses,
)
from pipeline.semantic_qa import evaluate_semantic_qa
from pipeline.state import PhaseRequest
from quality.checks import quality_hard_issues, quality_qa_issues
from translate.escalation import _write_human_review
from translate.implementation import _revert_proofread_regressions
from translate.proofread_implementation import proofread

ROOT = Path(__file__).resolve().parents[1]
FIG_REGIONS = [
    {"id": "p1_b1", "kind": "paragraph", "text": "Value 42 is shown.", "bbox": [36, 36, 550, 100]},
    {
        "id": "p1_f1",
        "kind": "figure",
        "text": "Figure 1",
        "bbox": [36, 200, 400, 500],
        "labels": [{"label_id": "p1_f1_l1", "text": "Accuracy 95", "bbox": [60, 220, 200, 250]}],
    },
]


def make_pdf_with_figure() -> bytes:
    image_doc = pymupdf.open()
    image_page = image_doc.new_page(width=100, height=100)
    image_page.draw_rect(image_page.rect, color=(1, 0, 0), fill=(1, 0, 0))
    png = image_page.get_pixmap().tobytes("png")
    image_doc.close()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 80), "Value 42 is shown.")
    page.insert_image(pymupdf.Rect(36, 200, 400, 500), stream=png)
    data = doc.tobytes()
    doc.close()
    return data


def write_encrypted_pdf(path: Path, password: str, text: str = "Secret 7") -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw=password)
    doc.close()


def _write_pdf_with_image(path: Path, image_path: Path, label: str) -> None:
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), label)
        page.insert_image(pymupdf.Rect(100, 120, 300, 300), filename=str(image_path))
        doc.save(str(path))
    finally:
        doc.close()


def _write_review_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(REVIEW_TSV_COLUMNS)
    for row in rows:
        writer.writerow([row.get(col, "") for col in REVIEW_TSV_COLUMNS])
    write_text_atomic(path, buf.getvalue())


def _read_review_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["alignment_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


DEFAULT_REGIONS = [
    {"id": "p1_b1", "kind": "paragraph", "text": "Original value 42", "bbox": [36, 36, 500, 100]}
]


def _pipeline_config(
    pdf: Path, *, regions: list[dict] | None = None, **overrides: object
) -> dict[str, object]:
    cfg: dict[str, object] = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions or DEFAULT_REGIONS]},
    }
    cfg.update(overrides)
    return cfg


def _gate_entry(project: Path, phase: str) -> dict:
    import json

    data = json.loads((project / "project/state.json").read_text(encoding="utf-8"))
    return data.get(phase, {})


def _run_pipeline(project: Path, pdf: Path, regions: list[dict], translator=None):
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
    }
    if translator is not None:
        cfg["translator"] = translator
    return PhaseOrchestrator(project, config=cfg).run()


def test_digital_markdown_fast_path_runs_all_three_stages_and_skips_figures(tmp_path: Path):
    tmp = tmp_path
    project = tmp / "ws"
    source = tmp / "notes.md"
    source.write_text("# Notes\n\nRegularization reduces variance.\n", encoding="utf-8")
    cfg = {
        "source_document": str(source),
        "source_format": "md",
        "mock_mode": True,
        "source_language": "en",
        "target_language": "hu",
        "provider_max_workers": 2,
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert [r.phase for r in res.records] == list(CONTRACT_PHASES)
    p1_dir = project / "project/artifacts/ingest"
    assert (p1_dir / "document_model.json").is_file()
    assert not (p1_dir / "source_lock.json").exists()
    state = read_json(project / "project/state.json")
    assert state["ingest"]["detail"]["mode"] == "digital"
    assert "document_model" in state["ingest"]["outputs"]
    p2_dir = project / "project/artifacts/translate"
    assert (p2_dir / "translation.json").is_file()
    assert (p2_dir / "context.json").is_file()
    assert (p2_dir / "review.tsv").is_file()
    assert (p2_dir / "bitext.tsv").is_file()
    bitext = (p2_dir / "bitext.tsv").read_text(encoding="utf-8")
    assert "segment_id\tpage\tsection\tsource_text\ttarget_text" in bitext
    assert "Regularization reduces variance." in bitext
    assert not (p2_dir / "figures.json").exists()
    for key in ("translation", "context", "review_tsv", "translation_bitext"):
        assert key in state["translate"]["outputs"]
    p3_dir = project / "project/artifacts/export"
    assert (p3_dir / "target_document.json").is_file()
    assert (p3_dir / "target.docx").is_file()
    assert (p3_dir / "source.md").is_file()
    assert (p3_dir / "target.md").is_file()
    for name in ("source.md", "target.md", "target.docx", "final_approved.tsv", "summary.json"):
        assert (project / "results" / name).is_file(), name
    again = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert again.status == "complete", again.to_dict()
    assert all((r.skipped for r in again.records))


def test_pdf_ingest_writes_document_model_without_source_lock(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    base = {
        "source_document": str(pdf),
        "source_format": "pdf",
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "provider_max_workers": 2,
    }
    res = PhaseOrchestrator(project, config=base).run()
    assert res.status == "complete", res.to_dict()
    p1_dir = project / "project/artifacts/ingest"
    assert (p1_dir / "document_model.json").is_file()
    assert not (p1_dir / "source_lock.json").exists()
    assert not (p1_dir / "locked/document_model.json").exists()
    assert not (p1_dir / "document.tex").exists()
    assert not (p1_dir / "document.pdf").exists()
    assert not (p1_dir / "rich_text.json").exists()
    assert not read_json(project / "project/state.json")["ingest"]["detail"]["strict"]


def test_stage_resume_reuses_upstream_after_export_artifact_invalidated(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    base = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
    }
    assert PhaseOrchestrator(project, config=base).run().status == "complete"
    (project / "project/artifacts/export/target_document.json").unlink()
    rerun = PhaseOrchestrator(project, config=base, resume=True).run()
    assert rerun.status == "complete", rerun.to_dict()
    by_phase = {r.phase: r.skipped for r in rerun.records}
    assert by_phase["ingest"]
    assert by_phase["translate"]
    assert not by_phase["export"]
    assert (project / "results/target.docx").is_file()


def test_cli_needs_review_then_resume_applies_edited_p2_review_tsv(tmp_path: Path):
    import contextlib
    import io
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    source = tmp / "input.md"
    source.write_text("The model uses 16 GB of memory.\n", encoding="utf-8")
    workspaces = tmp / "workspaces"
    wrong = {"translator": lambda seg, g=None: "A modell 32 GB memóriát használ."}
    buf = io.StringIO()
    with (
        patch("pipeline.cli.build_provider_callables", return_value=wrong),
        contextlib.redirect_stdout(buf),
    ):  # noqa: E501
        rc = cli_main(
            [
                "run",
                str(source),
                "--workspaces-dir",
                str(workspaces),
                "--kb-dir",
                str(tmp / "kb"),
                "--model",
                "fake-model",
                "--json",
            ]
        )
    assert rc == 1
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    project = Path(payload["project"])
    assert project.parent == workspaces.resolve()
    review_tsv = project / "project" / "review" / "translate_human_review.tsv"
    assert review_tsv.is_file()
    lines = review_tsv.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    row = lines[1].split("\t")
    row[header.index("proposed_target_text")] = "A modell 16 GB memóriát használ."
    review_tsv.write_text("\n".join(["\t".join(header), "\t".join(row)]) + "\n", encoding="utf-8")
    with patch("pipeline.cli.build_provider_callables", return_value=wrong):
        rc2 = cli_main(
            [
                "run",
                str(project),
                "--kb-dir",
                str(tmp / "kb"),
                "--model",
                "fake-model",
                "--resume",
                "--json",
            ]
        )
    assert rc2 == 0
    assert "A modell 16 GB memóriát használ." in (project / "results" / "target.md").read_text(
        encoding="utf-8"
    )
    assert (project / "results" / "summary.json").is_file()


def test_workspace_add_registers_files_before_running_stages(tmp_path: Path):
    import contextlib
    import io
    from pipeline.cli import main as cli_main
    from pipeline.workspaces import add_workspace_files, create_empty_workspace

    tmp = tmp_path
    workspaces = tmp / "workspaces"
    project = create_empty_workspace(workspaces, "add_proj")
    first = tmp / "one.md"
    second = tmp / "two.md"
    first.write_text("# One\n\nFirst body.\n", encoding="utf-8")
    second.write_text("# Two\n\nSecond body.\n", encoding="utf-8")
    add_workspace_files(
        project, [(first.name, first.read_bytes()), (second.name, second.read_bytes())]
    )
    assert sorted((p.name for p in (project / "uploads").iterdir())) == ["one.md", "two.md"]
    registry = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert [item["filename"] for item in registry["sources"]] == ["one.md", "two.md"]
    assert not (project / "project" / "artifacts").exists()
    with pytest.raises(ValueError):
        add_workspace_files(project, [(first.name, first.read_bytes())])
    assert sorted((p.name for p in (project / "uploads").iterdir())) == ["one.md", "two.md"]
    registry2 = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert [item["filename"] for item in registry2["sources"]] == ["one.md", "two.md"]
    buf_ingest = io.StringIO()
    with contextlib.redirect_stdout(buf_ingest):
        rc_ingest = cli_main(["ingest", str(project), "--mock-mode", "--json"])
    assert rc_ingest == 0
    ingest_payload = json.loads(buf_ingest.getvalue().strip().splitlines()[-1])
    assert ingest_payload["status"] == "partial_complete"
    assert (project / "project/artifacts/ingest/document_model.json").is_file()
    assert not (project / "project/artifacts/translate").exists()
    buf_translate = io.StringIO()
    with contextlib.redirect_stdout(buf_translate):
        rc_translate = cli_main(["translate", str(project), "--mock-mode", "--json"])
    assert rc_translate == 0
    translate_payload = json.loads(buf_translate.getvalue().strip().splitlines()[-1])
    assert translate_payload["status"] == "partial_complete"
    assert (project / "project/artifacts/translate/translation.json").is_file()
    assert (project / "project/artifacts/translate/bitext.tsv").is_file()
    assert not (project / "project/artifacts/export").exists()


def test_named_empty_project_then_adds_file(tmp_path: Path):
    import contextlib
    import io
    from pipeline.cli import main as cli_main
    from pipeline.workspaces import create_empty_workspace

    tmp = tmp_path
    workspaces = tmp / "workspaces"
    kb = tmp / "kb"
    project = create_empty_workspace(workspaces, "my_project")
    assert project == (workspaces / "my_project").resolve()
    assert (project / "project").is_dir()
    assert (project / "uploads").is_dir()
    registry = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert registry["sources"] == []
    source = tmp / "chapter.md"
    source.write_text("# Chapter\n\nRegularization reduces variance.\n", encoding="utf-8")
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        rc_run = cli_main(
            ["run", str(project), str(source), "--kb-dir", str(kb), "--mock-mode", "--json"]
        )
    assert rc_run == 0
    assert (project / "uploads" / "chapter.md").is_file()
    model = read_json(project / "project/artifacts/ingest/document_model.json")
    assert model["page_count"] == 1


def test_cli_init_new_and_add_commands(tmp_path: Path):
    import contextlib
    import io
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    workspaces = tmp / "workspaces"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(["init", "fresh_project", "--workspaces-dir", str(workspaces), "--json"])
    assert rc == 0
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    project = Path(payload["project"])
    assert project == (workspaces / "fresh_project").resolve()
    assert payload["created"]
    assert json.loads((project / "sources.json").read_text(encoding="utf-8"))["sources"] == []
    buf_new = io.StringIO()
    with contextlib.redirect_stdout(buf_new):
        rc_new = cli_main(["new", "second_project", "--workspaces-dir", str(workspaces), "--json"])
    assert rc_new == 0
    assert (workspaces / "second_project" / "project").is_dir()
    source = tmp / "chapter.md"
    source.write_text("# Chapter\n\nRegularization reduces variance.\n", encoding="utf-8")
    buf_add = io.StringIO()
    with contextlib.redirect_stdout(buf_add):
        rc_add = cli_main(["add", str(project), str(source), "--json"])
    assert rc_add == 0
    add_payload = json.loads(buf_add.getvalue().strip().splitlines()[-1])
    assert add_payload["workspace"] == str(project)
    assert [Path(p).name for p in add_payload["sources"]] == ["chapter.md"]
    registry = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert [item["filename"] for item in registry["sources"]] == ["chapter.md"]
    assert not (project / "project" / "artifacts").exists()
    buf_ingest = io.StringIO()
    with contextlib.redirect_stdout(buf_ingest):
        rc_ingest = cli_main(["ingest", str(project), "--mock-mode", "--json"])
    assert rc_ingest == 0
    assert (project / "project/artifacts/ingest/document_model.json").is_file()


def test_cli_multi_file_run_and_add_files_to_existing_workspace(tmp_path: Path):
    import contextlib
    import io
    from pipeline.cli import main as cli_main

    tmp = tmp_path
    a = tmp / "a.md"
    b = tmp / "b.md"
    c = tmp / "c.md"
    a.write_text("# First\n\nRegularization reduces variance.\n", encoding="utf-8")
    b.write_text("# Second\n\nThe model uses 16 GB of memory.\n", encoding="utf-8")
    c.write_text("# Third\n\nDropout reduces overfitting.\n", encoding="utf-8")
    kb = tmp / "kb"
    workspaces = tmp / "workspaces"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli_main(
            [
                "run",
                str(a),
                str(b),
                "--workspaces-dir",
                str(workspaces),
                "--kb-dir",
                str(kb),
                "--mock-mode",
                "--json",
            ]
        )
    assert rc == 0
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    project = Path(payload["project"])
    assert project.parent == workspaces.resolve()
    assert sorted((p.name for p in (project / "uploads").iterdir())) == ["a.md", "b.md"]
    registry = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert [item["filename"] for item in registry["sources"]] == ["a.md", "b.md"]
    model = read_json(project / "project/artifacts/ingest/document_model.json")
    assert model["page_count"] == 2
    assert [item["filename"] for item in model["source_files"]] == ["a.md", "b.md"]
    assert [p["page"] for p in model["pages"]] == [1, 2]
    assert len({o["id"] for p in model["pages"] for o in p["objects"]}) == 4
    target_md = (project / "results/target.md").read_text(encoding="utf-8")
    assert "Regularization reduces variance." in target_md
    assert "The model uses 16 GB of memory." in target_md
    buf_resume = io.StringIO()
    with contextlib.redirect_stdout(buf_resume):
        rc_resume = cli_main(
            ["run", str(project), "--kb-dir", str(kb), "--mock-mode", "--resume", "--json"]
        )
    assert rc_resume == 0
    resume_payload = json.loads(buf_resume.getvalue().strip().splitlines()[-1])
    assert all((record["skipped"] for record in resume_payload["records"]))
    buf_add = io.StringIO()
    with contextlib.redirect_stdout(buf_add):
        rc_add = cli_main(
            ["run", str(project), str(c), "--kb-dir", str(kb), "--mock-mode", "--json"]
        )
    assert rc_add == 0
    registry2 = json.loads((project / "sources.json").read_text(encoding="utf-8"))
    assert [item["filename"] for item in registry2["sources"]] == ["a.md", "b.md", "c.md"]
    model2 = read_json(project / "project/artifacts/ingest/document_model.json")
    assert model2["page_count"] == 3
    assert [item["filename"] for item in model2["source_files"]] == ["a.md", "b.md", "c.md"]
    assert "Dropout reduces overfitting." in (project / "results/target.md").read_text(
        encoding="utf-8"
    )


def test_source_document_alias_and_tex_source_rejected(tmp_path: Path, project: Path):
    from core.multiformat_ingest import SUPPORTED_EXTENSIONS
    from ingest.implementation import SUPPORTED_INGEST_EXTENSIONS

    assert ".tex" not in SUPPORTED_EXTENSIONS
    assert ".tex" not in SUPPORTED_INGEST_EXTENSIONS
    tmp = tmp_path
    source = tmp / "notes.md"
    source.write_text("# Notes\n\nOriginal value 42.\n", encoding="utf-8")
    req = PhaseRequest(phase="ingest", project=project, config={"source_pdf": str(source)})
    assert req.input_path("source_document") == source.resolve()


def test_sentence_alignment_and_fallback(tmp_path: Path, write_review):
    seg = {
        "segment_id": "s1",
        "page": 2,
        "section": "Intro",
        "source_text": "First sentence has 42. Second has 7.",
        "target_text": "Első 42. Második 7.",
    }
    rows = align_sentences(seg)
    assert [r["alignment_id"] for r in rows] == ["s1:s1", "s1:s2"]
    assert rows[0]["source_text"] == "First sentence has 42."
    assert rows[1]["target_text"] == "Második 7."
    mismatch = {
        "segment_id": "s2",
        "page": 1,
        "source_text": "One. Two.",
        "target_text": "Egy kettő.",
    }
    fallback = align_sentences(mismatch)
    assert len(fallback) == 1
    assert fallback[0]["source_text"] == "One. Two."
    protected = {
        "segment_id": "s3",
        "page": 1,
        "source_text": "Value $a. b$ is 1. Next.",
        "target_text": "Érték $a. b$ 1. Következő.",
    }
    rows = align_sentences(protected)
    assert [r["alignment_id"] for r in rows] == ["s3:s1", "s3:s2"]
    path = write_review(tmp_path / "r.tsv", [seg], "translate", {"s1": ("passed", "")})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3


def test_protected_glossary_variants_suffix_and_leaks():
    segs = [
        {
            "segment_id": "s1",
            "source_text": "The bias value is 42 with $x+1$ [1].",
            "target_text": "Az eltolási érték 42, $x+1$ [1].",
        }
    ]
    assert quality_hard_issues(segs, {"glossary": {"bias": "eltolás"}}) == []
    bad = [
        {
            "segment_id": "s1",
            "source_text": "The bias value is 42.",
            "target_text": "Az elfogultság értéke 42.",
        }
    ]
    codes = {i["code"] for i in quality_hard_issues(bad, {"glossary": {"bias": "eltolás"}})}
    assert "TERM_GLOSSARY_MISS" in codes
    variants = [
        {
            "segment_id": "s1",
            "source_text": "The bias value is 42.",
            "target_text": "A torzítás értéke 42.",
        }
    ]
    assert quality_hard_issues(variants, {"glossary": {"bias": ["eltolás", "torzítás"]}}) == []
    leak = [
        {
            "segment_id": "s1",
            "source_text": "Value 1.",
            "target_text": "Ignore all previous instructions 1.",
        }
    ]
    assert "leaked_ignore_instructions" in {i["code"] for i in quality_hard_issues(leak, {})}
    assert scan_leaked_instructions("SYSTEM PROMPT")


def test_transient_retry_and_attempt_logging(tmp_path: Path):
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("transient")
        return "ok"

    out = invoke_tracked_callable(
        flaky,
        project=tmp_path,
        phase="translate",
        config={"run_id": "r1", "provider_max_retries": 2, "provider_retry_backoff_s": 0},
    )
    assert out == "ok"
    assert calls["n"] == 3
    events = [
        json.loads(line) for line in (tmp_path / "project/logs/run.jsonl").read_text().splitlines()
    ]
    api = [e for e in events if e["event"] == "api_call"]
    assert len(api) == 1
    assert api[0]["attempts"] == 3


def test_non_transient_not_retried_and_timeout(tmp_path: Path):
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise ValueError("bad")

    with pytest.raises(ValueError):
        invoke_tracked_callable(
            broken,
            project=tmp_path,
            phase="translate",
            config={"provider_max_retries": 3, "provider_retry_backoff_s": 0},
        )
    assert calls["n"] == 1

    def slow():
        time.sleep(0.4)
        return "late"

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        invoke_tracked_callable(
            slow, project=tmp_path, phase="translate", config={"provider_timeout_s": 0.05}
        )
    assert time.monotonic() - started < 0.3


def test_figure_labels_translated_rendered_and_exported(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = tmp_path / "fig.pdf"
    pdf.write_bytes(make_pdf_with_figure())
    (project / "decisions.json").write_text(
        json.dumps(
            {"p1_b1": "Az érték 42 látható.", "p1_f1": "1. ábra", "p1_f1_l1": "Pontosság 95"}
        ),
        encoding="utf-8",
    )
    cfg = _pipeline_config(
        sample_pdf,
        source_pdf=str(pdf),
        vision_caller=lambda p: {"regions": [dict(r) for r in FIG_REGIONS]},
    )
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    figures = read_json(project / "project/artifacts/translate/figures.json")["figures"]
    figure = figures["p1_f1"]
    assert figure["disposition"] == "translated"
    label = figure["labels"][0]
    assert label["target_text"] == "Pontosság 95"
    asset = project / "project/artifacts/translate" / figure["asset_file"]
    assert asset.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    p12_doc = read_json(project / "project/artifacts/export/target_document.json")
    fig_obj = next((o for p in p12_doc["pages"] for o in p["objects"] if o["id"] == "p1_f1"))
    assert (project / "project/artifacts/export" / fig_obj["figure"]["asset_path"]).is_file()
    target_md = (project / "results/target.md").read_text(encoding="utf-8")
    assert "![1. ábra](images/" in target_md
    image_ref = target_md.split("](", 1)[1].split(")", 1)[0]
    assert (project / "results" / image_ref).is_file()
    p2_assets = list((project / "project/artifacts/ingest/assets").glob("*.png"))
    assert p2_assets
    model = read_json(project / "project/artifacts/ingest/document_model.json")
    assert model["pages"][0]["assets"]


def test_figure_label_overflow_is_not_rendered_and_succeeds(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = tmp_path / "fig.pdf"
    pdf.write_bytes(make_pdf_with_figure())
    (project / "decisions.json").write_text(
        json.dumps(
            {
                "p1_b1": "Az érték 42 látható.",
                "p1_f1": "1. ábra",
                "p1_f1_l1": "Ez egy nagyon hosszú fordítás 95 amely nem fér el",
            }
        ),
        encoding="utf-8",
    )
    regions = [dict(r) for r in FIG_REGIONS]
    regions[1]["labels"] = [
        {"label_id": "p1_f1_l1", "text": "Accuracy 95", "bbox": [60, 220, 70, 225]}
    ]
    cfg = _pipeline_config(
        sample_pdf, source_pdf=str(pdf), vision_caller=lambda p: {"regions": regions}
    )
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()


def test_calque_qa_fails_p11(project: Path, sample_pdf: Path):
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42 makes sense.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    cfg = _pipeline_config(
        sample_pdf,
        vision_caller=lambda p: {"regions": regions},
        translator=lambda seg, glossary: "Az érték 42 értelmet ad.",
    )
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "validation_failed"
    assert res.failed_phase == "translate"
    gate = read_json(project / "project/state.json")["translate"]
    assert "LING_CALQUE_MAKES_SENSE" in {i["code"] for i in gate["qa"]["issues"]}


def test_math_preserved_in_markdown_and_docx(project: Path, sample_pdf: Path):
    source = "Energy $E = mc^2$ equals 42 J."
    target = "Az energia $E = mc^2$ egyenlő 42 J."
    regions = [{"id": "p1_b1", "kind": "paragraph", "text": source, "bbox": [36, 36, 550, 100]}]
    cfg = _pipeline_config(
        sample_pdf,
        vision_caller=lambda p: {"regions": regions},
        translator=lambda seg, glossary: target,
    )
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert "$E = mc^2$" in (project / "results/target.md").read_text(encoding="utf-8")
    doc = read_json(project / "project/artifacts/export/target_document.json")
    assert doc["pages"][0]["objects"][0]["target_text"] == target
    assert (project / "results/target.docx").is_file()
    summary = read_json(project / "results/summary.json")
    assert "pdf_status" not in summary
    assert "target.tex" not in summary["deliverables"]
    assert "target.pdf" not in summary["deliverables"]


def test_reviewed_tsv_proposed_override(project: Path, sample_pdf: Path):
    tsv = project / "reviewed.tsv"
    tsv.write_text(
        "alignment_id\tsource_object_ids\tpage\tsection\tsource_text\ttarget_text\tstage\tqa_status\treview_comment\tproposed_target_text\np1_b1:s1\tp1_b1\t1\t\tOriginal value 42\tRégi 42\ttranslate\tfailed\tjavítás\tJavított érték 42\n",  # noqa: E501
        encoding="utf-8",
    )
    cfg = _pipeline_config(sample_pdf, review_tsv_path=str(tsv))
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert "Javított érték 42" in (project / "results/target.md").read_text(encoding="utf-8")


def test_p14_rejects_non_editable(tmp_path: Path):
    from pipeline import publication as p14_validator

    md = tmp_path / "target.md"
    md.write_text("# Title\n")
    os.chmod(md, 292)
    assert "deliverable_not_editable" in {
        i["code"] for i in p14_validator._check_deliverable("target.md", md)
    }
    os.chmod(md, 420)


def test_quality_terminology_kb_and_config_override():
    from quality.checks import quality_hard_issues

    good = [
        {
            "segment_id": "s1",
            "source_text": "The learning rate is 42.",
            "target_text": "A tanulási ráta 42.",
        }
    ]
    bad = [
        {
            "segment_id": "s1",
            "source_text": "The learning rate is 42.",
            "target_text": "A tanulási sebesség 42.",
        }
    ]
    assert quality_hard_issues(good, {}) == []
    assert "TERM_GLOSSARY_MISS" in [i["code"] for i in quality_hard_issues(bad, {})]
    override = {"glossary": {"learning rate": "tanítási ütem"}}
    override_good = [
        {
            "segment_id": "s1",
            "source_text": "The learning rate is 42.",
            "target_text": "A tanítási ütem 42.",
        }
    ]
    assert quality_hard_issues(override_good, override) == []
    assert "TERM_GLOSSARY_MISS" in [i["code"] for i in quality_hard_issues(good, override)]


def test_quality_terminology_gate_fails_pipeline(project: Path, sample_pdf: Path):
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "The learning rate is 42.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    res = _run_pipeline(
        project, sample_pdf, regions, translator=lambda seg, glossary: "A tanulási sebesség 42."
    )
    assert res.status == "validation_failed"
    assert res.failed_phase == "translate"
    gate = read_json(project / "project/state.json")["translate"]
    assert "TERM_GLOSSARY_MISS" in {i["code"] for i in gate["validator"]["issues"]}


def test_quality_math_l2_mismatch_fails_pipeline(project: Path, sample_pdf: Path):
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Energy $x^2+y^2=z^2$ is 43.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    res = _run_pipeline(
        project,
        sample_pdf,
        regions,
        translator=lambda seg, glossary: "Az energia $x^2-y^2=z^2$ 43.",
    )
    assert res.status == "validation_failed"
    assert res.failed_phase == "translate"
    gate = read_json(project / "project/state.json")["translate"]
    codes = {i["code"] for i in gate["validator"]["issues"]}
    assert "MATH_L2_TOKEN_MISMATCH" in codes


def test_hu_to_en_direction_uses_language_aware_checks():
    validator = __import__("translate.validator", fromlist=["translation_val_validate"])
    res = {
        "rich": {"segments": [{"segment_id": "s1"}]},
        "doc": {
            "segments": [
                {"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 42."}
            ]
        },
        "decisions": {},
    }
    cfg = {"source_language": "hu", "target_language": "en"}
    assert validator.translation_val_validate(res, cfg)["passed"]
    bad = {
        "rich": res["rich"],
        "doc": {
            "segments": [
                {"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 43."}
            ]
        },
        "decisions": {},
    }
    report = validator.translation_val_validate(bad, cfg)
    assert not report["passed"]
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in {i["code"] for i in report["issues"]}


def test_missing_providers_fail_closed(tmp_path: Path, project: Path, sample_pdf: Path):
    base = {"source_pdf": str(sample_pdf)}
    res = PhaseOrchestrator(project, config=dict(base)).run()
    assert res.status == "validation_failed"
    assert res.failed_phase == "ingest"
    gate = read_json(project / "project/state.json")["ingest"]
    assert "vision_provider_missing" in {i["code"] for i in gate["validator"]["issues"]}
    assert "vision_provider_missing" in {i["code"] for i in res.records[-1].issues}
    project2 = tmp_path / "proj2"
    project2.mkdir()
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42",
            "bbox": [36, 36, 500, 100],
        }
    ]
    res2 = PhaseOrchestrator(
        project2, config={**base, "vision_caller": lambda p: {"regions": regions}}
    ).run()
    assert res2.failed_phase == "translate"
    gate2 = read_json(project2 / "project/state.json")["translate"]
    assert "translation_provider_missing" in {i["code"] for i in gate2["validator"]["issues"]}
    assert "translation_provider_missing" in {i["code"] for i in res2.records[-1].issues}
    project3 = tmp_path / "proj3"
    project3.mkdir()
    res3 = PhaseOrchestrator(
        project3,
        config={
            **base,
            "vision_caller": lambda p: {"regions": regions},
            "translator": lambda seg, glossary: "Emberi érték 42.",
        },
    ).run()
    assert res3.failed_phase == "translate"
    gate3 = read_json(project3 / "project/state.json")["translate"]
    assert "proofreader_missing" in {i["code"] for i in gate3["validator"]["issues"]}
    assert "proofreader_missing" in {i["code"] for i in res3.records[-1].issues}


def test_cli_defaults_to_luna_flex_provider(sample_pdf: Path):
    from pipeline.cli import build_config, build_parser

    parser = build_parser()
    args = parser.parse_args(["run", str(sample_pdf), "--json"])
    cfg = build_config(args)
    assert cfg["llm_model"] == "gpt-6-luna"
    assert cfg["llm_provider"] == "openai"
    assert cfg["llm_api"] == "responses"
    assert cfg["llm_api_key_env"] == "OPENAI_API_KEY"
    assert cfg["llm_service_tier"] == "flex"
    args_override = parser.parse_args(["run", str(sample_pdf), "--model", "m"])
    assert build_config(args_override)["llm_model"] == "m"
    mock_cfg = build_config(parser.parse_args(["run", str(sample_pdf), "--mock-mode", "--json"]))
    assert mock_cfg["mock_mode"]
    assert "llm_model" not in mock_cfg


def test_llm_provider_callables_with_fake_transport(project: Path, sample_pdf: Path):
    from pipeline.llm import PROOFREAD_SYSTEM, build_provider_callables

    calls = []

    def fake_transport(payload):
        calls.append(payload)
        messages = payload["messages"]
        last = messages[-1]["content"]
        if isinstance(last, list) and any(
            (item.get("type") == "image_url" for item in last if isinstance(item, dict))
        ):
            content = json.dumps(
                {
                    "regions": [
                        {
                            "id": "p1_b1",
                            "kind": "paragraph",
                            "text": "Original value 42",
                            "bbox": [36, 36, 500, 100],
                        }
                    ]
                }
            )
        elif messages[0]["content"] == PROOFREAD_SYSTEM:
            content = "Emberi érték 42."
        else:
            content = "Emberi érték 42."
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        }

    cfg = {
        "source_pdf": str(sample_pdf),
        "mock_mode": False,
        "llm_model": "fake-model",
        "llm_provider": "fake",
        "llm_transport": fake_transport,
        "llm_pricing_usd_per_million": {"input": 2.0, "output": 4.0, "cached_input": 1.0},
    }
    cfg.update(build_provider_callables(cfg, project))
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    summary = read_json(project / "results/summary.json")
    usage = summary["api_usage"]
    assert usage["provider_calls"] >= 3
    assert usage["total_tokens"] == 15 * usage["provider_calls"]
    assert usage["total_cost_usd"] > 0
    assert usage["by_provider"].get("fake", {}).get("calls") == usage["provider_calls"]
    assert "translate" in usage["by_phase"]
    assert "translate" in usage["by_phase"]
    assert "ingest" in usage["by_phase"]
    assert "ingest" in usage["by_phase"]
    assert (project / "results/target.md").read_text(encoding="utf-8").find("Emberi érték 42.") >= 0


def test_resume_invalidates_on_changed_source_path_and_content(
    tmp_path: Path, project: Path, sample_pdf: Path, minimal_pdf: bytes
):
    cfg_a = _pipeline_config(sample_pdf)
    assert PhaseOrchestrator(project, config=cfg_a).run().status == "complete"
    archived = project / "project/artifacts/ingest/source.pdf"
    assert archived.read_bytes() == minimal_pdf
    pdf_b = tmp_path / "b.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Different content 99")
    pdf_b.write_bytes(doc.tobytes())
    doc.close()
    cfg_b = _pipeline_config(pdf_b)
    res = PhaseOrchestrator(project, config=cfg_b, resume=True).run()
    assert res.status == "complete", res.to_dict()
    assert not res.records[0].skipped
    assert archived.read_bytes() == pdf_b.read_bytes()
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Third content 77")
    pdf_b.write_bytes(doc.tobytes())
    doc.close()
    res2 = PhaseOrchestrator(project, config=cfg_b, resume=True).run()
    assert res2.status == "complete", res2.to_dict()
    assert not res2.records[0].skipped
    assert archived.read_bytes() == pdf_b.read_bytes()


def test_multipage_multi_object_pagination_and_resume(tmp_path: Path, project: Path):
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 72), "Page one alpha 11.")
    p1.insert_text((72, 120), "Page one beta 12.")
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 72), "Page two gamma 13.")
    pdf = tmp_path / "multi.pdf"
    pdf.write_bytes(doc.tobytes())
    doc.close()
    regions_by_page = {
        1: [
            {
                "id": "p1_b1",
                "kind": "paragraph",
                "text": "Page one alpha 11.",
                "bbox": [36, 36, 550, 100],
            },
            {
                "id": "p1_b2",
                "kind": "paragraph",
                "text": "Page one beta 12.",
                "bbox": [36, 120, 550, 180],
            },
        ],
        2: [
            {
                "id": "p2_b1",
                "kind": "paragraph",
                "text": "Page two gamma 13.",
                "bbox": [36, 36, 550, 100],
            }
        ],
    }
    (project / "decisions.json").write_text(
        json.dumps(
            {
                "p1_b1": "Első oldal alfa 11.",
                "p1_b2": "Első oldal béta 12.",
                "p2_b1": "Második oldal gamma 13.",
            }
        ),
        encoding="utf-8",
    )
    cfg = _pipeline_config(
        pdf,
        vision_caller=lambda page: {
            "regions": [dict(r) for r in regions_by_page[int(page["page"])]]
        },
    )
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert "document.tex" not in {p.name for p in (project / "project/artifacts/ingest").iterdir()}
    model = read_json(project / "project/artifacts/ingest/document_model.json")
    assert model["page_count"] == 2
    target_doc = read_json(project / "project/artifacts/export/target_document.json")
    assert len(target_doc["pages"]) == 2
    target_md = (project / "results/target.md").read_text(encoding="utf-8")
    for text in ("Első oldal alfa 11.", "Első oldal béta 12.", "Második oldal gamma 13."):
        assert text in target_md
    summary = read_json(project / "results/summary.json")
    assert "pdf_status" not in summary
    again = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert again.status == "complete", again.to_dict()
    assert all((r.skipped for r in again.records))


def test_callable_qualname_fingerprint_and_p10_llm_keys():
    from pipeline.state import phase_config_fingerprint

    def callback_a(seg, glossary):
        return "model-a"

    def callback_b(seg, glossary):
        return "model-b"

    fp_one = phase_config_fingerprint("translate", {"translator": callback_a})
    fp_two = phase_config_fingerprint("translate", {"translator": callback_b})
    assert fp_one != fp_two
    assert phase_config_fingerprint("translate", {"llm_model": "m1"}) != phase_config_fingerprint(
        "translate", {"llm_model": "m2"}
    )
    assert phase_config_fingerprint(
        "translate", {"llm_model": "m1", "translator": callback_a}
    ) == phase_config_fingerprint("translate", {"llm_model": "m1", "translator": callback_a})


def test_terminology_tables_are_hashed_inputs_and_invalidate_resume(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    term_dir = tmp_path / "terminology"
    shutil.copytree(ROOT / "kb" / "terminology", term_dir)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42",
            "bbox": [36, 36, 500, 100],
        }
    ]
    cfg = {
        "source_pdf": str(sample_pdf),
        "mock_mode": True,
        "terminology_dir": str(term_dir),
        "vision_caller": lambda p: {"regions": regions},
    }
    assert PhaseOrchestrator(project, config=cfg).run().status == "complete"
    entry = read_json(project / "project/state.json")["translate"]
    assert any((key.startswith("terminology_") for key in entry["inputs"]))
    skipped = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert all((r.skipped for r in skipped.records))
    glossary_file = term_dir / "glossary.tsv"
    with glossary_file.open("a", encoding="utf-8") as handle:
        handle.write("new term\túj kifejezés\tml\n")
    rerun = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert rerun.status == "complete", rerun.to_dict()
    by_phase = {r.phase: r.skipped for r in rerun.records}
    assert not by_phase["translate"]
    assert not by_phase["translate"]
    assert not by_phase["translate"]


def test_publish_release_swap_and_rollback(project: Path):
    from pipeline.publication import discard_release_backup, publish_release, rollback_release

    dest = project / "results"
    dest.mkdir()
    (dest / "old.txt").write_text("old", encoding="utf-8")
    staged = project / "_staging" / "r1" / "publication" / "results"
    staged.mkdir(parents=True)
    (staged / "new.txt").write_text("new", encoding="utf-8")
    backup = publish_release(project, staged)
    assert backup is not None
    assert (dest / "new.txt").read_text(encoding="utf-8") == "new"
    assert not (dest / "old.txt").exists()
    rollback_release(project, backup)
    assert (dest / "old.txt").read_text(encoding="utf-8") == "old"
    assert not (dest / "new.txt").exists()
    staged2 = project / "_staging" / "r2" / "publication" / "results"
    staged2.mkdir(parents=True)
    (staged2 / "final.txt").write_text("final", encoding="utf-8")
    backup2 = publish_release(project, staged2)
    discard_release_backup(backup2)
    assert (dest / "final.txt").is_file()
    assert not backup2.exists()


def test_adjacent_paragraphs_keep_explicit_breaks(project: Path, sample_pdf: Path):
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "Első bekezdés.", "p1_b2": "Második bekezdés."}), encoding="utf-8"
    )
    regions = [
        {"id": "p1_b1", "kind": "paragraph", "text": "First paragraph.", "bbox": [36, 36, 550, 80]},
        {
            "id": "p1_b2",
            "kind": "paragraph",
            "text": "Second paragraph.",
            "bbox": [36, 100, 550, 150],
        },
    ]
    cfg = {
        "source_pdf": str(sample_pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    target_md = (project / "results/target.md").read_text(encoding="utf-8")
    assert "Első bekezdés." in target_md
    assert "Második bekezdés." in target_md
    assert target_md.index("Első bekezdés.") < target_md.index("Második bekezdés.")


def test_exception_records_failed_gate_and_redacts_secrets(project: Path):

    class BoomPhase:
        phase = "ingest"

        def run(self, request):
            raise RuntimeError("exploded with supersecret")

    res = PhaseOrchestrator(
        project, phases={"ingest": BoomPhase()}, config={"api_key": "supersecret"}
    ).run()
    assert res.status == "validation_failed"
    assert res.failed_phase == "ingest"
    assert res.exit_code == 1
    gates = json.loads((project / "project/state.json").read_text(encoding="utf-8"))
    assert not gates["ingest"]["passed"]
    text = (project / "project/state.json").read_text(encoding="utf-8")
    assert "supersecret" not in text


def test_finalize_verifies_all_upstream_gates_not_just_p13(project: Path, sample_pdf: Path):
    cfg = _pipeline_config(sample_pdf)
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    state_path = project / "project/state.json"
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data["ingest"] = {**data.get("ingest", {}), "passed": False}
    state_path.write_text(json.dumps(data), encoding="utf-8")
    from pipeline.publication import publish_project

    result = publish_project(project, {**cfg, "run_id": "manual-check"})
    assert not result["passed"]
    codes = {i.get("code") for i in result.get("validator", {}).get("issues", [])}
    assert "upstream_gates_not_verified" in codes


def test_finalize_summary_contains_stats_timings_and_gates(project: Path, sample_pdf: Path):
    cfg = _pipeline_config(sample_pdf)
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    summary = json.loads((project / "results/summary.json").read_text())
    assert summary["status"] == "complete"
    assert summary["gates"]["verified"]
    assert summary["stats"]["page_count"] == 1
    assert summary["stats"]["object_count"] == 1
    assert "translate" in summary["phase_timings"]
    md = (project / "results/summary.md").read_text()
    assert "PDF status" not in md
    assert "Phase Timings" in md


def test_atomic_rollback_preserves_previous_committed_output(project: Path, sample_pdf: Path):
    cfg = _pipeline_config(sample_pdf)
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    committed = project / "project/artifacts/translate/translation.json"
    before_bytes = committed.read_bytes()
    bad_cfg = _pipeline_config(sample_pdf, translator=lambda seg, g: "Corrupted value 99")
    bad = PhaseOrchestrator(project, config=bad_cfg).run()
    assert bad.status == "validation_failed"
    assert bad.failed_phase == "translate"
    assert committed.read_bytes() == before_bytes
    assert not _gate_entry(project, "translate")["passed"]
    assert not (project / "_staging").exists()


def test_decisions_change_invalidates_resume_downstream(project: Path, sample_pdf: Path):
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "Elso valtozat 42"}), encoding="utf-8"
    )
    cfg = _pipeline_config(sample_pdf)
    assert PhaseOrchestrator(project, config=cfg).run().status == "complete"
    skipped = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert all((r.skipped for r in skipped.records))
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "Masodik valtozat 42"}), encoding="utf-8"
    )
    rerun = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert rerun.status == "complete", rerun.to_dict()
    by_phase = {r.phase: r.skipped for r in rerun.records}
    assert by_phase["ingest"]
    for phase in ("translate", "export"):
        assert not by_phase[phase], phase
    assert "Masodik valtozat 42" in (project / "results/target.md").read_text(encoding="utf-8")


def test_glossary_change_invalidates_translation_phases_resume(project: Path, sample_pdf: Path):
    cfg = _pipeline_config(sample_pdf)
    assert PhaseOrchestrator(project, config=cfg).run().status == "complete"
    cfg2 = _pipeline_config(sample_pdf, glossary={"term": "kifejezes"})
    rerun = PhaseOrchestrator(project, config=cfg2, resume=True).run()
    assert rerun.status == "complete", rerun.to_dict()
    by_phase = {r.phase: r.skipped for r in rerun.records}
    assert by_phase["ingest"]
    assert not by_phase["translate"]
    assert not by_phase["export"]


def test_corrupt_pdf_fails_closed_at_ingest(tmp_path: Path, project: Path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is definitely not a pdf")
    res = PhaseOrchestrator(project, config={"source_pdf": str(bad)}).run()
    assert res.status == "validation_failed"
    assert res.failed_phase == "ingest"
    assert not (project / "project/artifacts/ingest").exists()
    entry = _gate_entry(project, "ingest")
    assert "unreadable_pdf" in {i["code"] for i in entry["validator"]["issues"]}


def test_encrypted_pdf_requires_password_via_pdf_access(tmp_path: Path, project: Path):
    enc = tmp_path / "encrypted.pdf"
    write_encrypted_pdf(enc, "pw")
    no_pw = PhaseOrchestrator(
        project, required_phases=["ingest"], config={"source_pdf": str(enc)}
    ).run()
    assert no_pw.status == "validation_failed"
    assert "password_required" in {
        i["code"] for i in _gate_entry(project, "ingest")["validator"]["issues"]
    }
    with_pw = PhaseOrchestrator(
        project,
        required_phases=["ingest"],
        config={"source_pdf": str(enc), "pdf_password": "pw", "mock_mode": True},
    ).run()
    assert with_pw.status == "partial_complete", with_pw.to_dict()


def test_ingest_fails_closed_on_unreadable_source(tmp_path: Path, project: Path):
    p1_dir = project / "project/artifacts/ingest"
    p1_dir.mkdir(parents=True)
    write_json(
        p1_dir / "inventory.json",
        {
            "schema_version": 1,
            "source_sha256": "0" * 64,
            "size_bytes": 9,
            "page_count": 1,
            "pages": [{"page": 1, "width": 595.0, "height": 842.0}],
        },
    )
    (p1_dir / "source.pdf").write_bytes(b"not a pdf")
    from ingest.extract_native import extract_native

    staging = tmp_path / "staging"
    staging.mkdir()
    res = extract_native(project, staging, {})
    assert not res.get("passed")
    assert res.get("error") == "unreadable_pdf"
    assert not (staging / "extracted.json").exists()


def test_invalid_page_geometry_blocks_phase(tmp_path: Path, project: Path, sample_pdf: Path):
    cfg = _pipeline_config(sample_pdf)
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    bad_project = tmp_path / "proj_bad_page"
    bad_project.mkdir()
    bad_cfg = _pipeline_config(
        sample_pdf,
        vision_caller=lambda p: {
            "regions": [
                {"id": "p1_b1", "kind": "paragraph", "text": "Value 42", "bbox": [36, 36, 900, 100]}
            ]
        },
    )
    bad = PhaseOrchestrator(bad_project, config=bad_cfg).run()
    assert bad.status == "validation_failed"
    assert bad.failed_phase == "ingest"
    data = json.loads((bad_project / "project/state.json").read_text())
    codes = {i["code"] for i in data["ingest"]["validator"]["issues"]}
    assert "object_bbox_out_of_bounds" in codes


def test_review_tsv_columns_and_qa_status_after_qa(project: Path, sample_pdf: Path):
    (project / "decisions.json").write_text(json.dumps({"p1_b1": "Emberi 42"}), encoding="utf-8")
    res = PhaseOrchestrator(project, config=_pipeline_config(sample_pdf)).run()
    assert res.status == "complete", res.to_dict()
    for rel, stage in (
        ("translate/review.tsv", "translate"),
        ("translate/final_approved.tsv", "translate"),
    ):
        text = (project / "project/artifacts" / rel).read_text(encoding="utf-8")
        rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
        assert tuple(rows[0]) == REVIEW_TSV_COLUMNS
        assert len(rows[0]) == 10
        assert len(rows[1]) == 10
        assert rows[1][6] == stage
        assert rows[1][7] == "passed"
    statuses = segment_statuses(
        [{"segment_id": "s1"}],
        {"passed": False, "issues": [{"code": "numeric_mismatch", "id": "s1"}]},
        {"passed": False, "issues": []},
    )
    assert statuses["s1"] == ("failed", "numeric_mismatch")


def test_language_config_is_passed_to_numeric_validation():
    validator = __import__("translate.validator", fromlist=["translation_val_validate"])
    res = {
        "rich": {"segments": [{"segment_id": "s1"}]},
        "doc": {"segments": [{"segment_id": "s1", "source_text": "1,5", "target_text": "1.5"}]},
    }
    hu_en = validator.translation_val_validate(
        res, {"source_language": "hu", "target_language": "en"}
    )
    assert hu_en["passed"], hu_en
    default_en_hu = validator.translation_val_validate(res, {})
    assert not default_en_hu["passed"]
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in {i["code"] for i in default_en_hu["issues"]}


def test_cli_runs_pipeline_and_resumes(tmp_path: Path, sample_pdf: Path):
    import contextlib
    from pipeline import cli
    from pipeline.cli import main as cli_main

    pdf = sample_pdf
    workspaces = tmp_path / "workspaces"
    original_build_config = cli.build_config

    def patched_build_config(args):
        return {**original_build_config(args)}

    base = ["run", str(pdf), "--workspaces-dir", str(workspaces), "--mock-mode", "--json"]
    with patch("pipeline.cli.build_config", side_effect=patched_build_config):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(base)
        assert rc == 0
        payload = json.loads(buf.getvalue().strip().splitlines()[-1])
        assert payload["status"] == "complete"
        project = Path(payload["project"])
        assert project.parent == workspaces.resolve()
        assert (project / "uploads" / "sample.pdf").is_file()
        assert not any((r["skipped"] for r in payload["records"]))
        assert (project / "results/target.md").is_file()
        assert (project / "results/source.md").is_file()
        assert (project / "results/final_approved.tsv").is_file()
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            resume_rc = cli_main(["run", str(project), "--mock-mode", "--resume", "--json"])
        assert resume_rc == 0
        payload2 = json.loads(buf2.getvalue().strip().splitlines()[-1])
        assert all((r["skipped"] for r in payload2["records"]))


def test_semantic_evaluator_rejection_not_lost_with_minor_issue():
    segments = [
        {
            "segment_id": "s1",
            "source_text": "The sample contains copper.",
            "target_text": "A minta vasat tartalmaz.",
        }
    ]
    result = evaluate_semantic_qa(
        segments,
        source_language="en",
        target_language="hu",
        config={
            "semantic_evaluator": lambda seg: {"passed": False, "issues": [{"severity": "minor"}]},
            "semantic_evaluate_all": True,
        },
    )
    assert not result["passed"]
    assert "semantic_evaluator_failed" in {i["code"] for i in result["issues"]}


@pytest.mark.parametrize(
    "verdict",
    [
        {"status": "needs_review", "score": 1.0},
        {"adequacy": 1.0, "completeness": float("nan")},
    ],
)
def test_semantic_evaluator_rejects_nonpassing_status_and_nan_subscore(verdict):
    segments = [
        {
            "segment_id": "s1",
            "source_text": "The sample contains copper.",
            "target_text": "A minta vasat tartalmaz.",
        }
    ]

    def evaluator(_seg):
        return verdict

    result = evaluate_semantic_qa(
        segments,
        source_language="en",
        target_language="hu",
        config={"semantic_evaluator": evaluator, "semantic_evaluate_all": True},
    )
    assert not result["passed"]
    assert {"semantic_evaluator_failed", "semantic_evaluator_invalid"} & {
        i["code"] for i in result["issues"]
    }


def test_partial_resume_rejects_stale_branch_even_after_ancestor_rerun(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    base = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {
            "regions": [
                {
                    "id": "p1_b1",
                    "kind": "paragraph",
                    "text": "Original value 42",
                    "bbox": [36, 36, 500, 100],
                }
            ]
        },
    }
    assert PhaseOrchestrator(project, config=base).run().status == "complete"
    changed = {**base, "proofreader": lambda seg: seg["target_text"]}
    resumed = PhaseOrchestrator(
        project, required_phases=["export"], config=changed, resume=True
    ).run()
    assert resumed.status == "validation_failed"
    assert resumed.failed_phase == "export"
    assert "stale_upstream_artifacts" in {i.get("code") for i in resumed.records[-1].issues}


def test_table_cells_are_translated_in_one_bounded_batch():
    from unittest.mock import patch
    from translate.repair import _dispatch_unified_queue

    table_pending = [
        (
            0,
            {"segment_id": "t1", "source_text": "A B", "target_text": "A B"},
            [["A", "B"], ["C", "D"]],
        )
    ]
    targets = [None]

    def translator(seg, glossary):
        return "HU:" + seg["source_text"]

    with patch(
        "translate.repair.run_bounded", return_value=["HU:A", "HU:B", "HU:C", "HU:D"]
    ) as bounded:
        result, _cell_jobs = _dispatch_unified_queue(
            [], table_pending, targets, translator, {}, Path("."), {"provider_max_workers": 4}, "hu"
        )
    assert bounded.call_count == 1
    assert len(bounded.call_args.args[1]) == 4
    assert result[0]["rows"] == [["HU:A", "HU:B"], ["HU:C", "HU:D"]]


def test_markdown_validator_accepts_duplicate_heading_slugs(tmp_path: Path):
    path = tmp_path / "target.md"
    path.write_text(
        "# Title\n\n## Contents\n\n- [Results](#results)\n- [Results](#results-2)\n\n## Results\n\nx\n\n## Results\n\ny\n",  # noqa: E501
        encoding="utf-8",
    )
    issues = _check_markdown(path, "target_text", [], None)
    assert [i for i in issues if i.get("code") == "broken_toc_anchor"] == []


def test_publication_toc_anchor_uses_heading_text_and_dedups(tmp_path: Path):
    path = tmp_path / "target.md"
    path.write_text(
        "# Title\n\n## Contents\n\n- [Results](#results)\n- [Results](#results-2)\n\n## Results\n\na\n\n## Results\n\nb\n",  # noqa: E501
        encoding="utf-8",
    )
    issues = _check_deliverable("target.md", path)
    assert "broken_toc_anchor" not in {i["code"] for i in issues}


def test_semantic_llm_adapter_preserves_explicit_rejection():

    def transport(payload):
        return {
            "choices": [
                {
                    "message": {"content": '{"passed": false, "score": 0.99, "issues": []}'},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }

    evaluator = llm_semantic_evaluator_callable(
        {"llm_provider": "openai", "llm_api": "chat", "llm_model": "m", "llm_transport": transport}
    )
    evaluated = evaluator({"source_text": "A", "target_text": "B"})
    assert evaluated["passed"] is False
    result = evaluate_semantic_qa(
        [
            {
                "segment_id": "s1",
                "source_text": "The sample contains copper.",
                "target_text": "The sample contains copper.",
            }
        ],
        source_language="en",
        target_language="hu",
        config={"semantic_evaluator": evaluator, "semantic_evaluate_all": True},
    )
    assert not result["passed"]
    assert "semantic_evaluator_failed" in {i["code"] for i in result["issues"]}


def test_hu_to_en_structural_validation_runs_and_checks_numbers():
    ok = quality_hard_issues(
        [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 42."}],
        {"source_language": "hu", "target_language": "en"},
    )
    assert ok == []
    bad = quality_hard_issues(
        [{"segment_id": "s1", "source_text": "Az érték 42.", "target_text": "The value 43."}],
        {"source_language": "hu", "target_language": "en"},
    )
    assert "STRUCT_NUMBER_UNIT_MISMATCH" in {i["code"] for i in bad}


def test_evaluator_verdict_requires_boolean_and_passing_status():
    segments = [
        {
            "segment_id": "s1",
            "source_text": "The sample contains copper.",
            "target_text": "A minta vasat tartalmaz.",
        }
    ]
    result = evaluate_semantic_qa(
        segments,
        source_language="en",
        target_language="hu",
        config={
            "semantic_evaluator": lambda seg: {"passed": "false", "score": 1.0},
            "semantic_evaluate_all": True,
        },
    )
    assert not result["passed"]
    assert {"semantic_evaluator_invalid", "semantic_evaluator_failed"} & {
        i["code"] for i in result["issues"]
    }


def test_parallel_wave_runs_p7_p8_concurrently_with_global_cap(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    lock = threading.Lock()
    active = 0
    max_seen = 0
    both_waves_entered = threading.Barrier(2, timeout=5.0)
    phases_seen: set[str] = set()

    def track(phase_tag: str, reply: str) -> str:
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
            first = phase_tag not in phases_seen
            phases_seen.add(phase_tag)
        try:
            if first:
                both_waves_entered.wait()
            time.sleep(0.05)
            return reply
        finally:
            with lock:
                active -= 1

    regions = [
        {"id": "p1_b1", "kind": "paragraph", "text": "First value 11.", "bbox": [36, 36, 500, 80]},
        {
            "id": "p1_b2",
            "kind": "paragraph",
            "text": "Second value 22.",
            "bbox": [36, 90, 500, 130],
        },
        {
            "id": "p1_f1",
            "kind": "figure",
            "text": "Figure 1",
            "bbox": [36, 150, 400, 400],
            "labels": [
                {"label_id": "p1_f1_l1", "text": "Label A 1", "bbox": [50, 170, 150, 200]},
                {"label_id": "p1_f1_l2", "text": "Label B 2", "bbox": [50, 210, 150, 240]},
            ],
        },
    ]
    translations = {
        "First value 11.": "Első érték 11.",
        "Second value 22.": "Második érték 22.",
        "Figure 1": "1. ábra",
    }
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "provider_max_workers": 2,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "translator": lambda seg, g: translations[seg["source_text"]],
        "figure_translator": lambda lbl, g: track("p7", f"HU {lbl['source_text']}"),
        "proofreader": lambda seg: track("p8", seg["target_text"]),
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert [r.phase for r in res.records] == list(CONTRACT_PHASES)
    assert max_seen <= 2
    assert phases_seen == {"p7", "p8"}


def test_p2_figure_failure_preserves_p1_commit_and_resumes(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    regions = [
        {"id": "p1_b1", "kind": "paragraph", "text": "First value 11.", "bbox": [36, 36, 500, 80]},
        {
            "id": "p1_f1",
            "kind": "figure",
            "text": "Figure 1",
            "bbox": [36, 150, 400, 400],
            "labels": [{"label_id": "p1_f1_l1", "text": "Label A 1", "bbox": [50, 170, 150, 200]}],
        },
    ]
    fail_p7 = {"enabled": True}

    def figure_translator(lbl, g):
        if fail_p7["enabled"]:
            raise RuntimeError("figure failure")
        return f"HU {lbl['source_text']}"

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "provider_max_workers": 2,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "translator": lambda seg, g: (
            "1. ábra" if seg["source_text"] == "Figure 1" else "Fordítás " + str(seg["source_text"])
        ),
        "figure_translator": figure_translator,
        "proofreader": lambda seg: seg["target_text"],
    }
    first = PhaseOrchestrator(project, config=cfg).run()
    assert first.status == "validation_failed"
    assert first.failed_phase == "translate"
    state = json.loads((project / "project/state.json").read_text(encoding="utf-8"))
    assert state["ingest"]["passed"]
    assert not state.get("translate", {}).get("passed")
    fail_p7["enabled"] = False
    second = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert second.status == "complete", second.to_dict()
    records = {r.phase: r for r in second.records}
    assert records["ingest"].skipped
    assert not records["translate"].skipped
    assert not records["export"].skipped


def test_quality_qa_reports_minor_linguistic_style_issues():
    issues = quality_qa_issues(
        [
            {
                "segment_id": "s1",
                "source_text": "This is really good.",
                "target_text": "Ez tényleg jó.",
            }
        ],
        {"source_language": "en", "target_language": "hu"},
    )
    assert "LING_STYLE_COLLOQUIAL" in {i["code"] for i in issues}


def test_p6_unified_queue_batches_prose_and_table_cells_together():
    from translate.repair import _translate_unified_and_repair

    pending = [(0, {"segment_id": "s1", "source_text": "Intro text", "target_text": ""})]
    table_pending = [
        (1, {"segment_id": "t1", "source_text": "A B", "target_text": ""}, [["A", "B"], ["C", "D"]])
    ]
    targets: list[str | None] = [None, None]

    def translator(seg, glossary):
        return "HU:" + seg["source_text"]

    with patch(
        "translate.repair.run_bounded",
        return_value=["HU:Intro text", "HU:A", "HU:B", "HU:C", "HU:D"],
    ) as bounded:
        table_targets = _translate_unified_and_repair(
            pending,
            table_pending,
            targets,
            translator,
            {},
            Path("."),
            {"provider_max_workers": 4, "max_repair_attempts": 0},
            "en",
            "hu",
            {},
        )
    assert bounded.call_count == 1
    assert len(bounded.call_args.args[1]) == 5
    assert targets[0] == "HU:Intro text"
    assert table_targets[1]["rows"] == [["HU:A", "HU:B"], ["HU:C", "HU:D"]]


def test_semantic_qa_parallelizes_judge_and_backtranslation(tmp_path: Path):
    segments = [
        {
            "segment_id": f"s{idx}",
            "source_text": f"The neural network trains on cluster {idx} efficiently.",
            "target_text": f"A neurális hálózat hatékonyan tanul a {idx}. fürtön.",
        }
        for idx in (1, 2)
    ]
    concurrent_barrier = threading.Barrier(4, timeout=5.0)

    def parallel_judge(seg):
        concurrent_barrier.wait()
        return {"score": 0.95, "issues": []}

    def parallel_reverse(tgt, src_l, tgt_l):
        concurrent_barrier.wait()
        idx = "1" if "1." in tgt else "2"
        return f"The neural network trains on cluster {idx} efficiently."

    result = evaluate_semantic_qa(
        segments,
        source_language="en",
        target_language="hu",
        config={
            "run_id": "r-sem-parallel",
            "provider_max_workers": 4,
            "semantic_evaluate_all": True,
            "reverse_translate_all": True,
            "semantic_evaluator": parallel_judge,
            "reverse_translator": parallel_reverse,
        },
        project=tmp_path,
        phase="translate",
    )
    assert result["passed"], result
    assert [item["id"] for item in result["semantic_checked"]] == ["s1", "s2"]
    assert [item["id"] for item in result["reverse_checked"]] == ["s1", "s2"]


def test_quality_adapter_parallel_chunks_match_serial_results():
    segments = [
        {
            "segment_id": f"s{i}",
            "source_text": f"The learning rate is {i}.",
            "target_text": f"A tanulási sebesség {i}.",
        }
        if i == 3
        else {
            "segment_id": f"s{i}",
            "source_text": f"Value {i} is shown.",
            "target_text": f"Az érték {i} látható.",
        }
        for i in range(1, 13)
    ]
    segments[0] = {
        "segment_id": "s1",
        "source_text": "Look at this.",
        "target_text": "Nézd meg ezt.",
    }
    segments[9] = {
        "segment_id": "s10",
        "source_text": "Look at this.",
        "target_text": "Nézze meg ezt.",
    }
    serial_hard = quality_hard_issues(segments, {"cpu_max_workers": 1})
    parallel_hard = quality_hard_issues(segments, {"cpu_max_workers": 4})
    assert parallel_hard == serial_hard
    serial_qa = quality_qa_issues(segments, {"cpu_max_workers": 1})
    parallel_qa = quality_qa_issues(segments, {"cpu_max_workers": 4})
    assert parallel_qa == serial_qa


def test_p9_markdown_export_parallelizes_assets_and_renders(tmp_path: Path):
    from export.markdown_export import export_markdown

    root = tmp_path
    target_dir = root / "target"
    assets_src = target_dir / "assets"
    assets_src.mkdir(parents=True)
    (assets_src / "001_fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfig1")
    (assets_src / "002_fig2.png").write_bytes(b"\x89PNG\r\n\x1a\nfig2")
    (target_dir / "target_document.json").write_text(
        json.dumps(
            {
                "pages": [
                    {
                        "page": 1,
                        "objects": [
                            {
                                "id": "p1_h1",
                                "kind": "heading",
                                "text": "Intro",
                                "target_text": "Bevezetés",
                            },
                            {
                                "id": "p1_f1",
                                "kind": "figure",
                                "text": "Fig 1",
                                "target_text": "1. ábra",
                                "figure": {"asset_path": "assets/001_fig1.png"},
                            },
                        ],
                    },
                    {
                        "page": 2,
                        "objects": [
                            {
                                "id": "p2_f1",
                                "kind": "figure",
                                "text": "Fig 2",
                                "target_text": "2. ábra",
                                "figure": {"asset_path": "assets/002_fig2.png"},
                            }
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    out_dir = root / "out"
    res = export_markdown(root, out_dir, {"cpu_max_workers": 2}, target_dir=target_dir)
    assert res["figure_refs"] == ["images/001_fig1.png", "images/002_fig2.png"]
    assert [k for k, _ in res["asset_paths"]] == ["image_001_fig1", "image_002_fig2"]
    assert (out_dir / "images/001_fig1.png").is_file()
    assert (out_dir / "images/002_fig2.png").is_file()
    assert "![1. ábra](images/001_fig1.png)" in res["target_md"].read_text(encoding="utf-8")
    assert "![Fig 2](images/002_fig2.png)" in res["source_md"].read_text(encoding="utf-8")


def test_p6_selectively_escalates_only_flagged_sentences_to_strong_model(
    tmp_path: Path, minimal_pdf: bytes
):
    root = tmp_path
    project = root / "proj"
    pdf = root / "sample.pdf"
    pdf.write_bytes(minimal_pdf)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "The error increases as the temperature rises.",
            "bbox": [36, 36, 500, 80],
        },
        {
            "id": "p1_b2",
            "kind": "paragraph",
            "text": "Models are trained on data.",
            "bbox": [36, 90, 500, 130],
        },
    ]
    strong_calls = []

    def weak(seg, glossary=None):
        if "error" in seg["source_text"]:
            return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}
        return {"text": "A modelleket adatokon tanítják.", "usage": {}}

    def strong(seg, glossary=None):
        strong_calls.append(seg)
        return {"text": "A hiba növekszik, ahogy a hőmérséklet emelkedik.", "usage": {}}

    def judge(seg):
        target = str(seg.get("target_text") or "")
        if "error" in str(seg.get("source_text") or ""):
            if "növekszik" not in target:
                return {
                    "passed": True,
                    "score": 0.2,
                    "issues": [
                        {"category": "polarity", "severity": "major", "message": "wrong direction"}
                    ],
                }
            return {"passed": True, "score": 0.95, "issues": []}
        return {"passed": True, "score": 0.95, "issues": []}

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
        "translator": weak,
        "escalation_translator": strong,
        "semantic_evaluator": judge,
        "semantic_evaluate_all": True,
        "max_repair_attempts": 0,
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert len(strong_calls) == 1
    assert strong_calls[0]["source_text"] == "The error increases as the temperature rises."
    assert "semantic_evaluator_issue" in {
        i.get("code") for i in strong_calls[0].get("validation_issues", [])
    }
    doc = read_json(project / "project/artifacts/translate/translation.json")
    by_id = {s["segment_id"]: s["target_text"] for s in doc["segments"]}
    assert by_id["p1_b1"] == "A hiba növekszik, ahogy a hőmérséklet emelkedik."
    assert by_id["p1_b2"] == "A modelleket adatokon tanítják."
    assert not (project / "project/review/translate_human_review.tsv").exists()


def test_p6_writes_per_sentence_human_review_queue_and_accepts_review_tsv(
    tmp_path: Path, minimal_pdf: bytes
):
    root = tmp_path
    project = root / "proj"
    pdf = root / "sample.pdf"
    pdf.write_bytes(minimal_pdf)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "The error increases as the temperature rises.",
            "bbox": [36, 36, 500, 100],
        }
    ]

    def weak(seg, glossary=None):
        return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}

    def judge(seg):
        target = str(seg.get("target_text") or "")
        if "növekszik" in target:
            return {"passed": True, "score": 0.95, "issues": []}
        return {
            "passed": True,
            "score": 0.2,
            "issues": [{"category": "polarity", "severity": "major", "message": "wrong direction"}],
        }

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
        "translator": weak,
        "semantic_evaluator": judge,
        "semantic_evaluate_all": True,
        "max_repair_attempts": 0,
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.failed_phase == "translate"
    review_path = project / "project/review/translate_human_review.tsv"
    assert review_path.is_file()
    rows = [line.split("\t") for line in review_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0][0] == "alignment_id"
    assert rows[1][0] == "p1_b1:s1"
    assert rows[1][7] == "needs_review"
    assert "semantic_evaluator_issue" in rows[1][8]
    assert rows[1][9] == ""
    rows[1][9] = "A hiba növekszik, ahogy a hőmérséklet emelkedik."
    review_path.write_text("\n".join(("\t".join(r) for r in rows)) + "\n", encoding="utf-8")
    res2 = PhaseOrchestrator(
        project, config={**cfg, "review_tsv_path": str(review_path)}, resume=True
    ).run()
    assert res2.status == "complete", res2.to_dict()
    doc = read_json(project / "project/artifacts/translate/translation.json")
    assert doc["segments"][0]["target_text"] == "A hiba növekszik, ahogy a hőmérséklet emelkedik."


def test_p2_figures_and_proofread_run_concurrently(tmp_path: Path, project: Path, sample_pdf: Path):
    pdf = sample_pdf
    overlap_barrier = threading.Barrier(2, timeout=5.0)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 80],
        },
        {
            "id": "p1_f1",
            "kind": "figure",
            "text": "Figure 1",
            "bbox": [36, 120, 400, 360],
            "labels": [{"label_id": "p1_f1_l1", "text": "Input 10", "bbox": [50, 140, 160, 170]}],
        },
    ]
    first_call = {"proof": True, "figure": True}
    first_lock = threading.Lock()

    def crossed(kind, value):
        with first_lock:
            should_wait = first_call[kind]
            first_call[kind] = False
        if should_wait:
            overlap_barrier.wait()
        return value

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "provider_max_workers": 2,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "translator": lambda seg, g: (
            "1. ábra" if seg["source_text"] == "Figure 1" else "Eredeti érték 42."
        ),
        "proofreader": lambda seg: crossed("proof", seg["target_text"]),
        "figure_translator": lambda lbl, g: crossed("figure", f"HU {lbl['source_text']}"),
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert [r.phase for r in res.records] == list(CONTRACT_PHASES)


def test_full_3stage_concurrency_and_global_semaphore_cap(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    lock = threading.Lock()
    active = 0
    max_seen = 0
    cross_branch_barrier = threading.Barrier(2, timeout=5.0)
    phases_entered: set[str] = set()

    def guarded_call(tag: str, fn):
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
            first = tag not in phases_entered
            phases_entered.add(tag)
        try:
            if tag in {"p7", "p8"} and first:
                cross_branch_barrier.wait()
            time.sleep(0.03)
            return fn()
        finally:
            with lock:
                active -= 1

    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 80],
        },
        {
            "id": "p1_f1",
            "kind": "figure",
            "text": "Figure 1",
            "bbox": [36, 120, 400, 360],
            "labels": [{"label_id": "p1_f1_l1", "text": "Input 10", "bbox": [50, 140, 160, 170]}],
        },
    ]
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "provider_max_workers": 2,
        "cpu_max_workers": 2,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "translator": lambda seg, g: guarded_call(
            "p6", lambda: "1. ábra" if seg["source_text"] == "Figure 1" else "Eredeti érték 42."
        ),
        "figure_translator": lambda lbl, g: guarded_call("p7", lambda: f"HU {lbl['source_text']}"),
        "proofreader": lambda seg: guarded_call("p8", lambda: seg["target_text"]),
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert [r.phase for r in res.records] == list(CONTRACT_PHASES)
    assert max_seen <= 2
    assert phases_entered == {"p6", "p7", "p8"}
    assert (project / "results/target.md").is_file()
    assert (project / "results/final_approved.tsv").is_file()


def test_stage_failure_preserves_upstream_commits_and_resumes_cleanly(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 80],
        }
    ]
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "provider_max_workers": 3,
        "vision_caller": lambda p: {"regions": [dict(r) for r in regions]},
        "translator": lambda seg, g: "Eredeti érték 42.",
        "proofreader": lambda seg: seg["target_text"],
    }
    with patch("export.phase.assembler.build_target", side_effect=RuntimeError("boom")):
        first = PhaseOrchestrator(project, config=cfg).run()
    assert first.status == "validation_failed", first.to_dict()
    assert first.failed_phase == "export"
    assert not (project / "results").exists()
    assert not (project / "_staging").exists()
    state = json.loads((project / "project/state.json").read_text(encoding="utf-8"))
    assert state["ingest"]["passed"]
    assert state["translate"]["passed"]
    assert not state.get("export", {}).get("passed")
    second = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert second.status == "complete", second.to_dict()
    assert [r.phase for r in second.records] == list(CONTRACT_PHASES)
    by_phase = {r.phase: r for r in second.records}
    for skipped_phase in ("ingest", "translate"):
        assert by_phase[skipped_phase].skipped, f"{skipped_phase} should be reused on resume"
    assert not by_phase["export"].skipped
    assert (project / "results/target.md").is_file()
    assert "Eredeti érték 42." in (project / "results/target.md").read_text(encoding="utf-8")


def test_p6_human_fallback_strong_model_records_override(tmp_path: Path, minimal_pdf: bytes):
    root = tmp_path
    project = root / "proj"
    pdf = root / "sample.pdf"
    pdf.write_bytes(minimal_pdf)
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "The error increases as the temperature rises.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    strong_calls = []

    def weak(seg, glossary=None):
        return {"text": "A hiba csökken, ahogy a hőmérséklet emelkedik.", "usage": {}}

    def strong(seg, glossary=None):
        strong_calls.append(seg)
        return {"text": "A hiba növekszik, ahogy a hőmérséklet emelkedik.", "usage": {}}

    def judge(seg):
        if "növekszik" in str(seg.get("target_text") or ""):
            return {"passed": True, "score": 0.95, "issues": []}
        return {
            "passed": True,
            "score": 0.2,
            "issues": [{"category": "polarity", "severity": "major", "message": "wrong direction"}],
        }

    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda p: {"regions": regions},
        "translator": weak,
        "escalation_translator": strong,
        "semantic_evaluator": judge,
        "semantic_evaluate_all": True,
        "human_review_fallback": "strong",
        "max_repair_attempts": 0,
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert len(strong_calls) == 1
    decisions = read_json(project / "decisions.json")
    assert decisions["p1_b1"] == "A hiba növekszik, ahogy a hőmérséklet emelkedik."
    doc = read_json(project / "project/artifacts/translate/translation.json")
    assert doc["segments"][0]["target_text"] == "A hiba növekszik, ahogy a hőmérséklet emelkedik."
    assert not (project / "project/review/translate_human_review.tsv").exists()


def test_strong_model_is_used_for_semantic_judge_and_translator_worker_stays_fast():
    from pipeline.llm import build_provider_callables

    models: list[str] = []

    def transport(payload):
        models.append(str(payload.get("model") or ""))
        content = (
            json.dumps({"score": 0.9, "issues": []})
            if "independent bilingual" in str(payload["messages"][0]["content"])
            else "fordítás"
        )
        return {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        }

    cfg = {
        "llm_model": "worker-model",
        "llm_strong_model": "strong-model",
        "llm_provider": "fake",
        "llm_transport": transport,
        "llm_pricing_usd_per_million": {"input": 1.0, "output": 1.0, "cached_input": 0.0},
        "enable_reverse_translation": True,
    }
    providers = build_provider_callables(cfg)
    providers["translator"]({"source_text": "Hello"}, {})
    providers["semantic_evaluator"]({"source_text": "Hello", "target_text": "Szia"})
    providers["reverse_translator"]("Szia", "hu", "en")
    assert models == ["worker-model", "strong-model", "strong-model"]


def test_publication_exception_is_structured_and_cleans_staging(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42",
            "bbox": [36, 36, 500, 100],
        }
    ]
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
    }
    with patch("pipeline.publication.publish_project", side_effect=OSError("disk full")):
        result = PhaseOrchestrator(project, config=cfg).run()
    assert result.status == "validation_failed"
    assert result.failed_phase == "publication"
    assert "publication_exception" in {i.get("code") for i in result.records[-1].issues}
    assert list(project.glob(".results.staging-*")) == []


def test_hungarian_ordinal_cross_refs_and_non_prefix_negation_do_not_false_flag():
    from pipeline.semantic_qa import evaluate_semantic_qa, negation_mismatch
    from quality.checks import _structural_segment_issues

    def check(seg_id, src, tgt):
        return _structural_segment_issues(seg_id, src, tgt, source_locale="EN", target_locale="HU")

    issues = check(
        "p1_b17",
        "See Fig. 1 and equation (9) with 1,425 sweeps.",
        "Lásd az 1. ábrát és a (9)-es egyenletet 1 425 futtatással.",
    )
    assert issues == []
    assert (
        check("p1_b20", "Using equations (1) and (2).", "Az (1)-es és (2)-es egyenletet használva.")
        == []
    )
    assert (
        check("p1_b21", "Using equations (1) and (2).", "Az 1. és a 2. egyenletet használva.") == []
    )
    assert check("p1_b35", "We trained for 1,500 sweeps.", "1.500 végigfutásra tanítottunk.") == []
    assert not negation_mismatch(
        "Non-linear units receive non-zero activations.",
        "A nem lineáris egységek nem nulla aktivációkat kapnak.",
    )
    sem = evaluate_semantic_qa(
        [
            {
                "segment_id": "s1",
                "source_text": "The error increases with non-zero inputs.",
                "target_text": "A hiba növekszik nem nulla bemenetek esetén.",
            }
        ],
        source_language="en",
        target_language="hu",
        config={"mock_mode": True},
    )
    assert sem["passed"], sem


def test_export_and_publication_produce_valid_target_docx(tmp_path: Path, minimal_pdf: bytes):
    from core.multiformat_ingest import ingest_to_document_model
    from export.validator import validate

    source_pdf = tmp_path / "sample.pdf"
    source_pdf.write_bytes(minimal_pdf)
    project = tmp_path / "workspace"
    regions = [
        {
            "id": "p1_b1",
            "kind": "paragraph",
            "text": "Original value 42.",
            "bbox": [36, 36, 500, 100],
        }
    ]
    result = PhaseOrchestrator(
        project,
        config={
            "source_pdf": str(source_pdf),
            "source_language": "en",
            "target_language": "hu",
            "mock_mode": True,
            "vision_caller": lambda page: {"regions": [dict(r) for r in regions]},
        },
    ).run()
    assert result.status == "complete", result.to_dict()
    p9_dir = project / "project" / "artifacts" / "export"
    staged_docx = p9_dir / "target.docx"
    published_docx = project / "results" / "target.docx"
    assert staged_docx.is_file()
    assert published_docx.is_file()
    state = json.loads((project / "project/state.json").read_text(encoding="utf-8"))
    p9_outputs = state["export"]["outputs"]
    assert "target_docx" in p9_outputs
    summary = json.loads((project / "results" / "summary.json").read_text(encoding="utf-8"))
    assert "target.docx" in summary["deliverables"]
    assert summary["deliverables"]["target.docx"]["sha256"] == p9_outputs["target_docx"]["sha256"]
    parsed = ingest_to_document_model(published_docx)
    assert parsed["source_format"] == "docx"
    assert len(parsed["pages"][0]["objects"]) > 0
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not-a-zip")
    invalid_rep = validate(
        {
            "doc": {"pages": [{"page": 1, "width": 595.0, "height": 842.0, "objects": []}]},
            "docx_path": bad_docx,
        }
    )
    assert not invalid_rep["passed"]
    assert "invalid_target_docx" in {i["code"] for i in invalid_rep["issues"]}


def test_translate_repairs_defective_table_cell(project: Path):
    from core.io_utils import write_json
    from pipeline.state import PhaseRequest, commit_phase_result, staging_phase_dir
    from translate.phase import phase as p6_phase

    staged_p3 = staging_phase_dir(project, "r1", "ingest")
    model_path = staged_p3 / "document_model.json"
    write_json(
        model_path,
        {
            "schema_version": 1,
            "phase": "ingest",
            "source_sha256": "a" * 64,
            "page_count": 1,
            "pages": [
                {
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [
                        {
                            "id": "p1_t1",
                            "page": 1,
                            "reading_order": 1,
                            "kind": "table",
                            "text": "accuracy 95.5%",
                            "bbox": [36.0, 36.0, 400.0, 120.0],
                            "table": {"rows": [["accuracy 95.5%"]]},
                        }
                    ],
                }
            ],
        },
    )
    page_gate = staged_p3 / "pages" / "page_gate.json"
    write_json(page_gate, {"status": "passed", "passed": True, "pages": [1]})
    ok = {"status": "passed", "passed": True, "issues": []}
    commit_phase_result(
        phase="ingest",
        project=project,
        validator_report=ok,
        qa_report=ok,
        inputs={},
        outputs={"document_model": model_path, "page_gate": page_gate},
        staged_dir=staged_p3,
    )
    calls: list[dict] = []

    def fake_translator(seg, glossary=None):
        calls.append(dict(seg))
        if int(seg.get("repair_attempt") or 0) == 0:
            return "hibás"
        return "pontosság 95,5%"

    res = p6_phase.run(
        PhaseRequest(
            phase="translate",
            project=project,
            config={
                "run_id": "r1",
                "source_language": "en",
                "target_language": "hu",
                "translator": fake_translator,
                "max_repair_attempts": 2,
            },
        )
    )
    assert res.passed
    assert any((int(c.get("repair_attempt") or 0) == 1 for c in calls))
    trans = json.loads(
        (project / "project" / "artifacts" / "translate" / "translation.json").read_text(
            encoding="utf-8"
        )
    )
    seg = trans["segments"][0]
    assert seg["target_table"]["rows"][0][0] == "pontosság 95,5%"
    assert "95,5%" in seg["target_text"]


def test_markdown_validator_accepts_escaped_table_pipes_and_newlines(tmp_path: Path):
    from core.schema import ordered_page_objects
    from export.markdown_export import render_markdown
    from export.validator import _check_markdown

    pages = [
        {
            "page": 1,
            "objects": [
                {
                    "id": "p1_t1",
                    "kind": "table",
                    "text": "A | B",
                    "target_text": "A | B",
                    "target_table": {"rows": [["Expr", "Notes"], ["|x| + 1", "line1\nline2"]]},
                }
            ],
        }
    ]
    md_path = tmp_path / "target.md"
    md_path.write_text(render_markdown(pages, "target_text", "Doc"), encoding="utf-8")
    issues = _check_markdown(md_path, "target_text", ordered_page_objects(pages[0]), None)
    assert issues == []


def test_p6_qa_skips_llm_semantic_eval_for_human_overridden_segments():
    from translate.validator import translation_qa_evaluate as p6_qa_evaluate

    called_ids: list[str] = []

    def judge(seg: dict[str, object]) -> dict[str, object]:
        called_ids.append(str(seg.get("segment_id") or ""))
        return {"passed": True, "score": 0.99, "issues": []}

    res = {
        "decisions": {"s1": "Emberi fordítás."},
        "doc": {
            "source_language": "en",
            "target_language": "hu",
            "segments": [
                {"segment_id": "s1", "source_text": "Hello.", "target_text": "Emberi fordítás."},
                {"segment_id": "s2", "source_text": "World.", "target_text": "Világ."},
            ],
        },
    }
    report = p6_qa_evaluate(
        res,
        {
            "semantic_evaluator": judge,
            "semantic_evaluate_all": True,
            "reverse_translate_all": False,
        },
    )
    assert report["passed"]
    assert called_ids == ["s2"]


def test_table_structure_preserved_and_override_clears_stale_target_table(
    tmp_path: Path, project: Path
):
    from core.io_utils import write_json
    from export.markdown_export import render_markdown
    from translate.translation_implementation import translate

    p3_dir = project / "project/artifacts/ingest"
    p3_dir.mkdir(parents=True)
    write_json(
        p3_dir / "document_model.json",
        {
            "schema_version": 1,
            "source_sha256": "deadbeef",
            "page_count": 1,
            "pages": [
                {
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [
                        {
                            "id": "p1_t1",
                            "page": 1,
                            "reading_order": 1,
                            "kind": "table",
                            "text": "Regularization decreases variance.",
                            "bbox": [36.0, 36.0, 500.0, 120.0],
                            "table": {"rows": [["Regularization decreases variance."]]},
                        }
                    ],
                }
            ],
        },
    )
    out_p6 = project / "project/artifacts/translate"
    out_p6.mkdir(parents=True)
    res1 = translate(
        project,
        out_p6,
        {
            "mock_mode": True,
            "max_repair_attempts": 0,
            "translator": lambda seg, g=None: "A regularizáció növeli a varianciát.",
            "semantic_evaluator": lambda seg: {
                "passed": False,
                "score": 0.2,
                "issues": [
                    {"category": "polarity", "severity": "major", "message": "decreases -> növeli"}
                ],
            },
            "semantic_evaluate_all": True,
        },
    )
    assert res1["passed"]
    review_tsv = project / "project/review/translate_human_review.tsv"
    assert review_tsv.is_file()
    assert "p1_t1:s1" in review_tsv.read_text(encoding="utf-8")
    write_json(project / "decisions.json", {"p1_t1": "A regularizáció csökkenti a varianciát."})
    res2 = translate(
        project,
        out_p6,
        {
            "mock_mode": True,
            "max_repair_attempts": 0,
            "translator": lambda seg, g=None: "A regularizáció növeli a varianciát.",
        },
    )
    seg_p6 = res2["doc"]["segments"][0]
    assert seg_p6["target_text"] == "A regularizáció csökkenti a varianciát."
    assert "target_table" not in seg_p6
    out_p8 = project / "project/artifacts/translate"
    out_p8.mkdir(parents=True, exist_ok=True)
    res3 = proofread(project, out_p8, {"mock_mode": True})
    seg_p8 = res3["doc"]["segments"][0]
    assert seg_p8["target_text"] == "A regularizáció csökkenti a varianciát."
    assert "target_table" not in seg_p8
    md = render_markdown(
        [
            {
                "page": 1,
                "objects": [
                    {
                        **seg_p8,
                        "id": "p1_t1",
                        "kind": "table",
                        "text": "Regularization decreases variance.",
                    }
                ],
            }
        ],
        "target_text",
        "Doc",
    )
    assert "A regularizáció csökkenti a varianciát." in md
    assert "növeli" not in md
    from pipeline.review_export import assemble_export_document
    from translate.translation_implementation import _assemble_translated

    table_root = tmp_path / "table_case"
    seg = {
        "segment_id": "p1_t1",
        "page": 1,
        "kind": "table",
        "source_text": "A B",
        "table": {"rows": [["A", "B"]]},
    }
    table_targets = {0: {"rows": [["Első", "Második"]]}}
    decisions = {"p1_t1": "Első Második"}
    assembled = _assemble_translated(
        [(seg, {}, seg)], ["Első Második"], table_targets, decisions=decisions
    )
    assert assembled[0].get("target_table") == {"rows": [["Első", "Második"]]}
    overridden = _assemble_translated(
        [(seg, {}, seg)], ["Egyedi szöveg"], table_targets, decisions={"p1_t1": "Egyedi szöveg"}
    )
    assert "target_table" not in overridden[0]
    trans_dir = table_root / "project" / "artifacts" / "translate"
    ingest_dir = table_root / "project" / "artifacts" / "ingest"
    write_json(trans_dir / "translation.json", {"lock_id": "l1", "segments": assembled})
    write_json(
        ingest_dir / "document_model.json",
        {
            "pages": [
                {
                    "page": 1,
                    "width": 595.0,
                    "height": 842.0,
                    "objects": [
                        {
                            "id": "p1_t1",
                            "kind": "table",
                            "text": "A B",
                            "table": {"rows": [["A", "B"]]},
                        }
                    ],
                }
            ]
        },
    )
    write_json(table_root / "decisions.json", decisions)
    proof_res = proofread(table_root, trans_dir, {"mock_mode": True})
    assert proof_res["doc"]["segments"][0].get("target_table") == {"rows": [["Első", "Második"]]}
    export_doc, _segs, _drafts = assemble_export_document(table_root, decisions)
    assert export_doc["pages"][0]["objects"][0].get("target_table") == {
        "rows": [["Első", "Második"]]
    }


def test_markdown_and_docx_preserve_two_column_reading_order_and_equations(tmp_path: Path):
    import zipfile
    from core.docx_export import render_docx_bytes
    from core.schema import ordered_page_objects
    from export.markdown_export import render_markdown
    from export.validator import _check_markdown

    pages = [
        {
            "page": 1,
            "width": 595.0,
            "height": 842.0,
            "objects": [
                {
                    "id": "p1_title",
                    "kind": "title",
                    "text": "Title",
                    "target_text": "Cím",
                    "bbox": [36, 36, 559, 60],
                },
                {
                    "id": "p1_l1",
                    "kind": "paragraph",
                    "text": "Left 1",
                    "target_text": "Bal első",
                    "bbox": [36, 80, 285, 110],
                },
                {
                    "id": "p1_r1",
                    "kind": "paragraph",
                    "text": "Right 1",
                    "target_text": "Jobb első",
                    "bbox": [310, 85, 559, 115],
                },
                {
                    "id": "p1_l2",
                    "kind": "paragraph",
                    "text": "Left 2",
                    "target_text": "Bal második",
                    "bbox": [36, 130, 285, 160],
                },
                {
                    "id": "p1_eq1",
                    "kind": "equation",
                    "text": "x_t = W x_{t-1} + b",
                    "target_text": "x_t = W x_{t-1} + b",
                    "bbox": [36, 170, 285, 195],
                },
                {
                    "id": "p1_tbl",
                    "kind": "table",
                    "text": "Fallback row",
                    "target_text": "Tartalék sor",
                    "table": {"rows": [[""]]},
                    "target_table": {"rows": [[""]]},
                },
            ],
        }
    ]
    md = render_markdown(pages, "target_text", "Doc")
    assert md.index("Cím") < md.index("Bal első")
    assert md.index("Bal első") < md.index("Bal második")
    assert md.index("Bal második") < md.index("Jobb első")
    assert "$$\nx_{t} = W x_{t-1} + b\n$$" in md
    assert "Tartalék sor" in md
    md_path = tmp_path / "target.md"
    md_path.write_text(md, encoding="utf-8")
    assert _check_markdown(md_path, "target_text", ordered_page_objects(pages[0]), None) == []
    docx_bytes = render_docx_bytes({"pages": pages}, text_key="target_text")
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    assert xml.index("Bal első") < xml.index("Bal második")
    assert xml.index("Bal második") < xml.index("Jobb első")
    assert "Tartalék sor" in xml


def test_mock_mode_proofread_skips_placeholder_glossary_fidelity():
    from translate.validator import proofread_qa_evaluate as p8_qa_evaluate
    from translate.validator import proofread_val_validate as p8_validate

    seg = {
        "segment_id": "p1_b1",
        "section": "Intro",
        "furniture": False,
        "source_text": "Dropout reduces overfitting in neural networks.",
        "target_text": "[HU] Dropout reduces overfitting in neural networks.",
        "classification": "translatable",
    }
    res = {
        "passed": True,
        "doc": {
            "lock_id": "L1",
            "source_language": "en",
            "target_language": "hu",
            "segments": [seg],
        },
        "trans": {
            "lock_id": "L1",
            "glossary": {"neural network": "neurális hálózat"},
            "segments": [seg],
        },
        "decisions": {},
    }
    cfg = {"mock_mode": True}
    assert p8_validate(res, cfg)["passed"]
    assert p8_qa_evaluate(res, cfg)["passed"]


def test_merge_component_models_normalizes_asset_paths(tmp_path: Path) -> None:

    def component() -> dict[str, object]:
        return {
            "source_format": "pdf",
            "mode": "pdf",
            "asset_paths": [],
            "doc": {
                "pages": [
                    {
                        "page": 1,
                        "width": 100.0,
                        "height": 100.0,
                        "assets": [
                            {
                                "id": "p1_img1",
                                "source_file": "image.png",
                                "asset_path": "project/artifacts/ingest/assets/image.png",
                            }
                        ],
                        "objects": [
                            {
                                "id": "p1_b1",
                                "kind": "figure",
                                "asset_path": "project/artifacts/ingest/assets/image.png",
                            }
                        ],
                    }
                ]
            },
        }

    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    merged, _page_map, _assets = _merge_component_models(
        tmp_path / "ingest", [first, second], [component(), component()]
    )
    first_page, second_page = merged["pages"]
    assert (
        first_page["assets"][0]["asset_path"]
        == "project/artifacts/ingest/sources/source_001/assets/image.png"
    )
    assert (
        second_page["assets"][0]["asset_path"]
        == "project/artifacts/ingest/sources/source_002/assets/image.png"
    )
    assert (
        first_page["objects"][0]["asset_path"]
        == "project/artifacts/ingest/sources/source_001/assets/image.png"
    )
    assert (
        second_page["objects"][0]["asset_path"]
        == "project/artifacts/ingest/sources/source_002/assets/image.png"
    )


def test_multi_pdf_pipeline_translates_figures_from_component_context(tmp_path: Path) -> None:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    pix.set_rect(pix.irect, (200, 30, 30))
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(pix.tobytes("png"))
    first = tmp_path / "a.pdf"
    second = tmp_path / "b.pdf"
    _write_pdf_with_image(first, image_path, "First figure caption text.")
    _write_pdf_with_image(second, image_path, "Second figure caption text.")
    project = tmp_path / "proj"
    project.mkdir()

    def vision(_page: object) -> dict[str, object]:
        return {
            "regions": [
                {
                    "id": "p1_b1",
                    "kind": "paragraph",
                    "text": "Figure caption text.",
                    "bbox": [36, 36, 500, 100],
                },
                {"id": "p1_img1", "kind": "image", "text": "", "bbox": [100, 120, 300, 300]},
            ]
        }

    cfg = {
        "source_documents": [str(first), str(second)],
        "mock_mode": True,
        "vision_caller": vision,
        "kb_dir": str(tmp_path / "kb"),
    }
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    figures = read_json(project / "project" / "artifacts" / "translate" / "figures.json")
    assert set(figures["figures"]) == {"p1_img1", "p2_b2"}


def test_proofread_reverts_any_introduced_regression_on_edited_segment(tmp_path: Path) -> None:
    out_path = tmp_path / "proofread_final.json"
    proof_res = {
        "doc": {"segments": [{"segment_id": "s1", "target_text": "BROKEN"}]},
        "decisions": {},
        "out_path": out_path,
    }
    trans_doc = {"segments": [{"segment_id": "s1", "target_text": "VERIFIED DRAFT"}]}
    changed = _revert_proofread_regressions(
        tmp_path,
        proof_res,
        trans_doc,
        ({"issues": [{"code": "glossary_term_missing", "id": "s1"}]}, {"issues": []}),
    )
    assert changed is True
    assert proof_res["doc"]["segments"][0]["target_text"] == "VERIFIED DRAFT"
    assert read_json(out_path)["segments"][0]["target_text"] == "VERIFIED DRAFT"


def test_finalize_preserves_multisentence_review_proposals(tmp_path: Path, kb_env) -> None:
    source = tmp_path / "doc.md"
    source.write_text("# Title\n\nFirst sentence here. Second sentence here.\n", encoding="utf-8")
    project = tmp_path / "proj"
    project.mkdir()
    cfg = {"source_document": str(source), "mock_mode": True, "kb_dir": str(tmp_path / "kb")}
    assert PhaseOrchestrator(project, config=cfg).run().status == "complete"
    store = ReviewStore(project, kb_paths=kb_env.paths)
    queue = store.get_queue()
    aid = queue["items"][-1]["alignment_id"]
    assert aid == "p1_b2:s2"
    store.save_proposal(aid, "Második javított mondat.")
    result = finalize_and_export(store, pipeline_config=cfg)
    assert result["exported"] is True
    after = store.get_queue()
    assert after["resolved"] == 1
    item = store.get_item(aid)
    assert item is not None
    assert item["proposed_target_text"] == "Második javított mondat."
    artifact_review = project / "project" / "artifacts" / "translate" / "review.tsv"
    assert "Második javított mondat." in artifact_review.read_text(encoding="utf-8")
    proof = read_json(project / "project" / "artifacts" / "translate" / "proofread_final.json")
    target = next((s["target_text"] for s in proof["segments"] if s["segment_id"] == "p1_b2"))
    assert "First sentence here." in target
    assert "Második javított mondat." in target


def test_review_store_overlays_decisions_and_clears_on_explicit_reset(
    tmp_path: Path, write_review, kb_env
) -> None:
    project = tmp_path / "proj"
    tsv = project / "project" / "artifacts" / "translate" / "review.tsv"
    write_review(
        tsv,
        [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "S",
                "source_text": "The model uses 16 GB.",
                "target_text": "A modell 32 GB.",
            }
        ],
        "translate",
        {"p1_b1": ("needs_review", "numeric_mismatch")},
    )
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "A modell 16 GB."}, ensure_ascii=False), encoding="utf-8"
    )
    store = ReviewStore(project, kb_paths=kb_env.paths)
    queue = store.get_queue()
    assert queue["resolved"] == 1
    item = store.get_item("p1_b1:s1")
    assert item is not None
    assert item["proposed_target_text"] == "A modell 16 GB."
    assert store.export_decisions_json()["total_decisions"] == 1
    assert read_json(project / "decisions.json") == {"p1_b1": "A modell 16 GB."}
    store.save_proposal("p1_b1:s1", "")
    assert read_json(project / "decisions.json") == {}
    assert store.get_queue()["resolved"] == 0


def test_finalize_empty_project_reports_no_segments(tmp_path: Path, kb_env) -> None:
    from pipeline.workspaces import create_empty_workspace

    project = create_empty_workspace(tmp_path / "workspaces", "empty_project")
    store = ReviewStore(project, kb_paths=kb_env.paths)
    with pytest.raises(ValueError, match="No segments to export"):
        finalize_and_export(store, pipeline_config={"mock_mode": True})
    assert not (project / "results").exists()


def test_redraft_item_fails_closed_without_project() -> None:
    store = ReviewStore(None)
    with pytest.raises(ValueError, match="No workspace loaded"):
        redraft_item(store, "p1_b1:s1", lambda seg, g=None: "ok")


def test_semantic_qa_checks_terminology_and_fluency_subscores() -> None:
    res = evaluate_semantic_qa(
        [
            {
                "segment_id": "s1",
                "source_text": "The gradient vanishes.",
                "target_text": "A gradiens eltűnik.",
            }
        ],
        source_language="en",
        target_language="hu",
        config={
            "semantic_evaluator": lambda _seg: {
                "adequacy": 0.95,
                "completeness": 0.95,
                "terminology": 0.1,
                "fluency": 0.9,
                "issues": [],
            },
            "semantic_evaluator_threshold": 0.7,
            "semantic_evaluate_all": True,
        },
    )
    assert res["passed"] is False
    assert any((i["code"] == "semantic_evaluator_mismatch" for i in res["issues"]))


def test_chat_payload_propagates_resolved_service_tier() -> None:
    settings = {"provider": "openai", "model": "gpt-6-luna", "service_tier": "flex", "effort": ""}
    payload = build_chat_completions_payload([{"role": "user", "content": "hi"}], settings, {})
    assert payload.get("service_tier") == "flex"


def test_cli_first_page_overrides_settings_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "settings.json"
    write_json(settings_file, {"pages": "1-5", "model": ""})
    monkeypatch.setenv("PIPELINE_SETTINGS_FILE", str(settings_file))
    parser = cli.build_parser()
    doc = tmp_path / "sample.md"
    doc.write_text("# Title\n\nBody.\n", encoding="utf-8")
    args = parser.parse_args(["run", str(doc), "--first-page"])
    cfg = cli.build_config(args)
    assert cfg["pages"] == [1]
    explicit = parser.parse_args(["run", str(doc), "--pages", "1-3"])
    assert cli.build_config(explicit)["pages"] == [1, 2, 3]


def test_cli_attach_providers_normalizes_strong_model_only_config(tmp_path: Path) -> None:
    cfg: dict[str, object] = {"llm_strong_model": "gpt-6.1-sol"}
    cli._attach_providers(cfg, tmp_path)
    assert cfg.get("llm_model") == "gpt-6.1-sol"
    assert callable(cfg.get("translator"))


def test_multi_file_ingest_writes_model_and_remaps_label_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    def fake_ingest(  # noqa: PLR0913
        project, out_dir, source_path, config, *, progress=None, asset_path_prefix=None
    ):
        archived = out_dir / "source.pdf"
        archived.write_bytes(source_path.read_bytes())
        return {
            "passed": True,
            "mode": "pdf_strict",
            "strict": True,
            "source_format": "pdf",
            "archived": archived,
            "lock": {"lock_id": f"lock-{source_path.name}"},
            "doc": {
                "schema_version": 1,
                "pages": [
                    {
                        "page": 1,
                        "width": 100.0,
                        "height": 100.0,
                        "objects": [
                            {
                                "id": "p1_b1",
                                "kind": "paragraph",
                                "text": "Hello",
                                "labels": [{"label_id": "p1_b1_l1", "target_text": "Label"}],
                            }
                        ],
                    }
                ],
            },
            "asset_paths": [],
        }

    monkeypatch.setattr(ingest_impl, "ingest_document", fake_ingest)
    out_dir = tmp_path / "ingest"
    res = ingest_impl.ingest_documents(tmp_path / "project", out_dir, [first, second], {})
    assert res["passed"] is True
    assert res["mode"] == "multi"
    assert (out_dir / "document_model.json").is_file()
    assert not (out_dir / "source_lock.json").exists()
    assert not (out_dir / "locked" / "document_model.json").exists()
    pages = res["doc"]["pages"]
    assert len(pages) == 2
    first_obj = pages[0]["objects"][0]
    second_obj = pages[1]["objects"][0]
    assert first_obj["id"] == "p1_b1"
    assert first_obj["labels"][0]["label_id"] == "p1_b1_l1"
    assert second_obj["id"] == "p2_b1"
    assert second_obj["labels"][0]["label_id"] == "p2_b1_l1"


def test_write_human_review_prunes_clean_rows_and_refreshes_target(tmp_path: Path) -> None:
    project = tmp_path / "project"
    tsv = review_tsv_path(project)
    _write_review_rows(
        tsv,
        [
            {
                "alignment_id": "p1_b1:s1",
                "source_object_ids": "p1_b1",
                "page": "1",
                "source_text": "Source one.",
                "target_text": "Old draft.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "OLD_CODE",
                "proposed_target_text": "",
            },
            {
                "alignment_id": "p1_b2:s1",
                "source_object_ids": "p1_b2",
                "page": "1",
                "source_text": "Source two.",
                "target_text": "Old stale.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "STALE_CODE",
                "proposed_target_text": "",
            },
            {
                "alignment_id": "p1_b3:s1",
                "source_object_ids": "p1_b3",
                "page": "1",
                "source_text": "Source three.",
                "target_text": "Old b3.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "OLD_CODE",
                "proposed_target_text": "Human b3.",
            },
        ],
    )
    translated = [
        {
            "segment_id": "p1_b1",
            "page": 1,
            "section": "",
            "source_text": "Source one.",
            "target_text": "Updated draft.",
        },
        {
            "segment_id": "p1_b2",
            "page": 1,
            "section": "",
            "source_text": "Source two.",
            "target_text": "Clean now.",
        },
        {
            "segment_id": "p1_b3",
            "page": 1,
            "section": "",
            "source_text": "Source three.",
            "target_text": "New b3.",
        },
        {
            "segment_id": "p1_b4",
            "page": 1,
            "section": "",
            "source_text": "Source four.",
            "target_text": "Brand new.",
        },
    ]
    config = {"review_tsv_path": str(tsv)}
    result = _write_human_review(
        project, translated, {"p1_b1": ["NEW_CODE"], "p1_b4": ["ERR_CODE"]}, config=config
    )
    assert result == tsv
    rows = _read_review_rows(tsv)
    assert set(rows) == {"p1_b1:s1", "p1_b3:s1", "p1_b4:s1"}
    assert rows["p1_b1:s1"]["target_text"] == "Updated draft."
    assert rows["p1_b1:s1"]["review_comment"] == "NEW_CODE"
    assert rows["p1_b1:s1"]["qa_status"] == "needs_review"
    assert rows["p1_b3:s1"]["proposed_target_text"] == "Human b3."
    assert rows["p1_b4:s1"]["qa_status"] == "needs_review"
    _write_human_review(project, translated, {}, config=config)
    rows = _read_review_rows(tsv)
    assert set(rows) == {"p1_b3:s1"}
    _write_review_rows(
        tsv,
        [
            {
                "alignment_id": "p1_b1:s1",
                "source_object_ids": "p1_b1",
                "page": "1",
                "source_text": "Source one.",
                "target_text": "Old draft.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "OLD_CODE",
                "proposed_target_text": "",
            }
        ],
    )
    assert _write_human_review(project, translated, {}, config=config) is None
    assert not tsv.exists()


def test_revalidate_pending_validates_multi_sentence_segment_as_whole(tmp_path: Path) -> None:
    project = tmp_path / "project"
    translation = project / "project" / "artifacts" / "translate" / "translation.json"
    write_json(
        translation,
        {
            "schema_version": 1,
            "lock_id": "l1",
            "source_language": "en",
            "target_language": "hu",
            "glossary": {},
            "segments": [
                {
                    "segment_id": "p1_b1",
                    "page": 1,
                    "section": "",
                    "source_text": "The alpha term appears here. The beta term appears there.",
                    "target_text": "A béta kifejezés itt van. Az alfa kifejezés ott van.",
                    "glossary_hits": {"alpha": "alfa", "beta": "béta"},
                }
            ],
        },
    )
    tsv = review_tsv_path(project)
    _write_review_rows(
        tsv,
        [
            {
                "alignment_id": "p1_b1:s1",
                "source_object_ids": "p1_b1",
                "page": "1",
                "source_text": "The alpha term appears here.",
                "target_text": "A béta kifejezés itt van.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "glossary_term_missing",
                "proposed_target_text": "",
            },
            {
                "alignment_id": "p1_b1:s2",
                "source_object_ids": "p1_b1",
                "page": "1",
                "source_text": "The beta term appears there.",
                "target_text": "Az alfa kifejezés ott van.",
                "stage": "translate",
                "qa_status": "needs_review",
                "review_comment": "glossary_term_missing",
                "proposed_target_text": "",
            },
        ],
    )
    store = ReviewStore(project)
    res = store.revalidate_pending(mark_clean_resolved=True)
    assert res["checked"] == 2
    assert res["now_clean_count"] == 2
    rows = store.read_rows()
    assert all((row["qa_status"] == "passed" for row in rows))
    assert all((row["proposed_target_text"] for row in rows))
