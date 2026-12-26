# ruff: noqa: ARG001, ARG002, ARG005, PLR0915, PLR2004
from __future__ import annotations
import base64
import json
import time
from pathlib import Path
from unittest.mock import patch
import pymupdf
import pytest
from core.io_utils import read_json
from core.multiformat_ingest import ingest_to_document_model
from pipeline.orchestrator import PhaseOrchestrator
from pipeline.state import commit_phase_result, phase_config_fingerprint


def test_atomic_commit_state_failure_preserves_previous_result(project: Path):
    passed = {"status": "passed", "passed": True, "issues": []}
    staged1 = project / "_staging/r1/p1"
    staged1.mkdir(parents=True)
    out1 = staged1 / "result.txt"
    out1.write_text("old", encoding="utf-8")
    commit_phase_result(
        phase="p1_test",
        project=project,
        validator_report=passed,
        qa_report=passed,
        inputs={},
        outputs={"result": out1},
        staged_dir=staged1,
    )
    committed = project / "project/artifacts/p1_test"
    before = (committed / "result.txt").read_text(encoding="utf-8")
    before_state = (project / "project/state.json").read_bytes()
    staged2 = project / "_staging/r2/p1"
    staged2.mkdir(parents=True)
    out2 = staged2 / "result.txt"
    out2.write_text("new", encoding="utf-8")
    with (
        pytest.raises(OSError),
        patch("pipeline.state.update_state_entry", side_effect=OSError("disk full")),
    ):
        commit_phase_result(
            phase="p1_test",
            project=project,
            validator_report=passed,
            qa_report=passed,
            inputs={},
            outputs={"result": out2},
            staged_dir=staged2,
        )
    assert (committed / "result.txt").read_text(encoding="utf-8") == before
    assert (project / "project/state.json").read_bytes() == before_state


def test_gate_reports_redact_known_secrets(project: Path):
    staged = project / "_staging/r1/p1"
    staged.mkdir(parents=True)
    out = staged / "result.txt"
    out.write_text("ok", encoding="utf-8")
    commit_phase_result(
        phase="p1_test",
        project=project,
        validator_report={"status": "passed", "passed": True, "issues": []},
        qa_report={
            "status": "passed",
            "passed": True,
            "issues": [{"code": "leak", "message": "token TOPSECRET_123"}],
        },
        inputs={},
        outputs={"result": out},
        staged_dir=staged,
        config={"llm_api_key": "TOPSECRET_123"},
    )
    state_text = (project / "project/state.json").read_text(encoding="utf-8")
    assert "TOPSECRET_123" not in state_text
    assert "<redacted>" in state_text


def test_partial_run_rejects_stale_downstream_resume(
    tmp_path: Path, project: Path, sample_pdf: Path
):
    pdf = sample_pdf
    cfg = {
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
    assert PhaseOrchestrator(project, config=cfg).run().status == "complete"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Original value 43")
    pdf.write_bytes(doc.tobytes())
    doc.close()
    p1 = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
    assert p1.status == "partial_complete", p1.to_dict()
    resumed = PhaseOrchestrator(project, required_phases=["export"], config=cfg, resume=True).run()
    assert resumed.status == "validation_failed"
    assert resumed.failed_phase == "export"
    assert "stale_upstream_artifacts" in {i.get("code") for i in resumed.records[-1].issues}


def test_bidirectional_mock_pipeline_runs(tmp_path: Path, minimal_pdf: bytes):
    for key, source_lang, target_lang, text in (
        ("en_hu", "en", "hu", "Original value 42."),
        ("hu_en", "hu", "en", "Az érték 42."),
    ):
        tmp = tmp_path
        project = tmp / key
        project.mkdir()
        pdf = tmp / "golden.pdf"
        pdf.write_bytes(minimal_pdf)
        cfg = {
            "source_pdf": str(pdf),
            "mock_mode": True,
            "source_language": source_lang,
            "target_language": target_lang,
            "vision_caller": lambda page, t=text: {
                "regions": [
                    {"id": "p1_b1", "kind": "paragraph", "text": t, "bbox": [36, 36, 500, 100]}
                ]
            },
        }
        result = PhaseOrchestrator(project, config=cfg).run()
        assert result.status == "complete", (key, result.to_dict())
        assert (project / "results" / "target.md").is_file()


def test_full_pipeline_human_override_and_resume(tmp_path: Path, project: Path, sample_pdf: Path):
    pdf = sample_pdf
    (project / "decisions.json").write_text(
        json.dumps({"p1_b1": "Emberi felulbiralat 42"}), encoding="utf-8"
    )
    cfg = {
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
    res = PhaseOrchestrator(project, config=cfg).run()
    assert res.status == "complete", res.to_dict()
    assert "Emberi felulbiralat 42" in (project / "results/target.md").read_text(encoding="utf-8")
    again = PhaseOrchestrator(project, config=cfg, resume=True).run()
    assert again.status == "complete"
    assert all((r.skipped for r in again.records))


def test_budget_and_verification_config_keys_affect_fingerprints():
    assert phase_config_fingerprint(
        "translate", {"register": "academic"}
    ) != phase_config_fingerprint("translate", {"register": "informal_singular"})
    assert phase_config_fingerprint("ingest", {"render_dpi": 150}) != phase_config_fingerprint(
        "ingest", {"render_dpi": 300}
    )
    assert phase_config_fingerprint("export", {"cpu_max_workers": 1}) != phase_config_fingerprint(
        "export", {"cpu_max_workers": 2}
    )
    assert phase_config_fingerprint(
        "export", {"target_language": "hu"}
    ) != phase_config_fingerprint("export", {"target_language": "en"})


def test_cpu_max_workers_parallelizes_page_extraction_and_vision_rendering(
    tmp_path: Path, project: Path
):
    tmp = tmp_path
    pdf = tmp / "two_pages.pdf"
    doc = pymupdf.open()
    for idx in (1, 2):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 72), f"Page {idx} value {idx * 10}.")
    pdf.write_bytes(doc.tobytes())
    doc.close()
    cfg = {
        "source_pdf": str(pdf),
        "mock_mode": True,
        "cpu_max_workers": 2,
        "vision_caller": lambda page: {
            "regions": [
                {
                    "id": f"p{page['page']}_b1",
                    "kind": "paragraph",
                    "text": f"Page {page['page']} value {int(page['page']) * 10}.",
                    "bbox": [36, 36, 500, 100],
                }
            ]
        },
    }
    res = PhaseOrchestrator(project, required_phases=["ingest"], config=cfg).run()
    assert res.status == "partial_complete", res.to_dict()
    ext = read_json(project / "project/artifacts/ingest/extracted.json")
    assert [p["page"] for p in ext["pages"]] == [1, 2]
    vis = read_json(project / "project/artifacts/ingest/vision.json")
    assert [p["page"] for p in vis["pages"]] == [1, 2]


def test_born_digital_pages_skip_snapshot_rendering_unless_requested(tmp_path: Path):

    def snapshot_files(project: Path) -> list[Path]:
        return sorted((project / "project/artifacts/ingest/snapshots").glob("*.png"))

    tmp = tmp_path
    pdf = tmp / "text.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 72), "Born digital text page 42.")
    pdf.write_bytes(doc.tobytes())
    doc.close()

    def configure(project: Path, **extra: object) -> dict[str, object]:
        cfg: dict[str, object] = {
            "source_pdf": str(pdf),
            "mock_mode": True,
            "vision_caller": lambda page_payload: {"regions": []},
        }
        cfg.update(extra)
        return cfg

    fast_project = tmp / "fast"
    res = PhaseOrchestrator(
        fast_project, required_phases=["ingest"], config=configure(fast_project)
    ).run()
    assert res.status == "partial_complete", res.to_dict()
    vision = read_json(fast_project / "project/artifacts/ingest/vision.json")
    assert all((page.get("snapshot") is None for page in vision["pages"]))
    assert snapshot_files(fast_project) == []
    forced_project = tmp / "forced"
    res_forced = PhaseOrchestrator(
        forced_project,
        required_phases=["ingest"],
        config=configure(forced_project, always_render_snapshots=True),
    ).run()
    assert res_forced.status == "partial_complete", res_forced.to_dict()
    vision_forced = read_json(forced_project / "project/artifacts/ingest/vision.json")
    assert all((page.get("snapshot") for page in vision_forced["pages"]))
    assert snapshot_files(forced_project)


def test_rotated_and_cropped_pdf_coordinates_consistent_across_p1_p2_p3(tmp_path: Path):
    from core.page_strategy import analyze_page
    from ingest.extract_native import extract_native, ingest_pdf
    from ingest.implementation import _build_pdf_document_model
    from ingest.vision_implementation import run_vision

    root = tmp_path
    pdf = root / "rot_crop.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.set_cropbox(pymupdf.Rect(50, 80, 550, 720))
    page.set_rotation(90)
    page.insert_text((100, 150), "Rotated cropped text 42.")
    doc.save(str(pdf))
    doc.close()
    with pymupdf.open(str(pdf)) as opened:
        p = opened[0]
        strategy = analyze_page(p)
        assert strategy["has_text_layer"]
        expected_w = round(float(p.rect.width), 3)
        expected_h = round(float(p.rect.height), 3)
    project = root / "proj"
    p1_out = project / "project/artifacts/ingest"
    p2_out = p1_out
    p3_out = p1_out
    p1_out.mkdir(parents=True)
    ingest_res = ingest_pdf(project, p1_out, pdf, {})
    extract_res = extract_native(project, p1_out, {}, p1_dir=p1_out)
    r1 = {
        "passed": bool(ingest_res.get("passed") and extract_res.get("passed")),
        "ingest": ingest_res,
        "extract": extract_res,
        "doc": extract_res.get("doc", {}),
    }
    assert r1["passed"], r1
    assert r1["doc"]["pages"][0]["width"] == expected_w
    assert r1["doc"]["pages"][0]["height"] == expected_h
    r2 = run_vision(project, p2_out, {"mock_mode": True})
    assert r2["passed"], r2
    regions = r2["doc"]["pages"][0]["regions"]
    assert len(regions) == 1
    bx0, by0, bx1, by1 = regions[0]["bbox"]
    assert bx0 >= 0.0
    assert by0 >= 0.0
    assert bx1 <= expected_w
    assert by1 <= expected_h
    model, model_path, roundtrip_ok = _build_pdf_document_model(p3_out, r1["doc"], r2["doc"])
    assert roundtrip_ok
    assert model_path.is_file()
    assert model["page_count"] == 1
    assert len(model["pages"][0]["objects"]) == 1
    assert model["pages"][0]["objects"][0]["bbox"][2] <= expected_w


def test_scanned_pdf_extracts_text_only_without_source_lock(tmp_path: Path):
    root = tmp_path
    pdf = root / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(36, 36, 500, 100), color=(0, 0, 0), fill=(0.7, 0.7, 0.7))
    pdf.write_bytes(doc.tobytes())
    doc.close()

    def scanned_vision(_page):
        return {
            "regions": [
                {
                    "id": "p1_b1",
                    "kind": "paragraph",
                    "text": "Scanned text 1.",
                    "bbox": [36, 36, 500, 100],
                }
            ]
        }

    project = root / "proj"
    cfg = {
        "source_document": str(pdf),
        "source_format": "pdf",
        "mock_mode": True,
        "provider_max_workers": 2,
        "vision_caller": scanned_vision,
    }
    progress_events: list[str] = []
    res = PhaseOrchestrator(
        project, required_phases=("ingest",), config=cfg, progress_callback=progress_events.append
    ).run()
    assert res.passed, res.to_dict()
    assert res.failed_phase is None
    progress_text = "\n".join(progress_events)
    assert "ingest: Inspecting source PDF" in progress_text
    assert "ingest: Scanned PDF detected" in progress_text
    assert "ingest: vision: page 1/1 processed" in progress_text
    assert "ingest: passed" in progress_text
    p1_dir = project / "project/artifacts/ingest"
    assert not (p1_dir / "source_lock.json").exists()
    assert not (p1_dir / "locked/document_model.json").exists()
    detail = read_json(project / "project/state.json")["ingest"]["detail"]
    assert not detail["strict"]
    assert detail["scanned_pdf"]
    assert not (p1_dir / "document.tex").exists()
    assert not (p1_dir / "document.pdf").exists()
    model = read_json(p1_dir / "document_model.json")
    assert model["pages"][0]["objects"][0]["text"] == "Scanned text 1."


def test_math_fragment_classification_keeps_author_and_prose_paragraphs():
    from ingest.extract_native import _is_math_fragment_block

    assert _is_math_fragment_block(
        {
            "kind": "paragraph",
            "text": "ezi/T\nP",
            "math_candidate": True,
            "math_span_ratio": 1.0,
            "primary_font_name": "CMMI7",
            "math_fonts": ["CMEX10", "CMMI7", "CMSY10"],
        }
    )
    assert not _is_math_fragment_block(
        {
            "kind": "paragraph",
            "text": "Geoffrey Hinton∗†",
            "math_candidate": True,
            "math_span_ratio": 0.5,
            "primary_font_name": "Times-Bold",
            "math_fonts": ["CMSY7"],
        }
    )
    assert not _is_math_fragment_block(
        {
            "kind": "paragraph",
            "text": "Neural networks typically produce class probabilities.",
            "math_candidate": True,
            "math_span_ratio": 0.55,
            "primary_font_name": "Times-Roman",
            "math_fonts": ["CMMI10", "CMSY10"],
        }
    )


def test_ingest_markdown_txt_and_docx(tmp_path: Path, docx_bytes):
    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# Deep Learning\n\nGradient descent updates $\\theta_t$.\n\n| Metric | Value |\n| --- | --- |\n| Loss | 0.12 |\n",  # noqa: E501
        encoding="utf-8",
    )
    md_model = ingest_to_document_model(md_path)
    md_objs = md_model["pages"][0]["objects"]
    assert [o["kind"] for o in md_objs] == ["title", "paragraph", "table"]
    assert md_objs[2]["table"]["rows"] == [["Metric", "Value"], ["Loss", "0.12"]]
    txt_path = tmp_path / "plain.txt"
    txt_path.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    txt_model = ingest_to_document_model(txt_path)
    assert len(txt_model["pages"][0]["objects"]) == 2
    docx_path = tmp_path / "paper.docx"
    docx_path.write_bytes(docx_bytes)
    docx_model = ingest_to_document_model(docx_path)
    docx_objs = docx_model["pages"][0]["objects"]
    assert [o["kind"] for o in docx_objs] == ["heading", "paragraph", "table"]
    assert docx_objs[1]["section"] == "Introduction"


def test_http_upload_docx_drafts_and_switches_into_reviewer(
    tmp_path: Path, ui_client_factory, docx_bytes
):
    project = tmp_path / "initial_proj"
    kb_dir = tmp_path / "central_kb"
    ws_dir = tmp_path / "workspaces"

    def fake_translator(seg: dict[str, object], glossary=None) -> str:
        src = str(seg.get("source_text") or "")
        if "Regularization" in src:
            return "A regularizáció növeli a varianciát."
        return f"HU: {src}"

    def fake_judge(seg: dict[str, object]) -> dict[str, object]:
        if "növeli" in str(seg.get("target_text") or ""):
            return {
                "passed": False,
                "score": 0.2,
                "issues": [
                    {"category": "polarity", "severity": "major", "message": "reduces -> növeli"}
                ],
            }
        return {"passed": True, "score": 0.96, "issues": []}

    client, server = ui_client_factory(
        project,
        kb_dir=kb_dir,
        workspaces_dir=ws_dir,
        translator_fn=fake_translator,
        pipeline_config={
            "mock_mode": True,
            "translator": fake_translator,
            "semantic_evaluator": fake_judge,
            "semantic_evaluate_all": True,
            "max_repair_attempts": 0,
        },
    )
    docx_b64 = base64.b64encode(docx_bytes).decode("ascii")
    resp = client.post("/api/upload", json={"filename": "paper.docx", "content_base64": docx_b64})
    assert resp.status_code == 202
    job = resp.json()
    deadline = time.monotonic() + 10.0
    final_job = job
    while time.monotonic() < deadline:
        final_job = client.get(f"/api/job/{job['job_id']}").json()
        if final_job["status"] in {"ready_for_review", "failed"}:
            break
        time.sleep(0.05)
    assert final_job["status"] == "ready_for_review", final_job
    upload_logs = "\n".join(final_job.get("logs") or [])
    assert "Reading digital DOCX document" in upload_logs
    assert "translate: Prepared" in upload_logs
    assert "Prose translation:" in upload_logs
    queue = client.get("/api/queue").json()
    assert queue["total"] >= 1
    assert any(("Regularization" in i["source_preview"] for i in queue["items"]))


def test_http_new_empty_project_then_upload_into_it(tmp_path: Path, ui_client_factory):
    ws_dir = tmp_path / "workspaces"
    client, server = ui_client_factory(
        None, kb_dir=tmp_path / "kb", workspaces_dir=ws_dir, pipeline_config={"mock_mode": True}
    )

    def post(path: str, payload: dict[str, object]) -> dict[str, object]:
        return client.post(path, json=payload).json()

    created = post("/api/new-project", {"name": "My New Project"})
    assert created["created"]
    project = Path(created["project"])
    assert project == (ws_dir / "My_New_Project").resolve()
    assert (project / "project").is_dir()
    assert (project / "uploads").is_dir()
    assert server.store.project == project
    queue = client.get("/api/queue").json()
    assert queue["workspace_loaded"]
    assert queue["total"] == 0
    duplicate = client.post("/api/new-project", json={"name": "My New Project"})
    assert duplicate.status_code == 409
    content = base64.b64encode(b"# Hello\n\nRegularization works.\n").decode("ascii")
    job = client.post(
        "/api/upload", json={"filename": "chapter.md", "content_base64": content}
    ).json()
    deadline = time.monotonic() + 10.0
    final = job
    while time.monotonic() < deadline:
        final = client.get(f"/api/job/{job['job_id']}").json()
        if final["status"] in {"ready_for_review", "failed"}:
            break
        time.sleep(0.05)
    assert final["status"] == "ready_for_review", final
    assert final["mode"] == "add"
    assert Path(final["workspace"]) == project
    assert (project / "uploads" / "chapter.md").is_file()
    duplicate_upload = client.post(
        "/api/upload", json={"filename": "chapter_copy.md", "content_base64": content}
    )
    assert duplicate_upload.status_code == 400
    assert sorted((p.name for p in (project / "uploads").iterdir())) == ["chapter.md"]


def test_http_multi_file_upload_and_add_files_to_open_project(
    tmp_path: Path, ui_client_factory, kb_env
):
    kb_dir = kb_env.kb_dir
    ws_dir = tmp_path / "workspaces"
    client, server = ui_client_factory(
        None, kb_dir=kb_dir, workspaces_dir=ws_dir, pipeline_config={"mock_mode": True}
    )

    def upload_and_wait(payload: dict[str, object]) -> dict[str, object]:
        resp = client.post("/api/upload", json=payload)
        assert resp.status_code == 202
        job = resp.json()
        deadline = time.monotonic() + 10.0
        final = job
        while time.monotonic() < deadline:
            final = client.get(f"/api/job/{job['job_id']}").json()
            if final["status"] in {"ready_for_review", "failed"}:
                break
            time.sleep(0.05)
        return final

    first = base64.b64encode(b"# First\n\nRegularization reduces variance.\n").decode("ascii")
    second = base64.b64encode(b"# Second\n\nThe model uses 16 GB of memory.\n").decode("ascii")
    final = upload_and_wait(
        {
            "files": [
                {"filename": "a.md", "content_base64": first},
                {"filename": "b.md", "content_base64": second},
            ]
        }
    )
    assert final["status"] == "ready_for_review", final
    assert final["mode"] == "new"
    workspace = Path(final["workspace"])
    assert workspace.parent == ws_dir.resolve()
    assert sorted((p.name for p in (workspace / "uploads").iterdir())) == ["a.md", "b.md"]
    model = json.loads(
        (workspace / "project/artifacts/ingest/document_model.json").read_text(encoding="utf-8")
    )
    assert model["page_count"] == 2
    assert [item["filename"] for item in model["source_files"]] == ["a.md", "b.md"]
    assert server.store.project == workspace
    third = base64.b64encode(b"# Third\n\nDropout reduces overfitting.\n").decode("ascii")
    added = upload_and_wait({"filename": "c.md", "content_base64": third})
    assert added["status"] == "ready_for_review", added
    assert added["mode"] == "add"
    assert Path(added["workspace"]) == workspace
    assert server.store.project == workspace
    assert sorted((p.name for p in (workspace / "uploads").iterdir())) == ["a.md", "b.md", "c.md"]
    model2 = json.loads(
        (workspace / "project/artifacts/ingest/document_model.json").read_text(encoding="utf-8")
    )
    assert model2["page_count"] == 3
    assert [item["filename"] for item in model2["source_files"]] == ["a.md", "b.md", "c.md"]


def test_protected_code_and_equation_segments_are_not_sent_to_translator():
    from translate.translation_implementation import _build_segments

    rich = {
        "segments": [
            {
                "segment_id": "s_code",
                "source_text": "```python\nprint(1)\n```",
                "kind": "code",
                "page": 1,
            },
            {"segment_id": "s_eq", "source_text": "$$x = 1$$", "kind": "equation", "page": 1},
            {
                "segment_id": "s_prose",
                "source_text": "A normal sentence.",
                "kind": "paragraph",
                "page": 1,
            },
        ]
    }
    pre = {
        "segments": [
            {
                "segment_id": "s_code",
                "classification": "protected",
                "protected_tokens": [],
                "named_entities": [],
                "glossary_hits": {},
            },
            {
                "segment_id": "s_eq",
                "classification": "protected",
                "protected_tokens": [],
                "named_entities": [],
                "glossary_hits": {},
            },
            {
                "segment_id": "s_prose",
                "classification": "translatable",
                "protected_tokens": [],
                "named_entities": [],
                "glossary_hits": {},
            },
        ]
    }
    _items, targets, pending, _table_pending, missing = _build_segments(
        rich, pre, {}, lambda seg, glossary=None: "HU", {"mock_mode": False}, "hu"
    )
    assert not missing
    assert [enriched["segment_id"] for _index, enriched in pending] == ["s_prose"]
    assert targets[0] == "```python\nprint(1)\n```"
    assert targets[1] == "$$x = 1$$"


def test_ingest_handles_nonzero_page_origin(tmp_path: Path):
    from ingest.extract_native import ingest_pdf
    from ingest.extract_native import extract_native

    root = tmp_path
    pdf = root / "cropped.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.set_cropbox(pymupdf.Rect(100, 150, 500, 700))
    page.insert_text((140, 210), "Fraction x + y = 1")
    page.draw_line(pymupdf.Point(140, 215), pymupdf.Point(210, 215))
    doc.save(str(pdf))
    doc.close()
    project = root / "proj"
    out_dir = root / "p1_out"
    out_dir.mkdir(parents=True)
    ingest_res = ingest_pdf(project, out_dir, pdf, {})
    extract_res = extract_native(project, out_dir, {}, p1_dir=out_dir)
    res = {
        "passed": bool(ingest_res.get("passed") and extract_res.get("passed")),
        "ingest": ingest_res,
        "extract": extract_res,
        "doc": extract_res.get("doc", {}),
    }
    assert res["passed"], res
    page_doc = res["doc"]["pages"][0]
    assert page_doc["width"] == 400.0
    assert page_doc["height"] == 550.0
    block = page_doc["blocks"][0]
    assert block["bbox"][0] >= 0.0
    assert block["bbox"][2] <= 400.0
    assert block["has_math"]
    assert block["horizontal_rule_count"] == 1
