"""Unit and HTTP integration tests for multi-format ingest (.md/.docx/.txt) + drag-and-drop upload."""
from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from urllib import request as urlrequest

from core.multiformat_ingest import ingest_to_document_model
from ui.server import create_server


def _make_sample_docx_bytes() -> bytes:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>'
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Introduction</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Regularization reduces variance.</w:t></w:r></w:p>'
        '<w:tbl><w:tr>'
        '<w:tc><w:p><w:r><w:t>Model</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Accuracy</w:t></w:r></w:p></w:tc>'
        '</w:tr></w:tbl>'
        '</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


class TestMultiFormatIngestAndUpload(unittest.TestCase):
    def test_ingest_markdown_txt_and_docx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Markdown
            md_path = tmp_path / "notes.md"
            md_path.write_text(
                "# Deep Learning\n\n"
                "Gradient descent updates $\\theta_t$.\n\n"
                "| Metric | Value |\n| --- | --- |\n| Loss | 0.12 |\n",
                encoding="utf-8",
            )
            md_model = ingest_to_document_model(md_path)
            md_objs = md_model["pages"][0]["objects"]
            self.assertEqual([o["kind"] for o in md_objs], ["title", "paragraph", "table"])
            self.assertEqual(md_objs[2]["table"]["rows"], [["Metric", "Value"], ["Loss", "0.12"]])

            # 2. Plain text
            txt_path = tmp_path / "plain.txt"
            txt_path.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
            txt_model = ingest_to_document_model(txt_path)
            self.assertEqual(len(txt_model["pages"][0]["objects"]), 2)

            # 3. DOCX
            docx_path = tmp_path / "paper.docx"
            docx_path.write_bytes(_make_sample_docx_bytes())
            docx_model = ingest_to_document_model(docx_path)
            docx_objs = docx_model["pages"][0]["objects"]
            self.assertEqual([o["kind"] for o in docx_objs], ["heading", "paragraph", "table"])
            self.assertEqual(docx_objs[1]["section"], "Introduction")

    def test_http_upload_docx_drafts_and_switches_into_reviewer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            project = tmp_path / "initial_proj"
            project.mkdir()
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
                        "issues": [{"category": "polarity", "severity": "major", "message": "reduces -> növeli"}],
                    }
                return {"passed": True, "score": 0.96, "issues": []}

            server = create_server(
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
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                docx_b64 = base64.b64encode(_make_sample_docx_bytes()).decode("ascii")
                req = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps({"filename": "paper.docx", "content_base64": docx_b64}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    self.assertEqual(resp.status, 202)
                    job = json.loads(resp.read().decode("utf-8"))

                # Poll until ready_for_review
                deadline = time.monotonic() + 10.0
                final_job = job
                while time.monotonic() < deadline:
                    with urlrequest.urlopen(f"{base}/api/job/{job['job_id']}") as resp:
                        final_job = json.loads(resp.read().decode("utf-8"))
                    if final_job["status"] in {"ready_for_review", "failed"}:
                        break
                    time.sleep(0.05)

                self.assertEqual(final_job["status"], "ready_for_review", final_job)
                upload_logs = "\n".join(final_job.get("logs") or [])
                self.assertIn("Reading digital DOCX document", upload_logs)
                self.assertIn("translate: Prepared", upload_logs)
                self.assertIn("Prose translation:", upload_logs)

                # Server automatically switched to the newly drafted workspace queue!
                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    queue = json.loads(resp.read().decode("utf-8"))
                self.assertGreaterEqual(queue["total"], 1)
                self.assertTrue(any("Regularization" in i["source_preview"] for i in queue["items"]))
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


    def test_http_new_empty_project_then_upload_into_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ws_dir = tmp_path / "workspaces"
            server = create_server(
                None,
                kb_dir=tmp_path / "kb",
                workspaces_dir=ws_dir,
                pipeline_config={"mock_mode": True},
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                def post(path: str, payload: dict[str, object]) -> dict[str, object]:
                    req = urlrequest.Request(
                        f"{base}{path}",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlrequest.urlopen(req) as resp:
                        return json.loads(resp.read().decode("utf-8"))

                created = post("/api/new-project", {"name": "My New Project"})
                self.assertTrue(created["created"])
                project = Path(created["project"])
                self.assertEqual(project, (ws_dir / "My_New_Project").resolve())
                self.assertTrue((project / "project").is_dir())
                self.assertTrue((project / "uploads").is_dir())
                self.assertEqual(server.store.project, project)
                with urlrequest.urlopen(f"{base}/api/queue") as resp:
                    queue = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(queue["workspace_loaded"])
                self.assertEqual(queue["total"], 0)

                # Duplicate names fail closed.
                with self.assertRaises(urlrequest.HTTPError) as ctx:
                    post("/api/new-project", {"name": "My New Project"})
                self.assertEqual(ctx.exception.code, 409)

                # Uploading while the empty project is open adds a source to it.
                content = base64.b64encode(b"# Hello\n\nRegularization works.\n").decode("ascii")
                req = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps({"filename": "chapter.md", "content_base64": content}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    job = json.loads(resp.read().decode("utf-8"))
                deadline = time.monotonic() + 10.0
                final = job
                while time.monotonic() < deadline:
                    with urlrequest.urlopen(f"{base}/api/job/{job['job_id']}") as resp:
                        final = json.loads(resp.read().decode("utf-8"))
                    if final["status"] in {"ready_for_review", "failed"}:
                        break
                    time.sleep(0.05)
                self.assertEqual(final["status"], "ready_for_review", final)
                self.assertEqual(final["mode"], "add")
                self.assertEqual(Path(final["workspace"]), project)
                self.assertTrue((project / "uploads" / "chapter.md").is_file())

                # Re-uploading the exact same content to the project is rejected.
                req_dup = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps({"filename": "chapter_copy.md", "content_base64": content}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urlrequest.HTTPError) as dup_ctx:
                    urlrequest.urlopen(req_dup)
                self.assertEqual(dup_ctx.exception.code, 400)
                self.assertEqual(sorted(p.name for p in (project / "uploads").iterdir()), ["chapter.md"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_http_multi_file_upload_and_add_files_to_open_project(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            kb_dir = tmp_path / "kb"
            ws_dir = tmp_path / "workspaces"
            server = create_server(
                None,
                kb_dir=kb_dir,
                workspaces_dir=ws_dir,
                pipeline_config={"mock_mode": True},
                host="127.0.0.1",
                port=0,
            )
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01), daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def upload_and_wait(payload: dict[str, object]) -> dict[str, object]:
                req = urlrequest.Request(
                    f"{base}/api/upload",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlrequest.urlopen(req) as resp:
                    self.assertEqual(resp.status, 202)
                    job = json.loads(resp.read().decode("utf-8"))
                deadline = time.monotonic() + 10.0
                final = job
                while time.monotonic() < deadline:
                    with urlrequest.urlopen(f"{base}/api/job/{job['job_id']}") as resp:
                        final = json.loads(resp.read().decode("utf-8"))
                    if final["status"] in {"ready_for_review", "failed"}:
                        break
                    time.sleep(0.05)
                return final

            try:
                first = base64.b64encode(b"# First\n\nRegularization reduces variance.\n").decode("ascii")
                second = base64.b64encode(b"# Second\n\nThe model uses 16 GB of memory.\n").decode("ascii")
                final = upload_and_wait({"files": [
                    {"filename": "a.md", "content_base64": first},
                    {"filename": "b.md", "content_base64": second},
                ]})
                self.assertEqual(final["status"], "ready_for_review", final)
                self.assertEqual(final["mode"], "new")
                workspace = Path(final["workspace"])
                self.assertEqual(workspace.parent, ws_dir.resolve())
                self.assertEqual(sorted(p.name for p in (workspace / "uploads").iterdir()), ["a.md", "b.md"])
                model = json.loads((workspace / "project/artifacts/ingest/document_model.json").read_text(encoding="utf-8"))
                self.assertEqual(model["page_count"], 2)
                self.assertEqual([item["filename"] for item in model["source_files"]], ["a.md", "b.md"])
                self.assertEqual(server.store.project, workspace)

                third = base64.b64encode(b"# Third\n\nDropout reduces overfitting.\n").decode("ascii")
                added = upload_and_wait({"filename": "c.md", "content_base64": third})
                self.assertEqual(added["status"], "ready_for_review", added)
                self.assertEqual(added["mode"], "add")
                self.assertEqual(Path(added["workspace"]), workspace)
                self.assertEqual(server.store.project, workspace)
                self.assertEqual(sorted(p.name for p in (workspace / "uploads").iterdir()), ["a.md", "b.md", "c.md"])
                model2 = json.loads((workspace / "project/artifacts/ingest/document_model.json").read_text(encoding="utf-8"))
                self.assertEqual(model2["page_count"], 3)
                self.assertEqual([item["filename"] for item in model2["source_files"]], ["a.md", "b.md", "c.md"])
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_protected_code_and_equation_segments_are_not_sent_to_translator(self) -> None:
        from translate.translation_implementation import _build_segments

        rich = {
            "segments": [
                {"segment_id": "s_code", "source_text": "```python\nprint(1)\n```", "kind": "code", "page": 1},
                {"segment_id": "s_eq", "source_text": "$$x = 1$$", "kind": "equation", "page": 1},
                {"segment_id": "s_prose", "source_text": "A normal sentence.", "kind": "paragraph", "page": 1},
            ]
        }
        pre = {
            "segments": [
                {"segment_id": "s_code", "classification": "protected", "protected_tokens": [],
                 "named_entities": [], "glossary_hits": {}},
                {"segment_id": "s_eq", "classification": "protected", "protected_tokens": [],
                 "named_entities": [], "glossary_hits": {}},
                {"segment_id": "s_prose", "classification": "translatable", "protected_tokens": [],
                 "named_entities": [], "glossary_hits": {}},
            ]
        }
        _items, targets, pending, _table_pending, missing = _build_segments(
            rich,
            pre,
            {},
            lambda seg, glossary=None: "HU",
            {"mock_mode": False},
            "hu",
        )
        self.assertFalse(missing)
        self.assertEqual([enriched["segment_id"] for _index, enriched in pending], ["s_prose"])
        self.assertEqual(targets[0], "```python\nprint(1)\n```")
        self.assertEqual(targets[1], "$$x = 1$$")


if __name__ == "__main__":
    unittest.main()
