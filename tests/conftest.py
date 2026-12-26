"""Shared fixtures for the consolidated test suite."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from fastapi.testclient import TestClient

from core.io_utils import write_json
from pipeline.kb import KBPaths
from pipeline.review_tsv import write_review_tsv
from ui.server import create_app, create_server

MINIMAL_PDF = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Count 1/Kids[3 0 R]>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF\n"
)


@pytest.fixture
def minimal_pdf() -> bytes:
    return MINIMAL_PDF


@pytest.fixture
def project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    proj.mkdir()
    return proj


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(MINIMAL_PDF)
    return pdf


@pytest.fixture
def write_model():
    def _build(
        project: Path,
        objects: list[dict] | None = None,
        *,
        texts: list[str] | None = None,
        pages: list[dict] | None = None,
        sha: str = "abc123",
        **extra: object,
    ) -> Path:
        if pages is None:
            if texts is not None:
                objects = [
                    {
                        "id": f"p1_b{index}",
                        "kind": "paragraph",
                        "section": "Methods",
                        "text": text,
                        "reading_order": index,
                    }
                    for index, text in enumerate(texts, start=1)
                ]
            pages = [{"page": 1, "width": 595.0, "height": 842.0, "objects": objects or []}]
        path = project / "project/artifacts/ingest/document_model.json"
        write_json(
            path,
            {
                "schema_version": 1,
                "source_sha256": sha,
                "page_count": len(pages),
                "pages": pages,
                **extra,
            },
        )
        return path

    return _build


@pytest.fixture
def kb_env(tmp_path: Path) -> SimpleNamespace:
    kb_dir = tmp_path / "kb"
    paths = KBPaths.resolve(kb_dir=kb_dir)
    return SimpleNamespace(
        kb_dir=paths.kb_dir,
        terminology_dir=paths.terminology_dir,
        paths=paths,
    )


@pytest.fixture
def write_review():
    return write_review_tsv


@pytest.fixture
def ui_client_factory(tmp_path: Path):
    created: list[tuple[TestClient, object]] = []

    def _make(project: Path | None = None, **kwargs: object):
        kwargs.setdefault("kb_dir", tmp_path / "kb")
        kwargs.setdefault("workspaces_dir", tmp_path / "workspaces")
        srv = create_server(project, host="127.0.0.1", port=0, **kwargs)
        client = TestClient(create_app(srv))
        created.append((client, srv))
        return client, srv

    yield _make
    for client, srv in created:
        client.close()
        srv.server_close()


PNG_1X1 = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"  # noqa: E501


@pytest.fixture
def setup_project():
    def _setup(project: Path) -> Path:
        review_dir = project / "project" / "review"
        p6_dir = project / "project" / "artifacts" / "translate"
        snap_dir = project / "project" / "artifacts" / "ingest" / "snapshots"
        review_dir.mkdir(parents=True, exist_ok=True)
        p6_dir.mkdir(parents=True, exist_ok=True)
        snap_dir.mkdir(parents=True, exist_ok=True)
        segments = [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "Methods",
                "source_text": "Increasing the learning rate decreases variance for $x \\in \\mathbb{R}^d$.",  # noqa: E501
                "target_text": "A tanulási ráta növelése növeli a varianciát $x \\in \\mathbb{R}^d$ esetén.",  # noqa: E501
                "glossary_hits": {"learning rate": "tanulási ráta", "variance": "variancia"},
            },
            {
                "segment_id": "p1_b2",
                "page": 1,
                "section": "Methods",
                "source_text": "The model uses 16 GB of memory.",
                "target_text": "A modell 32 GB memóriát használ.",
                "glossary_hits": {},
            },
        ]
        tsv_path = review_dir / "translate_human_review.tsv"
        write_review_tsv(
            tsv_path,
            segments,
            "translate",
            {
                "p1_b1": ("needs_review", "semantic_evaluator_issue"),
                "p1_b2": ("needs_review", "numeric_mismatch"),
            },
        )
        (p6_dir / "translation.json").write_text(
            json.dumps(
                {
                    "source_language": "en",
                    "target_language": "hu",
                    "glossary": {"learning rate": "tanulási ráta", "variance": "variancia"},
                    "segments": segments,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (review_dir / "translate_candidates.json").write_text(
            json.dumps(
                {
                    "p1_b1:s1": [
                        {
                            "label": "Strong Model",
                            "text": "A tanulási ráta növelése csökkenti a varianciát $x \\in \\mathbb{R}^d$ esetén.",  # noqa: E501
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (snap_dir / "page_001.png").write_bytes(PNG_1X1)
        return tsv_path

    return _setup


@pytest.fixture
def seed_export_workspace():
    def _seed_export_workspace(root: Path, *, with_lock: bool = False) -> tuple[Path, Path, Path]:
        project = root / "proj"
        kb_dir = root / "central_kb"
        review_dir = project / "project" / "review"
        p3_dir = project / "project" / "artifacts" / "ingest"
        p6_dir = project / "project" / "artifacts" / "translate"
        for directory in (review_dir, p3_dir, p6_dir):
            directory.mkdir(parents=True, exist_ok=True)
        (p3_dir / "source.md").write_text("Alpha.\n\nBeta.\n", encoding="utf-8")
        segments = [
            {
                "segment_id": "p1_b1",
                "page": 1,
                "section": "S",
                "source_text": "Alpha.",
                "target_text": "Alfa.",
                "glossary_hits": {},
            },
            {
                "segment_id": "p1_b2",
                "page": 1,
                "section": "S",
                "source_text": "Beta.",
                "target_text": "Beta rossz.",
                "glossary_hits": {},
            },
            {
                "segment_id": "p1_b3",
                "page": 1,
                "section": "S",
                "source_text": "Gamma.",
                "target_text": "Gamma piszkozat.",
                "glossary_hits": {},
            },
        ]
        (p6_dir / "translation.json").write_text(
            json.dumps(
                {
                    "source_language": "en",
                    "target_language": "hu",
                    "glossary": {},
                    "segments": segments,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tsv_path = review_dir / "translate_human_review.tsv"
        review_segments = [{**segments[0], "proposed_target_text": "Alfa."}, dict(segments[1])]
        write_review_tsv(
            tsv_path,
            review_segments,
            "translate",
            {"p1_b1": ("passed", ""), "p1_b2": ("needs_review", "polarity")},
        )
        if with_lock:
            (p3_dir / "source_lock.json").write_text("{}", encoding="utf-8")
        return (project, tsv_path, kb_dir)

    return _seed_export_workspace


@pytest.fixture
def docx_bytes() -> bytes:
    def _docx_bytes() -> bytes:
        doc = Document()
        doc.add_heading("Introduction", level=1)
        doc.add_paragraph("Regularization reduces variance.")
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Model"
        table.cell(0, 1).text = "Accuracy"
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()

    return _docx_bytes()
