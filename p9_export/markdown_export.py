from __future__ import annotations
from pathlib import Path
from typing import Any
from p0_core.furniture import is_page_furniture
from p0_core.io_utils import read_json, write_bytes_atomic, write_text_atomic
from p0_core.phase_contract import resolve_resource_limits
from p0_core.schema import kind_group, ordered_page_objects, table_rows
from p0_core.tex_utils import render_markdown_with_math, unicode_math_to_latex
from p0_core.text_utils import safe_filename_stem, slugify
from p0_core.usage_tracker import run_bounded

_HEADING_PREFIX = {"title": "##", "heading": "##", "section": "###"}


def _md_cell(cell: str) -> str:
    cleaned = str(cell).replace("\r\n", "\n").replace("\r", "\n")
    return cleaned.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")


def _render_markdown_equation(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    if (
        (stripped.startswith("$$") and stripped.endswith("$$"))
        or (stripped.startswith(r"\[") and stripped.endswith(r"\]"))
        or (stripped.startswith("$") and stripped.endswith("$") and len(stripped) > 2)
    ):
        return stripped
    converted = render_markdown_with_math(stripped)
    if "$$" in converted or "$" in converted:
        return converted
    latex = unicode_math_to_latex(stripped).strip()
    return f"$$\n{latex or stripped}\n$$"


def _render_table(rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(_md_cell(c) for c in norm[0]) + " |",
             "| " + " | ".join("---" for _ in range(width)) + " |"]
    for row in norm[1:]:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    return lines


def render_markdown(pages: list[dict[str, Any]], text_key: str, title: str,
                    assets: dict[str, str] | None = None) -> str:
    assets = assets or {}
    used: dict[str, int] = {}
    toc: list[tuple[int, str, str]] = []
    lines: list[str] = [f"# {title}", ""]
    body: list[str] = []
    footnotes: list[tuple[int, str]] = []
    fn_index = 0
    for page in pages:
        for obj in ordered_page_objects(page):
            if is_page_furniture(obj, page):
                continue
            kind = str(obj.get("kind") or "paragraph").strip().casefold()
            group = kind_group(kind)
            text = str(obj.get(text_key) or "").strip()
            rows = table_rows(obj, "target_table") if text_key == "target_text" else table_rows(obj)
            has_table_cells = any(str(cell).strip() for row in rows for cell in row)
            if group == "table" and has_table_cells:
                body.extend(_render_table(rows))
                body.append("")
                continue
            asset = assets.get(str(obj.get("id")))
            if group == "figure" or (asset and isinstance(obj.get("figure"), dict)):
                alt = " ".join(text.split()).replace("]", ")").replace("[", "(") or "Figure"
                if asset:
                    body.extend([f"![{alt}]({asset})", ""])
                elif text:
                    body.extend([f"*{text}*", ""])
                if group != "figure" and text:
                    body.extend([text, ""])
                continue
            if not text:
                continue
            if group == "heading":
                prefix = _HEADING_PREFIX.get(kind, "##")
                heading_text = " ".join(text.split())
                anchor = slugify(heading_text, used)
                toc.append((len(prefix), heading_text, anchor))
                body.extend([f"{prefix} {heading_text}", ""])
            elif group == "equation":
                body.extend([_render_markdown_equation(text), ""])
            elif group == "note":
                fn_index += 1
                footnotes.append((fn_index, render_markdown_with_math(text)))
            else:
                body.extend([render_markdown_with_math(text), ""])
    if toc:
        lines.extend(["## Contents", ""])
        for level, text, anchor in toc:
            indent = "  " * max(0, level - 2)
            lines.append(f"{indent}- [{text}](#{anchor})")
        lines.append("")
    lines.extend(body)
    if footnotes:
        lines.extend(["## Notes", ""])
        for index, text in footnotes:
            lines.extend([f"[^fn{index}]: {text}", ""])
    return "\n".join(lines).strip() + "\n"


def _copy_figure_asset(job: tuple[Path, Path]) -> None:
    source, dest = job
    write_bytes_atomic(dest, source.read_bytes())


def _render_and_write_md(
    job: tuple[Path, list[dict[str, Any]], str, str, dict[str, str]],
) -> None:
    out_path, pages, text_key, title, assets = job
    write_text_atomic(out_path, render_markdown(pages, text_key, title, assets))


def export_markdown(project: Path, out_dir: Path, config: dict[str, Any],
                    target_dir: Path | None = None) -> dict[str, Any]:
    p12_dir = Path(target_dir) if target_dir is not None else Path(out_dir)
    target = read_json(p12_dir / "target_document.json")
    cpu_workers = resolve_resource_limits(config)["cpu"]
    images_dir = out_dir / "images"
    assets: dict[str, str] = {}
    asset_paths: list[tuple[str, Path]] = []
    copy_jobs: list[tuple[Path, Path]] = []
    seen_dests: set[Path] = set()

    for page in target.get("pages", []):
        for obj in page.get("objects", []):
            figure = obj.get("figure") if isinstance(obj.get("figure"), dict) else {}
            asset_path = figure.get("asset_path")
            if not isinstance(asset_path, str) or not asset_path:
                continue
            source = p12_dir / asset_path
            if not source.is_file():
                continue
            name = safe_filename_stem(Path(asset_path).name)
            dest = images_dir / name
            rel = f"images/{name}"
            assets[str(obj.get("id"))] = rel
            if dest not in seen_dests:
                seen_dests.add(dest)
                asset_paths.append((f"image_{Path(name).stem}", dest))
                copy_jobs.append((source, dest))

    if copy_jobs:
        images_dir.mkdir(parents=True, exist_ok=True)
        run_bounded(_copy_figure_asset, copy_jobs, cpu_workers)

    source_md = out_dir / "source.md"
    target_md = out_dir / "target.md"
    pages = target["pages"]
    run_bounded(
        _render_and_write_md,
        [
            (source_md, pages, "text", "Document (Source)", assets),
            (target_md, pages, "target_text", "Document (Target)", assets),
        ],
        min(2, cpu_workers),
    )
    return {
        "source_md": source_md, "target_md": target_md, "doc": target,
        "out_dir": out_dir, "asset_paths": asset_paths,
        "figure_refs": list(assets.values()),
    }
