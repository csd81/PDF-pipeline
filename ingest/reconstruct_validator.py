from __future__ import annotations
from pathlib import Path
from typing import Any

def validate_page(res: dict[str, Any], page: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    pno = page.get("page")
    try:
        tex = Path(res["tex_path"]).read_text(encoding="utf-8")
    except OSError:
        return {"status": "failed", "passed": False, "issues": [{"code": "missing_tex"}]}
    if f"% PAGE {pno}" not in tex:
        issues.append({"code": "missing_page_marker", "page": pno})
    for obj in page.get("objects", []) or []:
        oid = obj.get("id") if isinstance(obj, dict) else None
        if not isinstance(oid, str) or not oid:
            issues.append({"code": "invalid_object_id", "page": pno})
        elif f"% OBJ {oid}" not in tex:
            issues.append({"code": "missing_object_marker", "page": pno, "id": oid})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}


def validate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    if res.get("source_sha256_matches") is False:
        issues.append({"code": "source_hash_mismatch"})
    if not res.get("passed"):
        issue: dict[str, Any] = {"code": res.get("error") or "reconstruction_failed"}
        if res.get("compile_error"):
            issue["message"] = str(res["compile_error"])[:300]
        issues.append(issue)
        return {"status": "failed", "passed": False, "issues": issues}
    if not Path(res["tex_path"]).is_file() or not Path(res["tex_path"]).read_text(encoding="utf-8").strip():
        issues.append({"code": "missing_tex"})
    if not Path(res["pdf_path"]).is_file() or not Path(res["pdf_path"]).read_bytes().startswith(b"%PDF"):
        issues.append({"code": "invalid_pdf"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
