from __future__ import annotations
from typing import Any

def validate(res: dict[str, Any]) -> dict[str, Any]:
    expected = [o["id"] for p in res["model"]["pages"] for o in p["objects"]]
    actual = [s["segment_id"] for s in res["doc"]["segments"]]
    issues = []
    if expected != actual:
        issues.append({"code": "id_roundtrip_mismatch"})
    if res["doc"].get("page_count") != res["model"].get("page_count"):
        issues.append({"code": "page_count_mismatch"})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
