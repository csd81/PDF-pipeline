from __future__ import annotations
from typing import Any

def evaluate(res: dict[str, Any]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    lock_id = res.get("lock", {}).get("lock_id")
    if not lock_id or res["doc"].get("lock_id") != lock_id:
        issues.append({"code": "lock_id_propagation_failed"})
    expected_text = [o["text"] for p in res["model"]["pages"] for o in p["objects"]]
    actual_text = [s["source_text"] for s in res["doc"]["segments"]]
    if expected_text != actual_text:
        issues.append({"code": "source_text_roundtrip_mismatch"})
    for seg in res["doc"]["segments"]:
        tokens = {str(t.get("token") or "") for t in seg.get("protected_tokens") or [] if isinstance(t, dict)}
        missing = sorted(tok for tok in tokens if tok not in seg.get("source_text", ""))
        if missing:
            issues.append({"code": "protected_content_roundtrip_mismatch", "id": seg.get("segment_id"), "tokens": missing})
    return {"status": "passed" if not issues else "failed", "passed": not issues, "issues": issues}
