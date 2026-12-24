"""Versioned artifact manifests exchanged between independent phases."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from p0_core.io_utils import canonical_json_hash, sha256_file, write_json

ARTIFACT_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Mandatory output descriptors for every phase. Validation derives the required
# set from the manifest phase by default, and callers that know the expected
# phase pass it explicitly so a tampered phase field cannot bypass the check.
REQUIRED_PHASE_OUTPUTS: dict[str, tuple[str, ...]] = {
    "p1_extract": ("source_pdf", "inventory", "extracted", "page_gate"),
    "p2_vision": ("vision", "page_gate"),
    "p3_document": ("document_model", "page_gate"),
    "p4_reconstruct": ("document_tex", "document_pdf", "page_gate"),
    "p5_verify": ("source_lock", "locked_model", "rich_text", "page_gate"),
    "p6_translate": ("translation", "context", "page_gate"),
    "p7_figures": ("figures", "page_gate"),
    "p8_proofread": ("proofread_final", "final_tsv", "page_gate"),
    "p9_export": ("target_document", "target_docx", "source_md", "target_md", "page_gate"),
}


def _atomic_write_json(path: Path, payload: Any) -> None:
    write_json(path, payload)


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def artifact_descriptor(
    path: Path | str,
    *,
    root: Path | str | None = None,
    kind: str = "",
    version: int = ARTIFACT_VERSION,
    optional: bool = False,
) -> dict[str, Any]:
    target = Path(path)
    entry: dict[str, Any] = {
        "kind": kind,
        "version": int(version),
        "exists": target.is_file(),
    }
    if optional:
        entry["optional"] = True
    if root is not None:
        try:
            entry["path"] = target.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            entry["path"] = str(target.resolve())
    else:
        entry["path"] = str(target.resolve())
    if target.is_file():
        entry["size"] = target.stat().st_size
        entry["sha256"] = sha256_file(target)
    return entry


def load_artifact_manifest(path: Path | str) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing artifact manifest: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid artifact manifest: {target}")
    return data


def _validate_entries(
    section: str,
    entries: Mapping[str, Any],
    *,
    base: Path,
    required: tuple[str, ...],
    manifest_path: Path | None,
) -> list[str]:
    errors: list[str] = []
    for name in required:
        if name not in entries:
            errors.append(f"missing required {section} {name!r}")
    for name, entry in entries.items():
        if not isinstance(entry, Mapping):
            errors.append(f"{section}.{name}: invalid descriptor")
            continue
        raw_path = entry.get("path")
        if not raw_path:
            errors.append(f"{section}.{name}: missing path")
            continue
        candidate = Path(str(raw_path))
        if not candidate.is_absolute():
            candidate = base / candidate
        if not candidate.is_file():
            if entry.get("optional") is True and entry.get("exists") is not True:
                continue
            errors.append(f"{section}.{name}: file missing ({candidate})")
            continue
        if manifest_path is not None:
            try:
                if candidate.resolve() == manifest_path.resolve():
                    continue
            except OSError:
                pass
        expected = entry.get("sha256")
        if not _is_valid_sha256(expected):
            errors.append(f"{section}.{name}: missing or invalid sha256")
            continue
        if sha256_file(candidate) != expected:
            errors.append(f"{section}.{name}: hash mismatch ({candidate})")
    return errors


def validate_artifact_manifest(
    path: Path | str,
    *,
    root: Path | str | None = None,
    required_inputs: tuple[str, ...] = (),
    required_outputs: tuple[str, ...] | None = None,
    require_passed: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(path)
    try:
        data = load_artifact_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        return {"passed": False, "errors": [str(exc)]}
    errors: list[str] = []
    manifest_phase = str(data.get("phase") or "")
    if required_outputs is None:
        required_outputs = REQUIRED_PHASE_OUTPUTS.get(manifest_phase, ())
    if data.get("contract_version") != ARTIFACT_VERSION:
        errors.append(f"unsupported contract_version={data.get('contract_version')!r}")
    if require_passed and data.get("status") != "passed":
        errors.append(f"manifest status is {data.get('status')!r}, expected 'passed'")
    if not isinstance(data.get("phase"), str) or not data["phase"].strip():
        errors.append("manifest phase is missing or invalid")
    if not isinstance(data.get("artifact_id"), str) or not data.get("artifact_id", "").strip():
        errors.append("manifest artifact_id is missing or invalid")
    schema_version = data.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 1:
        errors.append("manifest schema_version is missing or invalid")
    base = Path(root) if root is not None else manifest_path.parent
    for section, req in (("inputs", required_inputs), ("outputs", required_outputs)):
        entries = data.get(section)
        if not isinstance(entries, Mapping):
            errors.append(f"manifest section {section} is missing or invalid")
        else:
            errors.extend(_validate_entries(section, entries, base=base, required=req, manifest_path=manifest_path))
    return {"passed": not errors, "errors": errors, "manifest": data}


@dataclass
class ArtifactManifest:
    phase: str
    status: str = "passed"
    contract_version: int = ARTIFACT_VERSION
    artifact_id: str = ""
    schema_version: int = 1
    inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    provenance: dict[str, dict[str, Any]] | dict[str, Any] = field(default_factory=dict)
    detail: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        inputs = {str(k): dict(v) for k, v in self.inputs.items()}
        outputs = {str(k): dict(v) for k, v in self.outputs.items()}
        artifact_id = self.artifact_id or (
            f"{self.phase}-" + canonical_json_hash({
                "phase": self.phase, "contract_version": int(self.contract_version),
                "inputs": inputs, "outputs": outputs,
            })[:16]
        )
        payload: dict[str, Any] = {
            "contract_version": int(self.contract_version),
            "version": int(self.contract_version),
            "artifact_id": artifact_id,
            "schema_version": int(self.schema_version),
            "phase": self.phase,
            "status": self.status,
            "created_at": self.created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "inputs": inputs,
            "outputs": outputs,
            "provenance": dict(self.provenance) or {"phase": self.phase},
        }
        if self.detail:
            payload["detail"] = dict(self.detail)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactManifest:
        return cls(
            phase=str(data.get("phase") or ""),
            status=str(data.get("status") or "failed"),
            contract_version=int(data.get("contract_version") or 0),
            artifact_id=str(data.get("artifact_id") or ""),
            schema_version=int(data.get("schema_version") or 0),
            inputs={str(k): dict(v) for k, v in dict(data.get("inputs") or {}).items() if isinstance(v, Mapping)},
            outputs={str(k): dict(v) for k, v in dict(data.get("outputs") or {}).items() if isinstance(v, Mapping)},
            provenance=dict(data.get("provenance") or {}),
            detail=dict(data.get("detail") or {}),
            created_at=str(data.get("created_at") or ""),
        )

    @classmethod
    def load(cls, path: Path | str) -> ArtifactManifest:
        return cls.from_dict(load_artifact_manifest(path))

    def write(self, path: Path | str) -> dict[str, Any]:
        payload = self.to_dict()
        write_json(Path(path), payload)
        return payload
