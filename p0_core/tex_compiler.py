"""TeX engine executable discovery and untrusted PDF compilation."""
from __future__ import annotations

import glob as globmod
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from p0_core.errors import ConfigurationError
from p0_core.io_utils import write_bytes_atomic


def find_executable(name: str, kind: str) -> str:
    if os.sep in name or (os.altsep and os.altsep in name):
        path = Path(name).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
        raise ConfigurationError(f"{kind} not found or not executable: {name}")

    found = shutil.which(name)
    if found:
        return found

    home = Path.home()
    if kind == "TeX engine":
        patterns = [
            home / ".TinyTeX" / "bin" / "*" / name,
            home / ".local" / "bin" / name,
            home / "miniconda3" / "bin" / name,
            home / "miniforge3" / "bin" / name,
            home / "anaconda3" / "bin" / name,
            home / "mambaforge" / "bin" / name,
            Path("/opt/conda/bin") / name,
            Path("/usr/local/texlive") / "*" / "bin" / "*" / name,
            Path("/opt/homebrew/bin") / name,
            Path("/Library/TeX/texbin") / name,
        ]
    else:
        patterns = [
            home / ".local" / "bin" / name,
            home / "bin" / name,
            Path("/usr/local/bin") / name,
            Path("/opt/homebrew/bin") / name,
        ]

    for pat in patterns:
        pat_str = str(pat)
        matches = sorted(globmod.glob(pat_str)) if any(ch in pat_str for ch in "*?[") else [pat_str]
        for candidate_str in matches:
            cand = Path(candidate_str)
            try:
                if cand.is_file() and os.access(cand, os.X_OK):
                    return str(cand)
            except OSError:
                continue

    raise ConfigurationError(
        f'{kind} "{name}" not found on PATH or standard locations. '
        "Install it or pass a full path."
    )


def compile_tex_to_pdf(
    tex_path: Path | str,
    pdf_path: Path | str,
    out_dir: Path | str,
    *,
    compiler: Callable[[Path], bytes] | None = None,
    engine: str = "tectonic",
    timeout_s: float = 120.0,
) -> tuple[bool, str]:
    """Compile a LaTeX source to PDF via a configured callable or Tectonic.

    Returns ``(ok, safe_error_message)``. Output is written atomically.
    """
    tex = Path(tex_path)
    pdf = Path(pdf_path)
    if callable(compiler):
        try:
            data = compiler(tex)
        except Exception as exc:  # noqa: BLE001 - compiler boundary
            return False, f"tex_compiler_error: {type(exc).__name__}: {str(exc)[:200]}"
        if not isinstance(data, (bytes, bytearray)) or not bytes(data).startswith(b"%PDF"):
            return False, "tex_compiler_invalid_pdf"
        write_bytes_atomic(pdf, bytes(data))
        return True, ""
    try:
        exe = find_executable(engine, "TeX engine")
    except ConfigurationError as exc:
        return False, f"tex_engine_missing: {exc}"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [exe, "--untrusted", "--outdir", str(out), str(tex)],
            cwd=str(out),
            capture_output=True,
            timeout=float(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "tex_compile_timeout"
    except OSError as exc:
        return False, f"tex_compile_exec_error: {type(exc).__name__}"
    produced = out / f"{tex.stem}.pdf"
    if proc.returncode != 0 or not produced.is_file():
        tail = (proc.stderr or b"").decode("utf-8", "replace")[-300:]
        return False, f"tex_compile_failed: {tail.strip()}"
    if produced.resolve() != pdf.resolve():
        write_bytes_atomic(pdf, produced.read_bytes())
    if not pdf.is_file() or not pdf.read_bytes().startswith(b"%PDF"):
        return False, "tex_compile_no_pdf"
    return True, ""


__all__ = ["compile_tex_to_pdf", "find_executable"]
