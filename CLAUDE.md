# CLAUDE.md — Anti-Bloat & Lean Architecture Rules

## Hard Constraints (Non-Negotiable)
1. **Minimize Net LOC:** Search for and reuse existing functions before writing new code. Delete obsolete code immediately instead of leaving it unused.
2. **Edit in Place:** Do NOT create new files, `Protocol`s, or ABCs unless explicitly requested. Modify existing modules directly (small `@dataclass` or Pydantic models for structured data are allowed).
3. **No Wrappers or Re-Exports:** Never add pass-through functions, compatibility shims, or barrel `__init__.py` re-exports. Update call sites directly.
4. **Strict Size Limits:**
   - Functions/methods: **≤ 60 lines**, cyclomatic complexity **≤ 10** (Radon grade A or B)
   - Python modules: **≤ 500 lines**
5. **Prefer Libraries Over Custom Scaffolding:** Use `pydantic`, `fastapi`, `tenacity`, `filelock`, `rapidfuzz`, and the Python stdlib instead of custom retry loops, parsers, or validators.

## Mandatory Pre-Finish Check
Before concluding any task, verify zero linter, complexity, or dead-code errors:
```bash
ruff check . && vulture . --exclude "tests,benchmarks" --min-confidence 90 && radon cc . -e "tests/*,benchmarks/*" -n C -s
```

## Tool Use Discipline
- Never run `cat` on source files; use `Read` with offset/limit.
- Do not re-read files already read in this session unless they were modified.
