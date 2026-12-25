import ast
import inspect
import unittest
from pathlib import Path

from pipeline.llm import build_provider_callables
from pipeline.orchestrator import CONTRACT_PHASES
from pipeline.phase_contract import CONTRACT_PHASES as CONTRACT_PHASES_DIRECT
from pipeline.phase_contract import PHASE_CONFIG_KEYS, PHASE_SPECS, phase_ancestors

ROOT = Path(__file__).resolve().parents[2]


def _config_get_keys(package_dir: Path) -> set[str]:
    keys: set[str] = set()
    for py in package_dir.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in {"config", "cfg", "phase_cfg", "request_config"}
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
    return keys


class ArchitectureTests(unittest.TestCase):
    def test_only_three_stage_directories_exist(self) -> None:
        self.assertEqual(CONTRACT_PHASES, ("ingest", "translate", "export"))
        self.assertEqual(CONTRACT_PHASES_DIRECT, CONTRACT_PHASES)
        self.assertEqual(tuple(PHASE_SPECS.keys()), CONTRACT_PHASES)
        self.assertEqual(PHASE_SPECS["ingest"].dependencies, ())
        self.assertEqual(PHASE_SPECS["translate"].dependencies, ("ingest",))
        self.assertEqual(PHASE_SPECS["export"].dependencies, ("ingest", "translate"))
        self.assertEqual(phase_ancestors("ingest"), set())
        self.assertEqual(phase_ancestors("translate"), {"ingest"})
        self.assertEqual(phase_ancestors("export"), {"ingest", "translate"})
        # No legacy phase-numbered packages remain at repository root.
        numbered = sorted(
            p.name for p in ROOT.iterdir()
            if p.is_dir() and p.name[:1] == "p" and p.name[1:2].isdigit()
        )
        self.assertEqual(numbered, [])

    def test_phase_config_keys_cover_stage_code(self) -> None:
        allowed_extra = {"run_id"}
        for stage in CONTRACT_PHASES:
            contracts_mod = __import__(f"{stage}.contracts", fromlist=["CONFIG_KEYS"])
            self.assertIsInstance(getattr(contracts_mod, "CONFIG_KEYS", None), tuple)
            declared = set(PHASE_CONFIG_KEYS.get(stage, ()))
            for py in (ROOT / stage).glob("*.py"):
                tree = ast.parse(py.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id in {"config", "cfg", "phase_cfg", "request_config"}
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        key = node.args[0].value
                        self.assertIn(
                            key, declared | allowed_extra,
                            f"{py}: config key {key!r} missing from PHASE_CONFIG_KEYS[{stage!r}]",
                        )

    def test_llm_provider_signatures_match_protocols(self) -> None:
        from core.protocols import (
            ProofreadingProvider,
            ReverseTranslationProvider,
            TranslationProvider,
            VisionProvider,
        )

        providers = build_provider_callables(
            {"llm_model": "fake-model", "enable_reverse_translation": True}
        )
        mapping = {
            "translator": TranslationProvider,
            "proofreader": ProofreadingProvider,
            "vision_caller": VisionProvider,
            "reverse_translator": ReverseTranslationProvider,
        }
        for key, proto in mapping.items():
            impl_params = list(inspect.signature(providers[key]).parameters)
            proto_params = [
                name for name in inspect.signature(proto.__call__).parameters if name != "self"
            ]
            self.assertEqual(impl_params, proto_params, f"{key} signature drifted from {proto.__name__}")

    def test_stage_behavioral_interface_and_zero_cross_stage_imports(self) -> None:
        stage_set = set(CONTRACT_PHASES)
        for stage in CONTRACT_PHASES:
            sdir = ROOT / stage
            self.assertTrue((sdir / "phase.py").is_file(), f"Missing {stage}/phase.py")
            self.assertTrue((sdir / "__init__.py").is_file(), f"Missing {stage}/__init__.py")
            stage_module = __import__(f"{stage}.phase", fromlist=["phase"])
            self.assertTrue(hasattr(stage_module, "phase"))
            self.assertTrue(callable(getattr(stage_module.phase, "run", None)))
            for py in sdir.glob("*.py"):
                tree = ast.parse(py.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, stage_set - {stage}, f"{py} imports {top}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(top, stage_set - {stage}, f"{py} imports from {top}")

    def test_core_is_stateless_and_does_not_import_workflow_or_ui(self) -> None:
        forbidden = {"pipeline", "quality", "ingest", "translate", "export", "ui"}
        for py in (ROOT / "core").glob("*.py"):
            if py.name == "__main__.py":
                # Explicit entrypoint shim: `python -m core` delegates to pipeline.cli.
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"{py} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"{py} imports from {node.module}")


if __name__ == "__main__":
    unittest.main()
