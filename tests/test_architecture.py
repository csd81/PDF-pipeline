import ast
import unittest
from pathlib import Path
from p0_core.orchestrator import CONTRACT_PHASES, _PARALLEL_WAVES
from p0_core.phase_contract import PHASE_CONFIG_KEYS, phase_ancestors

ROOT = Path(__file__).resolve().parents[1]

class ArchitectureTests(unittest.TestCase):
    def test_phase_config_keys_cover_code_and_dependencies_are_transitive(self):
        allowed_extra = {"run_id"}
        for phase in CONTRACT_PHASES:
            contracts_mod = __import__(f"{phase}.contracts", fromlist=["CONFIG_KEYS"])
            self.assertTrue(
                isinstance(getattr(contracts_mod, "CONFIG_KEYS", None), tuple),
                f"{phase}.contracts must export CONFIG_KEYS tuple",
            )
            declared = set(PHASE_CONFIG_KEYS.get(phase, ()))
            for py in (ROOT / phase).glob("*.py"):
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
                        self.assertIn(key, declared | allowed_extra,
                                      f"{py}: config key {key!r} missing from PHASE_CONFIG_KEYS[{phase!r}]")
        self.assertTrue({"p1_extract", "p2_vision", "p3_document"} <= phase_ancestors("p4_reconstruct"))
        self.assertTrue({"p1_extract", "p2_vision", "p3_document"} <= phase_ancestors("p6_translate"))
        self.assertNotIn("p5_verify", phase_ancestors("p6_translate"))
        self.assertTrue({"p5_verify", "p7_figures", "p8_proofread"} <= phase_ancestors("p9_export"))

    def test_llm_provider_signatures_match_protocols(self):
        import inspect
        from p0_core.llm import build_provider_callables
        from p0_core.protocols import (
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

    def test_parallel_waves_are_dependency_independent(self):
        for wave in _PARALLEL_WAVES:
            for phase in wave:
                self.assertNotIn(phase, phase_ancestors(phase))
                for other in wave:
                    if other != phase:
                        self.assertNotIn(phase, phase_ancestors(other))

    def test_phase_behavioral_interface_and_zero_cross_phase_imports(self):
        phase_set = set(CONTRACT_PHASES)
        for phase in CONTRACT_PHASES:
            pdir = ROOT / phase
            self.assertTrue(pdir.is_dir(), f"Missing {phase}")
            self.assertTrue((pdir / "phase.py").is_file(), f"Missing {phase}/phase.py")
            self.assertTrue((pdir / "__init__.py").is_file(), f"Missing {phase}/__init__.py")
            phase_module = __import__(f"{phase}.phase", fromlist=["phase"])
            self.assertTrue(hasattr(phase_module, "phase"), f"{phase}.phase exposes no phase object")
            self.assertTrue(callable(getattr(phase_module.phase, "run", None)), f"{phase}.phase.run missing")
            for py in pdir.glob("*.py"):
                tree = ast.parse(py.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, phase_set - {phase}, f"{py} imports {top}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(top, phase_set - {phase}, f"{py} imports from {top}")
