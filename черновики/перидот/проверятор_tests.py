"""Отдельные независимые проверки стенда отбора."""
import unittest
import importlib.util
import sympy as s
from проверятор import R, ROOT, controls, evaluate, positive, regular, from_json, FIELDS, scan_families, run_module


class ExactGates(unittest.TestCase):
    def test_sign_and_root(self):
        self.assertTrue(positive(R**2/(1+R**2)))
        self.assertFalse(positive((R-101)**2))
        self.assertFalse(positive((R-101)*(R-102)))
        self.assertFalse(regular(1/(R-101)))
        self.assertTrue(positive(1/(1+R**2)))

    def test_controls_distinguish_failures(self):
        result = {name: evaluate(name, p) for name, p in controls()}
        for name in ("I014_minimal", "I014_mixed"):
            self.assertEqual(result[name]["verdict"], "TRAPPED_VACUUM")
            self.assertEqual(result[name]["gates"]["common_cone"]["status"], "PASS")
            self.assertEqual(result[name]["gates"]["finite_source_global_escape"]["status"], "NOT_TESTED")
        for name, gate in (("bad_cone","common_cone"), ("bad_energy","kinetic"),
                           ("bad_constraint","two_material_components"),
                           ("bad_pole","regular_coefficients"),
                           ("bad_identity","common_cone")):
            self.assertEqual(result[name]["gates"][gate]["status"], "FAIL")
        self.assertEqual(result["regular_common_cone"]["verdict"], "WEAK_FUNCTIONAL_MISMATCH")

    def test_rational_input_not_eval(self):
        raw = {k:[0] for k in FIELDS}
        raw["F"] = {"num":[1,0,"1/10"],"den":[1]}
        n,p = from_json({"name":"example","coefficients":raw})
        self.assertEqual(n,"example")
        self.assertEqual(p["FR"],R/5)
        raw["F"] = ["__import__('os')"]
        with self.assertRaises(ValueError):
            from_json({"name":"bad","coefficients":raw})

    @unittest.skipUnless(importlib.util.find_spec("pytest"), "pytest not installed")
    def test_regression_entrypoint(self):
        r = run_module(ROOT / "background/центральный_отбор_динамики_tests.py", 90)
        self.assertEqual(r["status"], "PASS", r.get("detail"))
        self.assertGreater(r["passed_tests"], 0)

    def test_scan_distinguishes_all(self):
        rows = [evaluate(name,p) for name,p in scan_families()]
        self.assertEqual(len(rows),12)
        counts = {k:sum(r["verdict"] == k for r in rows)
                  for k in ("TRAPPED_VACUUM","WEAK_FUNCTIONAL_MISMATCH","REJECTED")}
        self.assertEqual(counts, {"TRAPPED_VACUUM":6,"WEAK_FUNCTIONAL_MISMATCH":3,"REJECTED":3})


if __name__ == "__main__":
    unittest.main()
