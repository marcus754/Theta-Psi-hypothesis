from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import sympy as sp

MODULE_PATH = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "theta_psi_core_symbolic.py")
spec = importlib.util.spec_from_file_location("theta_psi_core_symbolic", MODULE_PATH)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_parent_count_n2() -> None:
    count = module.parent_constraint_count(2)
    assert count.gravity_physical_dof == 2
    assert count.matter_physical_dof == 4
    assert count.parent_auxiliary_physical_dof == 0
    assert count.total_physical_dof == 6


def test_adm_nullity() -> None:
    _, rank, nullspace = module.adm_velocity_hessian()
    assert rank == 6
    assert len(nullspace) == 4


def test_phase_speed() -> None:
    coeffs = module.kessence_coefficients()
    P_Y, P_YY, Y = sp.symbols("P_Y P_YY Y", real=True)
    assert sp.simplify(coeffs["A"] - (P_Y + 2 * Y * P_YY)) == 0
    assert sp.simplify(coeffs["c_phase_squared"] - P_Y / (P_Y + 2 * Y * P_YY)) == 0


def test_flat_clock_no_go() -> None:
    result = module.flat_clock_no_go()
    assert result["clock_k2_coefficient_on_branch"] == 0


def test_disformal_map() -> None:
    result = module.disformal_invertibility_trials(trials=50, seed=42)
    assert result["signature_failures"] == 0
    assert result["max_theta_reconstruction_error"] < 1e-10
    assert result["max_g_unit_clock_error"] < 1e-10
