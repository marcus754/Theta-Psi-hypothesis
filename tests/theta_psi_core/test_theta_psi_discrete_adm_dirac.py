import json
from pathlib import Path

from theta_psi_discrete_adm_dirac import derive_local_adm


def _candidates():
    path = (Path(__file__).parents[2] / "scripts" / "theta_psi_core" / "дискретный_ADM_кандидат.json")
    return json.loads(path.read_text(encoding="utf-8"))["candidates"]


def test_local_adm_derives_lapse_and_shift_primary_constraints():
    result = derive_local_adm(_candidates()["mixed_gradient_cell"])
    assert result["primary_constraints"] == ["p_N = 0", "p_beta = 0"]
    assert result["local_constraints_present"] is True


def test_local_adm_derives_hamiltonian_and_momentum_constraints():
    result = derive_local_adm(_candidates()["mixed_gradient_cell"])
    assert "p_a" in result["secondary_hamiltonian_constraint"]
    assert "grad_R" in result["secondary_momentum_constraint"]


def test_gradient_mixing_enters_lagrangian():
    result = derive_local_adm(_candidates()["mixed_gradient_cell"])
    assert "grad_a" in result["lagrangian"]
    assert "g*R*s" in result["lagrangian"] or "R*g*s" in result["lagrangian"]


def test_velocity_hessian_excludes_lapse_and_shift_velocities():
    result = derive_local_adm(_candidates()["mixed_gradient_cell"])
    assert result["numeric_velocity_hessian_shape"] == [3, 3]
    assert result["numeric_velocity_hessian_rank"] == 3
