import json
from pathlib import Path

from theta_psi_minimal_extensions import check_extension


def _data():
    root = Path(__file__).parents[2] / "scripts" / "theta_psi_core"
    return (
        json.loads((root / "минимальные_расширения.json").read_text(encoding="utf-8"))["extensions"],
        json.loads((root / "реальные_наблюдения.json").read_text(encoding="utf-8")),
    )


def test_minimal_accepted_extension_passes_structure_and_data():
    extensions, real = _data()
    result = check_extension(extensions["minimal_accepted"], real)
    assert result["accepted"] is True
    assert result["derived"]["beta_5"] == 0.0
    assert result["derived"]["radial_mass"] == 2.0


def test_negative_kinetic_extension_is_rejected():
    extensions, real = _data()
    result = check_extension(extensions["ghost_extension"], real)
    assert result["structural_checks"]["ghost_free_signs"] is False
    assert result["accepted"] is False


def test_nonhyperbolic_extension_is_rejected():
    extensions, real = _data()
    result = check_extension(extensions["nonhyperbolic_extension"], real)
    assert result["structural_checks"]["hyperbolic_tensor_sector"] is False
    assert result["accepted"] is False


def test_polarization_operator_adds_one_mode():
    extensions, real = _data()
    result = check_extension(extensions["polarized_extension"], real)
    assert result["structural_checks"]["extra_local_modes"] == 1
