import sympy as sp

from background.unified_symbolic import unified_background_ledger


def test_background_comes_from_unified_action():
    data = unified_background_ledger()
    assert str(data["status"]) == "unified_background_reduction"
    assert data["central_invariant"] == 1
    _, sigma, _, _ = data["fields"]
    assert data["cosmological_identification"] == sp.Eq(
        data["observed_scale"], sp.exp(sigma)
    )
    assert sp.simplify(
        data["eom_lambda_c"] + data["volume"] * data["y"]
    ) == 0


def test_phase_charge_is_conserved_coordinate():
    data = unified_background_ledger()
    _, sigma, R, phi = data["fields"]
    t = data["t"]
    expected = sp.exp(3 * sigma) / data["s"] * R**2 * sp.diff(phi, t)
    assert sp.simplify(data["phase_charge"] - expected) == 0


def test_radial_equation_has_the_required_redshift_factor():
    data = unified_background_ledger()
    u, sigma, R, phi = data["fields"]
    t = data["t"]
    expected = (
        sp.diff(R, t, 2)
        + (3 * sp.diff(sigma, t) + sp.diff(u, t)) * sp.diff(R, t)
        - R * sp.diff(phi, t) ** 2
        + data["s"] ** 2 * sp.diff(data["W"], R)
    )
    factor = data["volume"] / data["s"]
    assert sp.simplify(data["eom_R"] / factor - expected) == 0
