import sympy as sp

from theory.unified_static import spherical_static_ledger


def test_spherical_equation_has_source_and_boundary_signs():
    data = spherical_static_ledger()
    u = data["u"]
    expected = (
        data["zeta"] * data["c"] ** 2 * data["bilaplace_u"]
        - data["A"] * data["c"] ** 2 * data["laplace_u"]
        + 2 * data["Lambda"] ** 4 * (sp.sinh(u) - u)
        - sp.exp(-u) * data["rho"]
    )
    assert sp.simplify(data["equation"] - expected) == 0


def test_linear_point_profile_is_finite_and_keeps_inverse_radius_tail():
    data = spherical_static_ledger()
    expected_center = data["mass"] / (
        4 * sp.pi * sp.sqrt(data["A"] * data["zeta"])
    )
    expected_far = data["mass"] / (4 * sp.pi * data["A"])
    assert sp.simplify(data["center_value"] - expected_center) == 0
    assert sp.simplify(data["far_coefficient"] - expected_far) == 0


def test_linear_point_profile_solves_the_vacuum_operator_away_from_center():
    data = spherical_static_ledger()
    r = data["r"]
    profile = data["point_profile"]
    laplace = sp.diff(profile, r, 2) + 2 * sp.diff(profile, r) / r
    bilaplace = sp.diff(laplace, r, 2) + 2 * sp.diff(laplace, r) / r
    assert sp.simplify(
        data["zeta"] * data["c"] ** 2 * bilaplace
        - data["A"] * data["c"] ** 2 * laplace
    ) == 0


def test_local_cell_equilibrium_has_the_required_balance():
    data = spherical_static_ledger()
    u_cell, rho_cell = sp.symbols(
        "u_cell rho_cell", nonnegative=True, real=True
    )
    expected = (
        2 * data["Lambda"] ** 4 * (sp.sinh(u_cell) - u_cell)
        - rho_cell * sp.exp(-u_cell)
    )
    assert sp.simplify(data["cell_equation"] - expected) == 0
    assert data["cell_equation"].subs({u_cell: 0, rho_cell: 0}) == 0
