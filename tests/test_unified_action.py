import sympy as sp

from theory.unified_action import (
    deformation_ledger,
    homogeneous_reduction_ledger,
    potential_ledger,
    unified_action_ledger,
    weak_observable_ledger,
)


def test_logarithmic_form_derives_trace_coefficient_and_A():
    d = deformation_ledger()
    assert d["alpha"] == sp.Rational(1, 2)
    assert d["trace_reversed"] == (
        2 * sp.Symbol("du", real=True) ** 2
        - sp.Rational(3, 2) * sp.Symbol("dy", real=True) ** 2
        + sp.Symbol("shear2", real=True)
    )
    assert sp.simplify(d["A"] - 4 * d["kappa"]) == 0
    assert sp.simplify(d["C"] - (2 * d["C0"] - 3 * d["kappa"])) == 0


def test_boundary_potential_has_required_limits():
    d = potential_ledger()
    u = d["u"]
    V = d["V_boundary"]
    assert V.subs(u, 0) == 0
    assert sp.diff(V, u).subs(u, 0) == 0
    assert sp.diff(V, u, 2).subs(u, 0) == 0
    assert sp.simplify(sp.limit(V / u**4, u, 0) - d["Lambda"]**4 / 12) == 0
    assert d["strong_boundary_coefficient"] == d["Lambda"]**4


def test_three_weak_coefficients_share_one_kappa():
    d = weak_observable_ledger()
    c, G, M, r, impact = sp.symbols(
        "c G M r R_perp", positive=True, real=True
    )
    assert sp.simplify(d["A_match"] - c**2 / (4 * sp.pi * G)) == 0
    assert sp.simplify(
        d["static_energy_coefficient"] - c**4 / (4 * sp.pi * G)
    ) == 0
    assert sp.simplify(d["u_far"] - G * M / (c**2 * r)) == 0
    assert sp.simplify(d["sigma_far"] - d["u_far"]) == 0
    assert sp.simplify(d["light_bending"] - 4 * G * M / (impact * c**2)) == 0
    assert sp.simplify(d["rotation_coefficient"] - 2 * G / c**2) == 0
    assert d["ray_index_linear_coefficient"] == 2
    assert sp.simplify(d["shift_dipole_coefficient"] + 2 * G / c**2) == 0
    assert sp.simplify(d["axis_precession_coefficient"] - G / c**2) == 0
    assert d["axis_to_orbital_ratio"] == sp.Rational(1, 2)


def test_homogeneous_reduction_has_positive_kinetic_energy_and_charge():
    d = homogeneous_reduction_ledger()
    t = d["t"]
    u, sigma, R, phi = d["fields"]
    velocities = tuple(sp.diff(field, t) for field in d["fields"])
    kinetic_hessian = sp.simplify(sp.hessian(d["L"], velocities))
    assert kinetic_hessian[0, 1] != 0
    assert sp.simplify(kinetic_hessian[2, 2] - d["volume"] / d["s"]) == 0
    assert sp.simplify(
        kinetic_hessian[3, 3] - d["volume"] * R**2 / d["s"]
    ) == 0
    assert sp.diff(d["L"], phi) == 0
    assert d["phase_charge"] == d["momenta"][3]
    assert sp.simplify(d["eom_lambda_c"] + d["volume"] * d["y"]) == 0
    assert not d["energy"].has(sp.Symbol("gamma"))


def test_psi_dispersion_derives_observed_scale_and_local_time():
    d = homogeneous_reduction_ledger()
    _, sigma, _, _ = d["fields"]
    assert d["observed_scale"] == sp.exp(sigma)
    assert sp.simplify(
        d["omega_coordinate"] / d["local_time_rate"] - d["omega_local"]
    ) == 0
    assert sp.simplify(
        d["observed_hubble"] - sp.diff(sigma, d["t"]) / d["s"]
    ) == 0


def test_central_observed_equations_use_a_exp_u_and_physical_charge():
    d = homogeneous_reduction_ledger()["central_observed"]
    tau = d["tau"]
    assert d["a"] == sp.exp(d["U"])
    assert d["H"] == sp.diff(d["U"], tau)
    assert d["phase_charge"] == d["a"]**3 * d["R"]**2 * sp.diff(d["phi"], tau)
    assert d["eom_R"].has(3 * d["H"] * sp.diff(d["R"], tau))


def test_unified_ledger_excludes_old_parameters():
    d = unified_action_ledger()
    assert d["status"] == sp.Symbol("unified_theta_psi_action")
    assert d["legacy_parameters_absent"] == ("gamma", "m_chi", "g_chi_psi")
    assert d["linear_constraints"]["rank_after_shift"] == 4
    assert d["linear_constraints"]["physical_theta_combinations"] == 3
