import sympy as sp

from theory.action_derivation import (
    adm_minimal_quadratic_derivation,
    current_action_derivation,
    derivation_status_ledger,
    refractive_function_derivation_status,
    refractive_semigroup_principle,
    strongfield_bridge_derivation_status,
)


def test_adm_minimal_quadratic_derivation_sets_mixings_to_zero():
    d = adm_minimal_quadratic_derivation()
    assert d["status"] == sp.Symbol("legacy_adm_quadratic_model")
    assert d["K_from_action"].shape == (3, 3)
    assert d["G_from_action"].shape == (3, 3)
    assert d["M_from_action"].shape == (3, 3)
    assert all(v == 0 for v in d["derived_zero_mixings"].values())
    assert d["cs2_from_action"] == (1, 1, 1)
    assert d["requires_extra_operators_for_nonzero_mixings"] == 1


def test_refractive_f_v1_is_marked_as_legacy():
    d = refractive_function_derivation_status()
    assert d["status"] == sp.Symbol("legacy_refractive_function")
    assert "F_v1" in d["legacy_function_choice"]
    assert d["legacy_argument"] == sp.Symbol("J_refr", nonnegative=True, real=True)
    assert d["current_action_contains_term"] == 0


def test_refractive_semigroup_principle_yields_exponential_solution():
    d = refractive_semigroup_principle()
    assert d["status"] == sp.Symbol("legacy_refractive_semigroup")
    assert "S(J) = 1 - F(J)" in d["residual"]
    assert str(d["semigroup_law"]).startswith("Eq(")
    assert "exp(-J/J_star)" in str(d["normalized_solution"])
    assert "1 - exp(-J/J_star)" in str(d["F_solution"])


def test_strongfield_bridge_scales_are_not_derived_without_sourced_solution():
    d = strongfield_bridge_derivation_status()
    assert d["status"] == sp.Symbol("legacy_strongfield_bridge")
    assert d["forbidden_as_canon"] == 1
    assert d["current_action_contains_bridge"] == 0
    assert "theta_c_scale" in d["not_derived_scales"]


def test_derivation_status_ledger_collects_all_risky_knobs():
    d = derivation_status_ledger()
    assert d["status"] == sp.Symbol("unified_action_derivation_status")
    assert set(d) >= {
        "current",
        "legacy_adm",
        "legacy_refractive",
        "legacy_strongfield_bridge",
    }


def test_current_action_derives_trace_lock_and_normalization():
    d = current_action_derivation()
    assert d["status"] == sp.Symbol("current_unified_action_derived")
    assert d["trace_coefficient"] == sp.Rational(1, 2)
    assert d["A_over_kappa"] == 4
    assert d["clock_spatial_lock"] == sp.Eq(
        sp.Symbol("sigma"), sp.Symbol("u")
    )
