# -*- coding: utf-8 -*-
"""Исторический местный анзац прежнего эффективного слоя Θ–Ψ.

This module does not introduce a new geometry.
It records a minimal local action in a preferred slicing, where the matter
sector sees response coefficients `Z_t` and `Z_s`. Its characteristic speed
obeys `c² = Z_s / Z_t`; the corresponding slowing index therefore obeys
`n² = Z_t / Z_s`.

The point of this ledger is narrow:

1. keep the proposed effective layer local;
2. keep weak-field matching explicit;
3. expose which matches to `S_cov` are imposed rather than derived.

Текущее единое действие находится в theory.unified_action.
"""
from __future__ import annotations

from typing import Dict

import sympy as sp

from theory.covariant_action import (
    canonical_action_ledger,
    full_covariant_action_ledger,
    gamma,
    theta0,
    V0,
    m_chi2,
    g_chi_psi,
    lambda_R,
)


def micro_response_ledger() -> Dict[str, sp.Expr]:
    """Return the local response scalar used to generate micro coefficients."""
    derivation = micro_response_derivation_ledger()
    return {
        **derivation,
        "status": sp.Symbol("assumed_minimal_response_ansatz"),
    }


def micro_response_derivation_ledger() -> Dict[str, sp.Expr]:
    """Construct one dimensionally consistent response-scalar ansatz.

    The chosen scalar is a lowest-order nonnegative local ansatz
    built from the weak-field deviation terms:
    - it vanishes at the canonical weak-field point;
    - it is even under sign flips of the fluctuation variables;
    - it contains one independent coefficient scale for every quadratic term;
    - it is local and rotationally invariant on the preferred slicing.
    """
    theta = sp.Symbol("theta_eff", positive=True, real=True)
    R = sp.Symbol("R", nonnegative=True, real=True)
    varphi = sp.Symbol("varphi", real=True)
    grad_theta_sq = sp.Symbol("grad_theta_sq", nonnegative=True, real=True)
    grad_R_sq = sp.Symbol("grad_R_sq", nonnegative=True, real=True)
    grad_varphi_sq = sp.Symbol("grad_varphi_sq", nonnegative=True, real=True)
    M_R = sp.Symbol("M_R", positive=True, real=True)
    M_varphi = sp.Symbol("M_varphi", positive=True, real=True)
    L_theta = sp.Symbol("L_theta", positive=True, real=True)
    L_R = sp.Symbol("L_R", positive=True, real=True)
    L_varphi = sp.Symbol("L_varphi", positive=True, real=True)
    response = sp.Symbol("R_micro", nonnegative=True, real=True)
    delta_theta_sq = sp.simplify((theta / theta0 - 1) ** 2)
    psi_sq = sp.simplify((R / M_R) ** 2)
    varphi_sq = sp.simplify((varphi / M_varphi) ** 2)
    grad_theta_term = sp.simplify((L_theta / theta0) ** 2 * grad_theta_sq)
    grad_R_term = sp.simplify((L_R / M_R) ** 2 * grad_R_sq)
    grad_varphi_term = sp.simplify((L_varphi / M_varphi) ** 2 * grad_varphi_sq)
    response_def = sp.simplify(
        delta_theta_sq
        + psi_sq
        + varphi_sq
        + grad_theta_term
        + grad_R_term
        + grad_varphi_term
    )
    terms = {
        "delta_theta_sq": delta_theta_sq,
        "psi_sq": psi_sq,
        "varphi_sq": varphi_sq,
        "grad_theta_term": grad_theta_term,
        "grad_R_term": grad_R_term,
        "grad_varphi_term": grad_varphi_term,
    }
    axioms = {
        "locality": sp.Integer(1),
        "weak_field_normalization": sp.Integer(1),
        "even_quadratic_order": sp.Integer(1),
        "positive_semidefinite": sp.Integer(1),
        "rotational_invariance": sp.Integer(1),
        "dimensionless_terms": sp.Integer(1),
    }
    return {
        "theta_eff": theta,
        "R": R,
        "varphi": varphi,
        "chi": varphi,
        "M_R": M_R,
        "M_varphi": M_varphi,
        "L_theta": L_theta,
        "L_R": L_R,
        "L_varphi": L_varphi,
        "grad_theta_sq": grad_theta_sq,
        "grad_R_sq": grad_R_sq,
        "grad_varphi_sq": grad_varphi_sq,
        "grad_chi_sq": grad_varphi_sq,
        "delta_theta_sq": delta_theta_sq,
        "psi_sq": psi_sq,
        "varphi_sq": varphi_sq,
        "terms": terms,
        "axioms": axioms,
        "R_micro": response,
        "R_micro_definition": response_def,
        "status": sp.Symbol("assumed_minimal_response_ansatz"),
    }


def micro_measure_derivation_ledger() -> Dict[str, sp.Expr]:
    """Record the assumed preferred-slicing coordinate measure.

    The measure is not a new physical degree of freedom. It is a chosen
    lowest-order positive volume element compatible with the local preferred
    slicing used for the derived micro layer:
    - it is orientation-preserving;
    - it carries unit coordinate normalization;
    - it does not introduce any extra field weight.
    """
    dt = sp.Symbol("dt", positive=True, real=True)
    d3x = sp.Symbol("d3x", positive=True, real=True)
    measure = sp.simplify(dt * d3x)
    axioms = {
        "preferred_slicing": sp.Integer(1),
        "orientation_preserving": sp.Integer(1),
        "unit_coordinate_normalization": sp.Integer(1),
        "no_extra_field_weight": sp.Integer(1),
        "positive_volume_element": sp.Integer(1),
    }
    return {
        "dt": dt,
        "d3x": d3x,
        "measure_dt_d3x": measure,
        "product": measure,
        "axioms": axioms,
        "status": sp.Symbol("assumed_preferred_slicing_measure"),
    }


def micro_action_ledger() -> Dict[str, sp.Expr]:
    """Return the working local effective-action ansatz ledger."""
    resp = micro_response_ledger()
    measure_ledger = micro_measure_derivation_ledger()
    theta = resp["theta_eff"]
    R = resp["R"]
    varphi = resp["varphi"]
    grad_theta_sq = resp["grad_theta_sq"]
    grad_R_sq = resp["grad_R_sq"]
    grad_varphi_sq = resp["grad_varphi_sq"]
    response = resp["R_micro"]
    theta_dot_sq = sp.Symbol("theta_dot_sq", nonnegative=True, real=True)
    R_dot_sq = sp.Symbol("R_dot_sq", nonnegative=True, real=True)
    varphi_dot_sq = sp.Symbol("varphi_dot_sq", nonnegative=True, real=True)

    measure = measure_ledger["measure_dt_d3x"]

    grad_ln_theta_sq = sp.Symbol("grad_ln_theta_sq", nonnegative=True, real=True)
    a_theta = sp.simplify(1 + response)
    b_theta = sp.simplify(gamma**2 + response)
    a_R = sp.simplify(1 + response)
    b_R = sp.simplify(1 + response)
    # On the slowing branch R_micro >= 0 must imply n^2 = Z_t/Z_s >= 1.
    z_t = sp.simplify(1 + 2 * response)
    z_s = sp.simplify(1 + response)

    chi_theta = sp.sqrt(3) * sp.log(theta / theta0)
    v_theta_micro = sp.Rational(1, 2) * m_chi2 * chi_theta**2 + g_chi_psi * chi_theta * R**2
    v_R_micro = sp.Rational(1, 2) * V0 * R**2 + sp.Rational(1, 4) * lambda_R * R**4
    v_matter_micro = sp.Rational(1, 2) * varphi**2 + sp.Rational(1, 4) * varphi**4

    l_theta_micro = sp.Rational(3, 2) * a_theta * grad_ln_theta_sq + sp.Rational(1, 2) * b_theta * grad_theta_sq - v_theta_micro
    l_R_micro = sp.Rational(1, 2) * a_R * grad_R_sq - v_R_micro
    l_matter_micro = sp.Rational(1, 2) * z_t * varphi_dot_sq - sp.Rational(1, 2) * z_s * grad_varphi_sq - v_matter_micro
    l_int_micro = response * (chi_theta * R**2 + chi_theta**2)
    l_micro = sp.simplify(l_theta_micro + l_R_micro + l_matter_micro + l_int_micro)

    n_sq = sp.simplify(z_t / z_s)
    n = sp.sqrt(n_sq)

    weak_field_matching = {
        "R_micro": sp.Integer(0),
        "A_Theta": sp.Integer(1),
        "B_Theta": gamma**2,
        "A_R": sp.Integer(1),
        "B_R": sp.Integer(1),
        "Z_t": sp.Integer(1),
        "Z_s": sp.Integer(1),
        "n_sq": sp.Integer(1),
    }

    bridge_to_covariant = sp.Symbol("S_micro -> S_red -> S_cov")

    return {
        "theta_eff": theta,
        "R": R,
        "varphi": varphi,
        "chi": varphi,
        "R_micro": response,
        "R_micro_definition": resp["R_micro_definition"],
        "measure_dt_d3x": measure,
        "measure_ledger": measure_ledger,
        "theta_dot_sq": theta_dot_sq,
        "R_dot_sq": R_dot_sq,
        "varphi_dot_sq": varphi_dot_sq,
        "chi_dot_sq": varphi_dot_sq,
        "grad_theta_sq": grad_theta_sq,
        "grad_R_sq": grad_R_sq,
        "grad_varphi_sq": grad_varphi_sq,
        "grad_chi_sq": grad_varphi_sq,
        "grad_ln_theta_sq": grad_ln_theta_sq,
        "A_Theta": a_theta,
        "B_Theta": b_theta,
        "A_R": a_R,
        "B_R": b_R,
        "Z_t": z_t,
        "Z_s": z_s,
        "V_Theta": v_theta_micro,
        "V_R": v_R_micro,
        "V_matter": v_matter_micro,
        "L_Theta_micro": l_theta_micro,
        "L_R_micro": l_R_micro,
        "L_matter_micro": l_matter_micro,
        "L_int_micro": l_int_micro,
        "L_micro": l_micro,
        "S_micro": measure * l_micro,
        "n_sq": n_sq,
        "n": n,
        "weak_field_matching": weak_field_matching,
        "bridge_to_covariant": bridge_to_covariant,
        "status": sp.Symbol("assumed_working_micro_action"),
    }


def micro_action_summary() -> Dict[str, sp.Expr]:
    """Return a compact summary of the working effective-action ansatz."""
    return {
        **micro_action_ledger(),
        "status": sp.Symbol("assumed_local_effective_action"),
    }


def micro_to_reduced_bridge_ledger() -> Dict[str, sp.Expr]:
    """Return imposed matching targets from S_micro to S_red."""
    micro = micro_action_ledger()
    canonical = canonical_action_ledger()
    s_red = canonical["S_red"]
    heavy_modes = sp.Symbol("heavy_modes_integrated_out", real=True)
    weak_subs = {
        micro["R_micro"]: sp.Integer(0),
    }
    weak_l_theta = sp.simplify(micro["L_Theta_micro"].subs(weak_subs))
    weak_l_R = sp.simplify(micro["L_R_micro"].subs(weak_subs))
    weak_l_matter = sp.simplify(micro["L_matter_micro"].subs(weak_subs))
    weak_n_sq = sp.simplify(micro["n_sq"].subs(weak_subs))
    bridge_conditions = {
        "locality": sp.Integer(1),
        "weak_field_match": sp.Integer(1),
        "R_micro_to_0": sp.Integer(1),
        "match_n_sq": micro["n_sq"],
        "integrate_heavy_modes": heavy_modes,
        "no_new_geometry": sp.Integer(1),
        "reduced_clock_sector": sp.Integer(1),
    }
    weak_field_reduction = {
        "weak_subs": weak_subs,
        "L_Theta_micro_weak": weak_l_theta,
        "L_R_micro_weak": weak_l_R,
        "L_matter_micro_weak": weak_l_matter,
        "n_sq_weak": weak_n_sq,
        "n_weak": sp.sqrt(weak_n_sq),
    }
    reduction_targets = {
        "S_red": s_red,
        "L_Theta_target": canonical["L_Theta"],
        "L_R_target": canonical["L_R"],
        "U_red_target": canonical["U_red"],
        "L_refr_target": canonical["L_refr"],
        "Phi_eff_target": canonical["Phi_eff"],
        "J_refr_target": canonical["J_refr"],
        "R_micro_target": sp.Integer(0),
    }
    return {
        **micro,
        "S_red_from_micro": s_red,
        "heavy_modes_integrated_out": heavy_modes,
        "bridge_conditions": bridge_conditions,
        "weak_field_reduction": weak_field_reduction,
        "reduction_targets": reduction_targets,
        "status": sp.Symbol("conditional_matching_to_reduced_target"),
    }


def micro_to_covariant_bridge_ledger() -> Dict[str, sp.Expr]:
    """Return the imposed match to the effective covariant completion."""
    reduction = micro_to_reduced_bridge_ledger()
    canonical_cov = full_covariant_action_ledger()
    s_cov = canonical_cov["S_cov"]
    return {
        **reduction,
        "S_cov": s_cov,
        "matter_completion": canonical_cov["S_matter"],
        "status": sp.Symbol("conditional_matching_to_covariant_completion"),
    }


def propagation_law_closure_ledger() -> Dict[str, sp.Expr]:
    """Return the conditional universal-response contract.

    This ledger pins three points:
    1. `g`/`g_hat` are bookkeeping records, not primary ontology;
    2. all matter sectors share one response ratio `Z_t/Z_s` for `n²`;
    3. the weak-field normalization is fixed before any fit.
    """
    micro = micro_action_ledger()
    bridge = micro_to_covariant_bridge_ledger()
    canonical = full_covariant_action_ledger()

    z_t = micro["Z_t"]
    z_s = micro["Z_s"]
    n_sq = sp.simplify(z_t / z_s)
    n = sp.sqrt(n_sq)
    phi_eff = canonical["Phi_eff"]
    weak_n_linear = sp.simplify(1 + 2 * phi_eff)

    species_a, species_b = sp.symbols("chi_a chi_b")
    universal_response = {
        "Z_t_chi_a": z_t,
        "Z_t_chi_b": z_t,
        "Z_s_chi_a": z_s,
        "Z_s_chi_b": z_s,
        "n_sq_chi_a": n_sq,
        "n_sq_chi_b": n_sq,
        "species_independent": sp.Integer(1),
    }
    bookkeeping_conditions = {
        "primary_ontology": (sp.Symbol("Theta_mu_nu"), sp.Symbol("Psi")),
        "g_hat_independent_dof": sp.Integer(0),
        "g_hat_role": sp.Symbol("technical_propagation_record"),
        "matter_completion_only": bridge["matter_completion"],
    }
    weak_subs = {micro["R_micro"]: sp.Integer(0)}
    weak_field_closure = {
        "R_micro_limit": sp.Integer(0),
        "Z_t_weak": sp.simplify(z_t.subs(weak_subs)),
        "Z_s_weak": sp.simplify(z_s.subs(weak_subs)),
        "n_sq_weak": sp.simplify(n_sq.subs(weak_subs)),
        "n_weak": sp.simplify(n.subs(weak_subs)),
        "n_linear_observable_normalization": weak_n_linear,
        "normalization_fixed_before_fit": sp.Integer(1),
    }
    observable_map = {
        "redshift": sp.Symbol("requires_derived_N_t"),
        "delay": sp.Symbol("t_signal = integral_n_opt_dl"),
        "lensing": sp.Symbol("alpha = integral_grad_perp_ln_n_opt_dl"),
        "probe_acceleration": sp.Symbol("requires_derived_N_t"),
    }
    closure_chain = (
        "S_micro",
        "R_micro",
        "universal_Z_t_Z_s",
        "n_sq_equals_Z_t_over_Z_s",
        "g_hat_bookkeeping_only",
        "weak_field_observables",
    )
    return {
        "species": (species_a, species_b),
        "Z_t": z_t,
        "Z_s": z_s,
        "n_sq": n_sq,
        "n": n,
        "universal_response": universal_response,
        "bookkeeping_conditions": bookkeeping_conditions,
        "weak_field_closure": weak_field_closure,
        "observable_map": observable_map,
        "closure_chain": closure_chain,
        "S_cov": bridge["S_cov"],
        "status": sp.Symbol("conditional_universal_response_contract"),
    }


def vacuum_offset_source_ledger() -> Dict[str, sp.Expr]:
    """Record what the coordinate-density check can say about a vacuum offset.

    Differentiating the constant density gives zero, but this calculation holds
    the preferred-slicing measure fixed.  If the physical measure depends on
    Θ or Ψ, its variation supplies an additional source term.  Consequently
    decoupling of the absolute offset is not established by this ledger.
    """
    micro = micro_action_ledger()
    theta = micro["theta_eff"]
    R = micro["R"]
    chi = micro["chi"]
    response = micro["R_micro"]
    measure = micro["measure_dt_d3x"]
    n_sq = micro["n_sq"]
    n = micro["n"]

    vacuum_offset = sp.Symbol("Lambda_vac_offset", real=True)
    boundary_delta = sp.Symbol("Delta_Gamma_boundary", real=True)
    response_delta = sp.Symbol("Delta_response", real=True)

    absolute_offset_action = sp.simplify(measure * vacuum_offset)
    response_observable_action = sp.simplify(measure * response_delta * n)
    boundary_observable_action = sp.simplify(measure * boundary_delta * n)

    source_variables = {
        "theta_eff": theta,
        "R": R,
        "chi": chi,
        "R_micro": response,
    }
    offset_sources = {
        name: sp.simplify(sp.diff(vacuum_offset, var))
        for name, var in source_variables.items()
    }
    response_sources = {
        name: sp.simplify(sp.diff(response_delta * n, var))
        for name, var in source_variables.items()
    }
    boundary_sources = {
        name: sp.simplify(sp.diff(boundary_delta * n, var))
        for name, var in source_variables.items()
    }

    return {
        "vacuum_offset": vacuum_offset,
        "absolute_offset_action": absolute_offset_action,
        "response_observable_action": response_observable_action,
        "boundary_observable_action": boundary_observable_action,
        "source_variables": source_variables,
        "offset_sources": offset_sources,
        "response_sources": response_sources,
        "boundary_sources": boundary_sources,
        "coordinate_density_derivatives_zero": sp.Integer(
            int(all(value == 0 for value in offset_sources.values()))
        ),
        "measure_variation_included": sp.Integer(0),
        "additive_constant_decouples": sp.Symbol("not_established"),
        "response_source_allowed": sp.Integer(
            int(response_sources["R_micro"] != 0)
        ),
        "boundary_source_allowed": sp.Integer(
            int(boundary_sources["R_micro"] != 0)
        ),
        "n_sq": n_sq,
        "n": n,
        "source_rule": sp.Symbol("full_source_requires_measure_variation"),
        "status": sp.Symbol("incomplete_vacuum_offset_variation"),
    }


def micro_derivation_ledger() -> Dict[str, sp.Expr]:
    """Return the ordered matching ladder from the working action.

    The ledger is intentionally concrete:
    1. start from `S_micro`;
    2. impose weak-field matching and integrate heavy modes;
    3. assemble the reduced canonical blocks;
    4. complete to `S_cov`.

    The entries named ``*_derived`` are retained for API compatibility; their
    values are matching targets and are not obtained by integrating the
    displayed heavy modes.
    """
    micro = micro_action_ledger()
    canonical = canonical_action_ledger()
    covariant = full_covariant_action_ledger()
    reduction = micro_to_reduced_bridge_ledger()
    bridge = micro_to_covariant_bridge_ledger()
    propagation = propagation_law_closure_ledger()
    return {
        "S_micro": micro["S_micro"],
        "R_micro": micro["R_micro"],
        "R_micro_definition": micro["R_micro_definition"],
        "measure_dt_d3x": micro["measure_dt_d3x"],
        "measure_ledger": micro["measure_ledger"],
        "weak_field_matching": micro["weak_field_matching"],
        "bridge_conditions": reduction["bridge_conditions"],
        "weak_field_reduction": reduction["weak_field_reduction"],
        "reduction_targets": reduction["reduction_targets"],
        "S_red_derived": canonical["S_red"],
        "S_cov_derived": covariant["S_cov"],
        "S_matter_completion": covariant["S_matter"],
        "propagation_law_closure": propagation,
        "derivation_steps": [
            "S_micro",
            "derive_R_micro",
            "weak_field_projection",
            "integrate_heavy_modes",
            "assemble_S_red",
            "add_S_matter_completion",
            "close_propagation_law",
            "S_cov",
        ],
        "bridge": bridge,
        "status": sp.Symbol("conditional_microphysics_matching_ladder"),
    }


def micro_symbol_statuses() -> Dict[str, Dict[str, sp.Expr]]:
    """Return symbol statuses distinguishing assumptions from consequences.

    The table splits symbols into:
    - derived: obtained by projection or algebraic matching;
    - assumed: minimal fields taken as part of the bridge;
    - diagnostic: used only as a compact consequence check.
    """
    micro = micro_action_ledger()
    bridge = micro_to_reduced_bridge_ledger()
    strong = micro_to_strongfield_primary_bridge()
    return {
        "theta_eff": {
            "status": sp.Symbol("derived"),
            "reason": sp.Symbol("projection from Theta_mu_nu"),
            "symbol": micro["theta_eff"],
        },
        "measure_dt_d3x": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("chosen preferred-slicing coordinate measure"),
            "symbol": micro["measure_dt_d3x"],
        },
        "R": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("minimal energy-sector amplitude in the bridge"),
            "symbol": micro["R"],
        },
        "chi": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("minimal matter-sector field"),
            "symbol": micro["chi"],
        },
        "R_micro": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("chosen minimal local quadratic response ansatz"),
            "symbol": micro["R_micro"],
        },
        "Z_t": {
            "status": sp.Symbol("conditional"),
            "reason": sp.Symbol("consequence of the assumed micro action"),
            "symbol": micro["Z_t"],
        },
        "Z_s": {
            "status": sp.Symbol("conditional"),
            "reason": sp.Symbol("consequence of the assumed micro action"),
            "symbol": micro["Z_s"],
        },
        "n_sq": {
            "status": sp.Symbol("conditional"),
            "reason": sp.Symbol("matching rule n^2 = Z_t / Z_s"),
            "symbol": micro["n_sq"],
        },
        "n": {
            "status": sp.Symbol("conditional"),
            "reason": sp.Symbol("square root of the matched refractive index"),
            "symbol": micro["n"],
        },
        "S_micro": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("working local action ansatz"),
            "symbol": micro["S_micro"],
        },
        "S_red": {
            "status": sp.Symbol("matched"),
            "reason": sp.Symbol("assigned reduction target; heavy-mode integration not shown"),
            "symbol": bridge["S_red_from_micro"],
        },
        "S_cov": {
            "status": sp.Symbol("assumed"),
            "reason": sp.Symbol("effective covariant completion added as a target"),
            "symbol": full_covariant_action_ledger()["S_cov"],
        },
        "finite_redshift": {
            "status": sp.Symbol("diagnostic"),
            "reason": sp.Symbol("single strong-field consequence on the compact branch"),
            "symbol": strong["strongfield_primary_consequence"]["finite_redshift"],
        },
        "finite_delay": {
            "status": sp.Symbol("diagnostic"),
            "reason": sp.Symbol("single strong-field consequence on the compact branch"),
            "symbol": strong["strongfield_primary_consequence"]["finite_delay"],
        },
        "global_horizon_status": {
            "status": sp.Symbol("diagnostic"),
            "reason": sp.Symbol("single strong-field consequence on the compact branch"),
            "symbol": strong["strongfield_primary_consequence"]["global_horizon_status"],
        },
        "bridge_to_covariant": {
            "status": sp.Symbol("conditional"),
            "reason": sp.Symbol("matching chain without an explicit heavy-mode integration"),
            "symbol": micro["bridge_to_covariant"],
        },
    }


def micro_to_strongfield_primary_bridge(
) -> Dict[str, sp.Expr]:
    """Return diagnostic strong-field proxies tied to the working micro layer.

    The reduction is theory-only: it is built from the micro derivation ledger and
    the diagnostic strong-field refractive rule, without calling into `checks/*`.
    """
    from theory.micro_strongfield import micro_to_strongfield_primary_bridge as bridge

    return bridge()
