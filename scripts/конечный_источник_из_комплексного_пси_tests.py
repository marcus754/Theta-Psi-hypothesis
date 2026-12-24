"""Проверки формул конечного источника из комплексного Ψ."""

import importlib.util
from pathlib import Path

import sympy as sp


PATH = Path(__file__).with_name("конечный_источник_из_комплексного_пси.py")
SPEC = importlib.util.spec_from_file_location("конечный_источник", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_source_variation():
    assert MODULE.reduced_density()["source_residual"] == 0


def test_weak_amplitude_equation():
    residual, leading = MODULE.weak_amplitude_residual()
    u, f, lap_f, grad_dot, mu, eps, c = sp.symbols(
        "u f lap_f grad_dot mu eps c", real=True
    )
    scale = sp.symbols("scale")
    scaled = residual.subs(
        {
            u: scale * u,
            eps: scale * eps,
            lap_f: scale * lap_f,
            grad_dot: scale**2 * grad_dot,
        }
    )
    first_order = sp.diff(scaled, scale).subs(scale, 0)
    assert sp.expand(first_order - leading) == 0


def test_free_identity_is_positive_in_decay_band():
    identity = MODULE.free_profile_identity()
    value = identity.subs(
        {
            sp.Symbol("grad_norm", nonnegative=True): 2,
            sp.Symbol("norm", nonnegative=True): 3,
            sp.Symbol("mu", nonnegative=True): 5,
            sp.Symbol("omega", nonnegative=True): 4,
            sp.Symbol("c", nonnegative=True): 7,
        }
    )
    assert value > 0


def test_weak_ground_state_exists_without_nodes():
    result = MODULE.solve_weak_ground_state(tolerance=1e-5)
    assert result["success"]
    assert result["nodes"] == 0
    assert 0.97 < result["eigenvalue"] < 0.99
    assert 1.89 < result["central_v"] < 1.91


def test_weak_ground_state_satisfies_virial_identity():
    result = MODULE.solve_weak_ground_state(tolerance=1e-5)
    assert abs(result["virial"] / result["kinetic"]) < 2e-4
    assert result["kinetic"] > 0
    assert result["attraction"] < 0


def test_enclosed_charge_radii_are_ordered():
    result = MODULE.solve_weak_ground_state(tolerance=1e-5)
    radii = result["radii"]
    assert 2.2 < radii[0.5] < 2.3
    assert radii[0.5] < radii[0.9] < radii[0.99]
    assert radii[0.99] < 8.0


def test_family_invariants_are_positive():
    result = MODULE.solve_weak_ground_state(tolerance=1e-5)
    invariants = MODULE.family_invariants(result)
    assert 1.93 < invariants["central_u_over_binding"] < 1.95
    assert 0 < invariants["mass_radius_50"]
    assert invariants["mass_radius_50"] < invariants["mass_radius_90"]
    assert invariants["mass_radius_90"] < invariants["mass_radius_99"]


def test_radial_fixed_charge_hessian_is_positive():
    coarse = MODULE.radial_fixed_charge_spectrum(points=100)
    fine = MODULE.radial_fixed_charge_spectrum(points=180)
    assert coarse[0] > 0
    assert fine[0] > 0
    assert abs(fine[0] - coarse[0]) < 0.01
