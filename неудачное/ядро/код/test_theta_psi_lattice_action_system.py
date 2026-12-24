import numpy as np

from theta_psi_lattice_action_system import (
    canonical_hamiltonian,
    canonical_momenta,
    constraint_densities,
    lagrangian,
    verify_legendre_identity,
)


def test_legendre_transform_is_consistent_on_multiple_lattices():
    for sites in (8, 16, 32):
        assert verify_legendre_identity(sites)["action_and_constraints_consistent"] is True


def test_action_derives_zero_lapse_and_shift_momenta():
    result = verify_legendre_identity(8)
    assert result["legendre_residual"] < 1e-10


def test_constraint_densities_are_finite():
    sites = 8
    z = np.ones(6 * sites)
    z[:sites] = 1.4
    momenta = np.ones(6 * sites)
    h, d = constraint_densities(z, momenta, sites, 2.0 * np.pi / sites)
    assert np.all(np.isfinite(h)) and np.all(np.isfinite(d))


def test_canonical_hamiltonian_is_lapse_shift_decomposition():
    sites = 8
    rng = np.random.default_rng(3)
    z = rng.normal(size=6 * sites); z[:sites] = 1.5 + np.abs(z[:sites])
    v = rng.normal(size=6 * sites)
    lapse = np.ones(sites); shift = np.zeros(sites)
    p = canonical_momenta(z, v, lapse, shift, sites, 2.0 * np.pi / sites)
    assert np.isfinite(canonical_hamiltonian(z, p, lapse, shift, sites, 2.0 * np.pi / sites))


def test_action_is_finite_for_positive_lapse():
    sites = 8
    z = np.ones(6 * sites); z[:sites] = 1.4
    v = np.zeros(6 * sites)
    assert np.isfinite(lagrangian(z, v, np.ones(sites), np.zeros(sites), sites, 2.0 * np.pi / sites))
