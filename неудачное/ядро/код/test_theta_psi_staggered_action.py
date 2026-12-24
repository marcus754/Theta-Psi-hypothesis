import numpy as np

from theta_psi_staggered_action import action, numerical_momenta, shift_variation, verify_staggered_action


def test_staggered_action_has_node_and_edge_placement():
    assert verify_staggered_action(8)["placement"].startswith("поля")


def test_staggered_action_is_finite():
    result = verify_staggered_action(16)
    assert np.isfinite(result["legendre_value"])


def test_staggered_action_has_lapse_and_shift_primary_constraints():
    result = verify_staggered_action(16)
    assert result["primary_lapse_constraints"] == 16
    assert result["primary_shift_constraints"] == 16


def test_staggered_momenta_are_finite():
    n = 8; dx = 2.0 * np.pi / n
    z = np.ones(6 * n); z[:n] = 1.4
    p = numerical_momenta(z, np.zeros(6 * n), np.ones(n), np.zeros(n), n, dx)
    assert np.all(np.isfinite(p))


def test_staggered_result_is_marked_as_constructed_not_closed():
    assert verify_staggered_action(8)["status"] == "staggered_action_constructed"


def test_shift_variation_produces_one_constraint_per_edge():
    n = 8; dx = 2.0 * np.pi / n
    z = np.ones(6 * n); z[:n] = 1.4
    variation = shift_variation(z, np.zeros(6 * n), np.ones(n), np.zeros(n), n, dx)
    assert variation.shape == (n,)
