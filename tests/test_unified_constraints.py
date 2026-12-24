import sympy as sp

from theory.constraint_analysis import linear_constraint_ledger


def test_shift_operator_is_invertible_for_nonzero_wave_number():
    d = linear_constraint_ledger()
    assert sp.simplify(d["shift_operator"].det()) != 0


def test_eliminating_shift_removes_three_velocity_directions():
    d = linear_constraint_ledger()
    assert d["rank_before_shift"] == 7
    assert d["rank_after_shift"] == 4


def test_shift_directions_are_null_after_elimination():
    d = linear_constraint_ledger()
    for vector in d["null_vectors"]:
        assert sp.simplify(d["reduced_kinetic"] * vector) == sp.zeros(7, 1)


def test_momentum_constraints_remove_two_vectors_and_one_scalar():
    d = linear_constraint_ledger()
    constraints = d["momentum_constraints"]
    p = d["momenta"]
    k = d["k"]
    assert sp.simplify(constraints[0] - k * p[5] / sp.sqrt(2)) == 0
    assert sp.simplify(constraints[1] - k * p[6] / sp.sqrt(2)) == 0
    assert sp.simplify(
        constraints[2] - k * (p[1] / 3 - sp.sqrt(sp.Rational(2, 3)) * p[3])
    ) == 0


def test_positive_spatial_operator_closes_generic_second_class_chain():
    d = linear_constraint_ledger()
    assert sp.simplify(d["breaking_operator"].det()) != 0
    assert d["generic_second_class_constraints"] == 12
    assert d["physical_theta_combinations_before_central"] == 4
    assert d["central_constraint_chain"] == 4
    assert d["physical_theta_combinations"] == 3
