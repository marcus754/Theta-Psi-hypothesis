import numpy as np

from theta_psi_first_order_symplectic import symplectic_from_one_form
from theta_psi_operator_to_one_form import (
    one_form_from_operator_coefficients,
    symplectic_scale_from_operator,
)


def test_operator_coefficient_builds_one_form():
    one_form = one_form_from_operator_coefficients([2.0])
    omega = symplectic_from_one_form(one_form)
    assert np.allclose(omega, [[0.0, 2.0], [-2.0, 0.0]])


def test_multiple_pairs_keep_their_operator_scales():
    one_form = one_form_from_operator_coefficients([1.0, 3.0])
    omega = symplectic_from_one_form(one_form)
    assert np.allclose(omega[0:2, 0:2], [[0.0, 1.0], [-1.0, 0.0]])
    assert np.allclose(omega[2:4, 2:4], [[0.0, 3.0], [-3.0, 0.0]])
    assert symplectic_scale_from_operator([1.0, -3.0]) == [1.0, 3.0]


def test_zero_operator_is_rejected():
    try:
        one_form_from_operator_coefficients([0.0])
    except ValueError:
        pass
    else:
        raise AssertionError("нулевой c_Omega не был отклонён")
