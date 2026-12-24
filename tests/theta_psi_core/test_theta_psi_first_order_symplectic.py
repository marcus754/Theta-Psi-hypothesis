import numpy as np

from theta_psi_first_order_symplectic import relative_canonical_scale, symplectic_from_one_form


def test_one_form_generates_symplectic_matrix():
    matrix = [[0.0, -1.0], [1.0, 0.0]]
    omega = symplectic_from_one_form(matrix)
    assert np.allclose(omega, [[0.0, 2.0], [-2.0, 0.0]])


def test_scale_is_derived_from_form():
    omega = symplectic_from_one_form([[0.0, -2.0], [2.0, 0.0]])
    result = relative_canonical_scale(omega)
    assert result["relative_scale"] == 4.0
    assert result["canonical_shape"] is True
    assert result["nondegenerate"] is True


def test_wrong_shape_is_detected():
    omega = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    result = relative_canonical_scale(omega)
    assert result["canonical_shape"] is False
    assert result["nondegenerate"] is False
