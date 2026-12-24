import numpy as np

from theta_psi_weighted_edge_assembly import analyze, weighted_assembly_matrix


def test_weighted_matrix_is_square():
    assert weighted_assembly_matrix(8).shape == (8, 8)


def test_weighted_map_removes_checkerboard_singularity():
    result = analyze(8)
    assert result["invertible"] is True
    assert result["checkerboard_image_norm"] > 0


def test_weighted_map_is_regular_for_multiple_even_sizes():
    assert all(analyze(n)["invertible"] for n in (4, 6, 8, 16))


def test_weighted_map_has_positive_minimum_singular_value():
    assert analyze(16)["minimum_singular_value"] > 0


def test_report_keeps_action_derivation_as_requirement():
    assert "вывести" in " ".join(analyze(8)["limitations"])
