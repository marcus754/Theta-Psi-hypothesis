import numpy as np

from theta_psi_edge_to_node_momentum import analyze, assembly_matrix


def test_assembly_rule_has_expected_shape():
    assert assembly_matrix(8).shape == (8, 8)


def test_even_periodic_lattice_has_checkerboard_null_mode():
    result = analyze(8)
    assert result["checkerboard_mode_present"] is True
    assert result["components"]["a"]["rank_deficiency"] == 1


def test_checkerboard_vector_is_in_kernel():
    matrix = assembly_matrix(8)
    vector = np.array([(-1.0) ** i for i in range(8)])
    assert np.linalg.norm(matrix @ vector) < 1e-12


def test_map_is_singular_for_all_three_fields():
    result = analyze(16)
    assert all(not item["invertible"] for item in result["components"].values())


def test_report_explains_required_fix():
    assert "изменения схемы" in " ".join(analyze(8)["limitations"])
