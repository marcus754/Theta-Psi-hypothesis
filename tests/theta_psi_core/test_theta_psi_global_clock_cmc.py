import json
from pathlib import Path

REPORT = json.loads(
    (Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_global_clock_cmc_report.json').read_text()
)


def test_global_status():
    assert REPORT['all_checks_passed'] is True


def test_clock_projectability():
    block = REPORT['clock_projectability']
    assert block['projector_rank'] == block['sites'] - 1
    assert block['constraint_matrix_rank'] == block['expected_constraint_rank']
    assert block['projector_idempotence_error'] < 1e-10
    assert block['one_global_pair_survives'] is True


def test_cmc_constraint_pair():
    block = REPORT['cmc_green_dirac']
    assert block['projected_operator_rank'] == block['expected_projected_rank']
    assert block['constraint_matrix_rank'] == block['expected_constraint_rank']
    assert block['minimum_reduced_eigenvalue'] > 0


def test_green_operator():
    block = REPORT['cmc_green_dirac']
    assert block['green_identity_error'] < 1e-9
    assert block['green_zero_mode_error'] < 1e-9


def test_dirac_bracket_annihilates_constraints():
    block = REPORT['cmc_green_dirac']
    assert block['dirac_constraint_annihilation_error'] < 1e-9
    assert block['dirac_antisymmetry_error'] < 1e-9


def test_lapse_fixing():
    block = REPORT['lapse_fixing']
    assert block['all_lapses_positive'] is True
    assert block['minimum_operator_eigenvalue'] > 0
    assert block['maximum_residual'] < 1e-9
    assert block['maximum_mean_normalization_error'] < 1e-12


def test_york_pair():
    block = REPORT['york_pair']
    assert block['canonical'] is True
    assert block['T_Y_V_bracket'] == 1.0


def test_dof_count_for_doublet():
    block = REPORT['degree_of_freedom_counts']['N2']
    assert block['remaining_local_configuration_dof'] == 5
    assert block['formula'] == '2N + 1'
    assert block['global_clock_pair_after_T_equals_t_gauge'] == 0
