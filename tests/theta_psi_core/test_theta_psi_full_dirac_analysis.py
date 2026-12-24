import json
from pathlib import Path

REPORT = json.loads((Path(__file__).parents[2] / 'results' / 'theta_psi_core' / 'theta_psi_full_dirac_report.json').read_text())


def test_global_status():
    assert REPORT['all_checks_passed'] is True


def test_theta_lambda_block():
    assert REPORT['theta_lambda']['shape'] == [40, 40]
    assert REPORT['theta_lambda']['rank'] == 40
    assert REPORT['theta_lambda']['determinant'] == '1'


def test_clock_constraint_block():
    assert REPORT['clock_auxiliary']['shape'] == [16, 16]
    assert REPORT['clock_auxiliary']['determinant'] == 'm00**2'
    assert REPORT['clock_auxiliary']['regular_rank'] == 16
    assert REPORT['clock_auxiliary']['singular_rank_generic'] == 14


def test_degree_one_branching():
    assert REPORT['degree_one_legendre']['regular_if_spatial_gradient_nonzero']
    assert REPORT['degree_one_legendre']['singular_on_adapted_branch']


def test_dof_formula():
    assert REPORT['dof_counts']['N1'] == 4
    assert REPORT['dof_counts']['N2'] == 6
    assert REPORT['dof_counts']['formula'] == '2 + 2N'


def test_random_stress():
    assert REPORT['randomized']['all_regular_passed']
    assert REPORT['randomized']['all_singular_passed']
