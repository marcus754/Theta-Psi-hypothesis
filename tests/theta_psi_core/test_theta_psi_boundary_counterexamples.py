import json
import math
from pathlib import Path

import numpy as np

import theta_psi_boundary_counterexamples as analysis


def test_lorentz_reflection_survives():
    r = analysis.analyze_lorentz_reflection(100)
    assert r['wrong_signature'] == 0
    assert r['max_inverse_error'] < 1e-9


def test_theta_decomposition_is_not_unique_from_g_alone():
    r = analysis.analyze_decomposition_nonuniqueness(20)
    assert r['minimum_theta_eigenvalue'] > 0
    assert r['endpoint_theta_separation'] > 1.0
    assert r['max_reconstruction_error'] < 1e-12


def test_global_complex_structure_needs_extra_condition():
    r = analysis.analyze_complex_structure()
    assert r['minimal_active_block']['error'] < 1e-12
    assert r['global_universality']['counterexample_error_for_single_frequency'] > 0.1


def test_reducible_sectors_can_be_birefringent():
    r = analysis.analyze_common_cone()
    assert r['birefringence_present']
    assert abs(r['eta_null_value']) < 1e-12
    assert abs(r['second_symbol_value_on_eta_null_covector']) > 1e-3


def test_clock_hessian_only_vanishes_on_aligned_background():
    r = analysis.analyze_clock_hessian()
    assert r['hessian_at_v2_s1'] > 0
    assert abs(r['hessian_at_aligned_s0']) < 1e-12


def test_parent_constraint_is_velocity_dependent():
    r = analysis.analyze_parent_constraint_velocity_dependence()
    assert abs(r['numeric_nonzero_example']) > 1e-3


def test_born_rule_not_forced_without_degree_two_and_common_hazard():
    r = analysis.analyze_born_rule()
    assert not np.allclose(r['born_p2'], r['alternative_p4'])
    assert not np.allclose(r['born_p2'], r['channel_dependent_hazard_outcome'])


def test_finite_gradient_energy_does_not_give_uniform_theta_bound():
    r = analysis.analyze_finite_energy_positivity()
    seq = r['sequence']
    assert seq[-1]['gradient_energy_scaling'] < seq[0]['gradient_energy_scaling']
    assert seq[-1]['theta_min'] < seq[0]['theta_min']


def test_zero_clock_current_is_singular():
    r = analysis.analyze_clock_zero_branch()
    assert r['sequence'][-1]['u_defined'] is False


def test_full_report_writes():
    report = analysis.run_all()
    assert 'attacks' in report
    assert len(report['attacks']) >= 10
