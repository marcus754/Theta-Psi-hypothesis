use universal::bvp_solver::{BvpSolver, FieldParameters};

#[test]
fn test_bvp_profile_regularity() {
    let solver = BvpSolver::new(FieldParameters::default());
    let profile = solver.solve_for_mass(1.0);

    assert!(profile.total_mass > 0.0 && !profile.total_mass.is_nan());
    assert!(profile.n_peak > 1.0 && !profile.n_peak.is_nan());
    assert!(profile.r_core > 0.0);

    // Проверка регулярности в центре
    let (n0, dn0, rho0) = profile.sample_optics(0.0);
    assert!(!n0.is_nan() && n0 > 1.0);
    assert_eq!(dn0, 0.0);
    assert!(!rho0.is_nan() && rho0 > 0.0);

    // Проверка спада плотности на больших расстояниях
    let (n_inf, dn_inf, rho_inf) = profile.sample_optics(25.0);
    assert!(!n_inf.is_nan() && n_inf < 1.2);
    assert!(!dn_inf.is_nan());
    assert!(rho_inf < 1e-4);
}
