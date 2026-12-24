use std::collections::BTreeMap;
use universal::research::{Result, experiment::*, model::*, report::*, solver::*};

struct TestModel(f64);
impl Model for TestModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "test-only".into(),
            revision: "1".into(),
            parameters: BTreeMap::from([("input".into(), self.0)]),
            capabilities: vec![Capability::LocalAction],
        }
    }
    fn fields(&self) -> Vec<FieldInfo> {
        vec![FieldInfo {
            name: "test".into(),
            components: 1,
            unit: "test".into(),
        }]
    }
    fn evaluate(&self, s: &LocalState) -> Result<LocalEvaluation> {
        s.validate(1)?;
        Ok(LocalEvaluation {
            lagrangian_density: self.0,
            energy_density: None,
            charges: BTreeMap::new(),
        })
    }
}
struct TestSolver;
impl Solver for TestSolver {
    fn id(&self) -> &'static str {
        "test-solver"
    }
    fn provides(&self) -> Capability {
        Capability::HomogeneousEvolution
    }
    fn requires(&self) -> Vec<Capability> {
        vec![Capability::LocalAction]
    }
    fn solve(&self, model: &dyn Model, _: &CalculationRequest) -> Result<CalculationResult> {
        let v = model.evaluate(&LocalState {
            values: vec![0.],
            first_derivatives: vec![[0.; 4]],
        })?;
        Ok(CalculationResult {
            measurements: vec![Measurement {
                name: "test-only".into(),
                value: v.lagrangian_density,
                unit: "test".into(),
                uncertainty: None,
            }],
            ..Default::default()
        })
    }
}
struct TestExperiment;
impl Experiment for TestExperiment {
    fn id(&self) -> &'static str {
        "test"
    }
    fn description(&self) -> &'static str {
        "Проверка передачи зависимостей, без физики"
    }
    fn requirements(&self) -> Vec<Capability> {
        vec![Capability::HomogeneousEvolution]
    }
    fn implemented(&self) -> bool {
        true
    }
    fn run(&self, c: &Context<'_>, r: &CalculationRequest) -> Result<CalculationResult> {
        c.solvers
            .solve(Capability::HomogeneousEvolution, c.model, r)
    }
}
#[test]
fn planned_modules_never_claim_success() {
    let model = PendingModel;
    let solvers = SolverRegistry::default();
    let c = Context {
        model: &model,
        solvers: &solvers,
    };
    let items = catalog();
    assert_eq!(items.len(), 9);
    let mut names = std::collections::BTreeSet::new();
    for e in items {
        assert!(names.insert(e.id()));
        let report = run(e.as_ref(), &c, &CalculationRequest::default());
        assert_eq!(report.status, Status::Unsupported);
        assert!(report.result.measurements.is_empty());
        assert!(!report.messages.is_empty());
    }
}
#[test]
fn same_module_recalculates_after_model_change() {
    let mut solvers = SolverRegistry::default();
    solvers.register(Box::new(TestSolver)).unwrap();
    for input in [2., 7.] {
        let model = TestModel(input);
        let c = Context {
            model: &model,
            solvers: &solvers,
        };
        let report = run(&TestExperiment, &c, &CalculationRequest::default());
        assert_eq!(report.status, Status::Computed);
        assert_eq!(report.result.measurements[0].value, input);
        assert_eq!(report.model.parameters["input"], input);
    }
}
#[test]
fn solver_rejects_incompatible_core() {
    let mut solvers = SolverRegistry::default();
    solvers.register(Box::new(TestSolver)).unwrap();
    assert!(!solvers.supports(Capability::HomogeneousEvolution, &PendingModel));
    assert!(
        solvers
            .solve(
                Capability::HomogeneousEvolution,
                &PendingModel,
                &CalculationRequest::default()
            )
            .is_err()
    );
}
#[test]
fn duplicate_solvers_are_rejected() {
    let mut solvers = SolverRegistry::default();
    solvers.register(Box::new(TestSolver)).unwrap();
    assert!(solvers.register(Box::new(TestSolver)).is_err());
}
#[test]
fn invalid_inputs_and_measurements_are_rejected() {
    assert!(
        LocalState {
            values: vec![],
            first_derivatives: vec![]
        }
        .validate(1)
        .is_err()
    );
    assert!(
        LocalState {
            values: vec![f64::NAN],
            first_derivatives: vec![[0.; 4]]
        }
        .validate(1)
        .is_err()
    );
    let invalid = CalculationResult {
        measurements: vec![Measurement {
            name: "bad".into(),
            value: f64::INFINITY,
            unit: String::new(),
            uncertainty: None,
        }],
        ..Default::default()
    };
    assert!(invalid.validate().is_err());
    let mut request = CalculationRequest::default();
    request.parameters.insert("bad".into(), f64::NAN);
    let registry = SolverRegistry::default();
    let c = Context {
        model: &PendingModel,
        solvers: &registry,
    };
    assert_eq!(run(&TestExperiment, &c, &request).status, Status::Error);
}
#[test]
fn json_escapes_text() {
    assert_eq!(quote("а\n\"\\\u{1}"), "\"а\\n\\\"\\\\\\u0001\"");
}
