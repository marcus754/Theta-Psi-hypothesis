//! Решатели получают ядро извне и не содержат собственных физических формул.
use super::{
    Result,
    model::{Capability, Model},
};
use std::collections::BTreeMap;
#[derive(Clone, Debug, Default)]
pub struct CalculationRequest {
    pub parameters: BTreeMap<String, f64>,
    pub initial_conditions: BTreeMap<String, String>,
    pub boundary_conditions: BTreeMap<String, String>,
    pub units: String,
}
#[derive(Clone, Debug)]
pub struct Measurement {
    pub name: String,
    pub value: f64,
    pub unit: String,
    pub uncertainty: Option<f64>,
}
#[derive(Clone, Debug, Default)]
pub struct CalculationResult {
    pub measurements: Vec<Measurement>,
    pub diagnostics: Vec<String>,
    pub artifacts: Vec<String>,
}
impl CalculationResult {
    pub fn validate(&self) -> Result<()> {
        if self.measurements.iter().any(|m| {
            !m.value.is_finite() || m.uncertainty.is_some_and(|x| !x.is_finite() || x < 0.)
        }) {
            return Err("Некорректное измерение или оценка погрешности".into());
        }
        Ok(())
    }
}
pub trait Solver: Send + Sync {
    fn id(&self) -> &'static str;
    fn provides(&self) -> Capability;
    fn requires(&self) -> Vec<Capability>;
    fn solve(&self, model: &dyn Model, request: &CalculationRequest) -> Result<CalculationResult>;
}
#[derive(Default)]
pub struct SolverRegistry {
    solvers: Vec<Box<dyn Solver>>,
}
impl SolverRegistry {
    pub fn register(&mut self, solver: Box<dyn Solver>) -> Result<()> {
        if self
            .solvers
            .iter()
            .any(|s| s.id() == solver.id() || s.provides() == solver.provides())
        {
            return Err("Решатель с таким именем или назначением уже зарегистрирован".into());
        }
        self.solvers.push(solver);
        Ok(())
    }
    pub fn supports(&self, capability: Capability, model: &dyn Model) -> bool {
        let info = model.info();
        self.solvers.iter().any(|s| {
            s.provides() == capability && s.requires().iter().all(|r| info.capabilities.contains(r))
        })
    }
    pub fn solve(
        &self,
        capability: Capability,
        model: &dyn Model,
        request: &CalculationRequest,
    ) -> Result<CalculationResult> {
        let solver = self
            .solvers
            .iter()
            .find(|s| s.provides() == capability)
            .ok_or_else(|| format!("Не подключён решатель: {}", capability.name()))?;
        let info = model.info();
        for required in solver.requires() {
            if !info.capabilities.contains(&required) {
                return Err(format!("Ядро не поддерживает: {}", required.name()));
            }
        }
        if !request.parameters.values().all(|v| v.is_finite()) {
            return Err("Неконечный параметр расчёта".into());
        }
        let result = solver.solve(model, request)?;
        result.validate()?;
        Ok(result)
    }
}
