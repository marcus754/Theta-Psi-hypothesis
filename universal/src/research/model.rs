//! Договор ядра. Конкретное действие и его производные здесь не задаются.
use super::Result;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability {
    LocalAction,
    LinearResponse,
    HomogeneousEvolution,
    StationarySource,
    FieldEvolution,
    ProbePropagation,
    Stability,
    InternalMeasurement,
}
impl Capability {
    pub fn name(self) -> &'static str {
        match self {
            Self::LocalAction => "локальное действие",
            Self::LinearResponse => "линейный отклик",
            Self::HomogeneousEvolution => "однородная эволюция",
            Self::StationarySource => "стационарный источник",
            Self::FieldEvolution => "эволюция полей",
            Self::ProbePropagation => "пробный сигнал",
            Self::Stability => "устойчивость",
            Self::InternalMeasurement => "внутреннее измерение",
        }
    }
}
#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub id: String,
    pub revision: String,
    pub parameters: BTreeMap<String, f64>,
    pub capabilities: Vec<Capability>,
}
#[derive(Clone, Debug)]
pub struct FieldInfo {
    pub name: String,
    pub components: usize,
    pub unit: String,
}
#[derive(Clone, Debug)]
pub struct LocalState {
    pub values: Vec<f64>,
    /// Для каждой компоненты: t,x,y,z в объявленной нормировке.
    pub first_derivatives: Vec<[f64; 4]>,
}
impl LocalState {
    pub fn validate(&self, components: usize) -> Result<()> {
        if self.values.len() != components || self.first_derivatives.len() != components {
            return Err("Размер состояния не соответствует описанию полей".into());
        }
        if !self
            .values
            .iter()
            .chain(self.first_derivatives.iter().flatten())
            .all(|x| x.is_finite())
        {
            return Err("Состояние содержит неконечные числа".into());
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct LocalEvaluation {
    pub lagrangian_density: f64,
    /// None означает, что величина не вычислена, в отличие от нуля.
    pub energy_density: Option<f64>,
    pub charges: BTreeMap<String, f64>,
}
pub trait Model: Send + Sync {
    fn info(&self) -> ModelInfo;
    fn fields(&self) -> Vec<FieldInfo>;
    fn evaluate(&self, state: &LocalState) -> Result<LocalEvaluation>;
}
pub struct PendingModel;
impl Model for PendingModel {
    fn info(&self) -> ModelInfo {
        ModelInfo {
            id: "theta-psi-pending".into(),
            revision: "architecture-1".into(),
            parameters: BTreeMap::new(),
            capabilities: vec![],
        }
    }
    fn fields(&self) -> Vec<FieldInfo> {
        vec![]
    }
    fn evaluate(&self, _: &LocalState) -> Result<LocalEvaluation> {
        Err("Определение действия ещё не подключено".into())
    }
}
