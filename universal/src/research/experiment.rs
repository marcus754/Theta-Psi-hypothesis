//! Постановки задают условия и измерения, не ожидаемый физический результат.
use super::{
    Result,
    model::{Capability, Model},
    solver::{CalculationRequest, CalculationResult, SolverRegistry},
};
pub struct Context<'a> {
    pub model: &'a dyn Model,
    pub solvers: &'a SolverRegistry,
}
pub trait Experiment: Send + Sync {
    fn id(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn requirements(&self) -> Vec<Capability>;
    fn implemented(&self) -> bool;
    fn run(&self, context: &Context<'_>, request: &CalculationRequest)
    -> Result<CalculationResult>;
}
struct PlannedExperiment {
    id: &'static str,
    description: &'static str,
    needs: Vec<Capability>,
}
impl Experiment for PlannedExperiment {
    fn id(&self) -> &'static str {
        self.id
    }
    fn description(&self) -> &'static str {
        self.description
    }
    fn requirements(&self) -> Vec<Capability> {
        self.needs.clone()
    }
    fn implemented(&self) -> bool {
        false
    }
    fn run(&self, _: &Context<'_>, _: &CalculationRequest) -> Result<CalculationResult> {
        Err("Вычислительная реализация постановки ещё не подключена".into())
    }
}
pub fn catalog() -> Vec<Box<dyn Experiment>> {
    use Capability::*;
    let definitions = [
        (
            "propagation",
            "Свободное распространение и отклик на источник",
            vec![LinearResponse, ProbePropagation],
        ),
        (
            "homogeneous",
            "Однородные процессы и сохраняющиеся величины",
            vec![HomogeneousEvolution],
        ),
        (
            "spherical_source",
            "Сферический источник и выход сигнала",
            vec![StationarySource, ProbePropagation],
        ),
        (
            "compression",
            "Сжатие источника",
            vec![FieldEvolution, ProbePropagation],
        ),
        (
            "clocks",
            "Внутренние часы",
            vec![InternalMeasurement, FieldEvolution],
        ),
        (
            "interference",
            "Интерференционный опыт",
            vec![InternalMeasurement, ProbePropagation],
        ),
        (
            "rotation",
            "Источник с угловым моментом",
            vec![FieldEvolution, ProbePropagation],
        ),
        (
            "relaxation",
            "Изменение источника и унос энергии",
            vec![FieldEvolution],
        ),
        (
            "stability",
            "Возмущения связанного состояния",
            vec![StationarySource, Stability],
        ),
    ];
    definitions
        .into_iter()
        .map(|(id, description, needs)| {
            Box::new(PlannedExperiment {
                id,
                description,
                needs,
            }) as Box<dyn Experiment>
        })
        .collect()
}
