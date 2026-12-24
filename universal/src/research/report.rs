use super::{
    experiment::{Context, Experiment},
    model::ModelInfo,
    solver::{CalculationRequest, CalculationResult},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Computed,
    Unsupported,
    Error,
}
impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Self::Computed => "computed",
            Self::Unsupported => "unsupported",
            Self::Error => "error",
        }
    }
}
#[derive(Clone, Debug)]
pub struct RunReport {
    pub experiment: String,
    pub model: ModelInfo,
    pub request: CalculationRequest,
    pub status: Status,
    pub messages: Vec<String>,
    pub result: CalculationResult,
}
pub fn run(
    experiment: &dyn Experiment,
    context: &Context<'_>,
    request: &CalculationRequest,
) -> RunReport {
    let mut report = RunReport {
        experiment: experiment.id().into(),
        model: context.model.info(),
        request: request.clone(),
        status: Status::Unsupported,
        messages: vec![],
        result: CalculationResult::default(),
    };
    if !request
        .parameters
        .values()
        .chain(report.model.parameters.values())
        .all(|x| x.is_finite())
    {
        report.status = Status::Error;
        report.messages.push("Неконечные параметры".into());
        return report;
    }
    if !experiment.implemented() {
        report
            .messages
            .push("Реализация постановки ещё не подключена".into());
    }
    for requirement in experiment.requirements() {
        if !context.solvers.supports(requirement, context.model) {
            report
                .messages
                .push(format!("Недоступен расчёт: {}", requirement.name()));
        }
    }
    if !report.messages.is_empty() {
        return report;
    }
    match experiment.run(context, request).and_then(|r| {
        r.validate()?;
        Ok(r)
    }) {
        Ok(result) => {
            report.status = Status::Computed;
            report.result = result;
        }
        Err(error) => {
            report.status = Status::Error;
            report.messages.push(error);
        }
    }
    report
}
pub fn quote(text: &str) -> String {
    let mut result = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            c if c < ' ' => result.push_str(&format!("\\u{:04x}", c as u32)),
            c => result.push(c),
        }
    }
    result.push('"');
    result
}
fn strings(items: &[String]) -> String {
    format!(
        "[{}]",
        items.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",")
    )
}
fn numbers(items: &std::collections::BTreeMap<String, f64>) -> String {
    format!(
        "{{{}}}",
        items
            .iter()
            .map(|(k, v)| format!(
                "{}:{}",
                quote(k),
                if v.is_finite() {
                    v.to_string()
                } else {
                    "null".into()
                }
            ))
            .collect::<Vec<_>>()
            .join(",")
    )
}
fn texts(items: &std::collections::BTreeMap<String, String>) -> String {
    format!(
        "{{{}}}",
        items
            .iter()
            .map(|(k, v)| format!("{}:{}", quote(k), quote(v)))
            .collect::<Vec<_>>()
            .join(",")
    )
}
impl RunReport {
    pub fn json(&self) -> String {
        let measurements = self
            .result
            .measurements
            .iter()
            .map(|m| {
                format!(
                    "{{\"name\":{},\"value\":{},\"unit\":{},\"uncertainty\":{}}}",
                    quote(&m.name),
                    m.value,
                    quote(&m.unit),
                    m.uncertainty.map_or("null".into(), |v| v.to_string())
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{\"schema\":1,\"source_id\":{},\"experiment\":{},\"status\":{},",
                "\"model\":{{\"id\":{},\"revision\":{},\"parameters\":{}}},",
                "\"request\":{{\"parameters\":{},\"initial_conditions\":{},\"boundary_conditions\":{},\"units\":{}}},",
                "\"messages\":{},\"measurements\":[{}],\"diagnostics\":{},\"artifacts\":{}}}"
            ),
            quote(env!("THETA_SOURCE_ID")),
            quote(&self.experiment),
            quote(self.status.name()),
            quote(&self.model.id),
            quote(&self.model.revision),
            numbers(&self.model.parameters),
            numbers(&self.request.parameters),
            texts(&self.request.initial_conditions),
            texts(&self.request.boundary_conditions),
            quote(&self.request.units),
            strings(&self.messages),
            measurements,
            strings(&self.result.diagnostics),
            strings(&self.result.artifacts)
        )
    }
}
