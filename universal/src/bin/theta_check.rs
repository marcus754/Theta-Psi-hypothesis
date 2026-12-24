use std::{env, fs::OpenOptions, io::Write, process::ExitCode};
use universal::research::{
    experiment::{Context, catalog},
    model::PendingModel,
    report::{Status, quote, run},
    solver::{CalculationRequest, SolverRegistry},
};
fn execute() -> Result<u8, String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let experiments = catalog();
    if args.is_empty() || args == ["--help"] {
        println!(
            "Архитектура проверок Θ–Ψ. Физическое ядро ещё не подключено.\n\
            --list                         список постановок\n\
            --run ИМЯ|all [--output ФАЙЛ]  отчёт о готовности\n\
            Коды: 0 — выполнено, 1 — ошибка расчёта, 2 — не реализовано, 3 — ошибка запуска.\n\
            Существующий файл отчёта не перезаписывается."
        );
        return Ok(0);
    }
    if args == ["--list"] {
        for experiment in experiments {
            println!(
                "{} — {} [не реализовано]",
                experiment.id(),
                experiment.description()
            );
        }
        return Ok(0);
    }
    if !(args.len() == 2 || args.len() == 4)
        || args[0] != "--run"
        || (args.len() == 4 && args[2] != "--output")
    {
        return Err("Неизвестные аргументы; используйте --help".into());
    }
    let selected: Vec<_> = experiments
        .iter()
        .filter(|e| args[1] == "all" || e.id() == args[1])
        .collect();
    if selected.is_empty() {
        return Err(format!("Неизвестная постановка: {}", args[1]));
    }
    let model = PendingModel;
    let solvers = SolverRegistry::default();
    let context = Context {
        model: &model,
        solvers: &solvers,
    };
    let request = CalculationRequest::default();
    let reports: Vec<_> = selected
        .iter()
        .map(|e| run(e.as_ref(), &context, &request))
        .collect();
    let output = format!(
        "{{\"application\":{},\"reports\":[{}]}}\n",
        quote("Θ–Ψ"),
        reports
            .iter()
            .map(|r| r.json())
            .collect::<Vec<_>>()
            .join(",")
    );
    if args.len() == 4 {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[3])
            .map_err(|e| format!("Не удалось создать отчёт: {e}"))?;
        file.write_all(output.as_bytes())
            .map_err(|e| format!("Не удалось записать отчёт: {e}"))?;
    } else {
        print!("{output}");
    }
    Ok(if reports.iter().any(|r| r.status == Status::Error) {
        1
    } else if reports.iter().any(|r| r.status == Status::Unsupported) {
        2
    } else {
        0
    })
}
fn main() -> ExitCode {
    match execute() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(3)
        }
    }
}
