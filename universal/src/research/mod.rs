//! Исследовательское ядро. Оно не зависит от прежней оптики и визуализации.
pub mod experiment;
pub mod model;
pub mod report;
pub mod solver;

pub type Result<T> = std::result::Result<T, String>;
