//! Проверка размеров собственных исходников; используется сборкой и отдельными тестами.
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MAX_LINES: usize = 500;

#[derive(Debug, Default)]
pub struct Sources {
    pub files: Vec<PathBuf>,
    pub directories: Vec<PathBuf>,
}

/// Служебные и сторонние каталоги не являются исходниками приложения.
fn excluded(name: &std::ffi::OsStr) -> bool {
    matches!(
        name.to_str(),
        Some("target" | ".git" | ".idea" | ".vscode" | "node_modules" | "vendor")
    )
}

pub fn collect(root: &Path) -> Result<Sources, String> {
    fn visit(dir: &Path, result: &mut Sources) -> Result<(), String> {
        result.directories.push(dir.to_path_buf());
        let entries = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| e.to_string())?;
            if excluded(&entry.file_name()) {
                continue;
            }
            let path = entry.path();
            let kind = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            if kind.is_symlink() {
                return Err(format!(
                    "Символическая ссылка в дереве исходников не проверяется: {}",
                    path.display()
                ));
            }
            if kind.is_dir() {
                visit(&path, result)?;
            } else if matches!(
                path.extension().and_then(|s| s.to_str()),
                Some("rs" | "wgsl")
            ) {
                result.files.push(path);
            }
        }
        Ok(())
    }
    let mut result = Sources::default();
    visit(root, &mut result)?;
    result.files.sort();
    result.directories.sort();
    Ok(result)
}

/// Считаются все физические строки: код, комментарии, пустые строки.
/// Завершающий перевод строки не создаёт дополнительной строки.
pub fn check_text(path: &Path, text: &str) -> Result<(), String> {
    let count = text.lines().count();
    if count > MAX_LINES {
        Err(format!(
            "{}: {count} строк; допускается не более {MAX_LINES}. Разделите файл по назначению.",
            path.display()
        ))
    } else {
        Ok(())
    }
}

pub fn validate(files: &[PathBuf]) -> Result<(), String> {
    let mut errors = Vec::new();
    for path in files {
        match fs::read_to_string(path) {
            Ok(text) => {
                if let Err(error) = check_text(path, &text) {
                    errors.push(error)
                }
            }
            Err(error) => errors.push(format!("Не удалось прочитать {}: {error}", path.display())),
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("\n"))
    }
}
