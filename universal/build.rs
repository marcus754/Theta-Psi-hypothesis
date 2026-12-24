mod build_rules;

use std::{env, fs, path::PathBuf};

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Каталог приложения"));
    let sources =
        build_rules::collect(&root).unwrap_or_else(|e| panic!("Проверка исходников: {e}"));
    // Наблюдаем и каталоги: добавление нового файла также должно запускать проверку.
    for directory in &sources.directories {
        println!("cargo:rerun-if-changed={}", directory.display());
    }
    for file in &sources.files {
        println!("cargo:rerun-if-changed={}", file.display());
    }
    build_rules::validate(&sources.files)
        .unwrap_or_else(|e| panic!("Превышен лимит исходного файла:\n{e}"));
    // Все исходники учитываются автоматически. Идентификатор не криптографический.
    let mut files = sources.files;
    files.extend([root.join("Cargo.toml"), root.join("Cargo.lock")]);
    files.sort();
    let mut hash = 0xcbf29ce484222325_u64;
    for file in files {
        println!("cargo:rerun-if-changed={}", file.display());
        let relative = file
            .strip_prefix(&root)
            .expect("Путь внутри приложения")
            .to_string_lossy();
        for byte in relative
            .bytes()
            .chain(fs::read(&file).expect("Исходный файл").into_iter())
        {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    println!("cargo:rustc-env=THETA_SOURCE_ID={hash:016x}");
}
