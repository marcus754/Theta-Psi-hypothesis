use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use universal::dynamics::OrbitSimulation;
use universal::gpu_engine::run_gpu_app;
use universal::optics::Camera;
use universal::physics::ThetaPsiMedium;
use universal::vec3::Vec3;
use universal::viewer::InteractiveViewer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("gpu");

    println!("============================================================");
    println!(" UNIVERSAL: Высокопроизводительный движок симуляции Theta-Psi");
    println!(" Бэкенд: GPU Vulkan / WebGPU (WGSL Raymarching в реальном времени)");
    println!("============================================================\n");

    match mode {
        "gpu" => {
            println!("============================================================");
            println!(" THETA-PSI: Научный анализатор рефракционной гравитации");
            println!(" THETA-PSI: Refractive Gravity Scientific Simulator");
            println!("============================================================");
            println!(" Управление / Controls:");
            println!("   [0]                   - Астрофизический телескоп / Astrophysical Telescope (JWST/EHT)");
            println!("   [1]                   - Деформация метрической сетки / Metric Grid Lensing");
            println!("   [2]                   - Карта задержки времени Шапиро / Shapiro Time Delay (Inferno)");
            println!("   [3]                   - Карта угла отклонения / Deflection Angle Map (Turbo)");
            println!("   [TAB]                 - Переключение режимов / Cycle modes (0 -> 1 -> 2 -> 3)");
            println!("   [L]                   - Переключение языка интерфейса / Switch language (RU / EN)");
            println!("   [ЛКМ + Мышь / Drag]   - Вращение орбиты / Orbit Camera");
            println!("   [Колесо / W/S / Up/Dn]- Оптический зум телескопа (FOV) / Optical Telescope Zoom");
            println!("   [ [ / ] ] / PgUp/Dn   - Дистанция камеры R (2.5 - 2000 M) / Camera Distance");
            println!("   [+/-]                 - Масса объекта M / Object Mass");
            println!("   [ESC]                 - Выход / Exit\n");
            run_gpu_app();
        }
        "cpu_gui" => {
            println!("Запуск CPU 2D симулятора орбит (Minifb)...");
            let mut viewer = InteractiveViewer::new().expect("Не удалось инициализировать окно");
            viewer.run();
        }
        "raytrace" => run_raytrace_benchmark(),
        "orbit" => run_orbit_benchmark(),
        "bench" => {
            run_orbit_benchmark();
            println!();
            run_raytrace_benchmark();
        }
        _ => {
            println!("Доступные режимы: gpu (по умолчанию), cpu_gui, raytrace, orbit, bench");
        }
    }
}

fn run_orbit_benchmark() {
    println!("[1/2] Запуск динамического симулятора орбит (a = grad ln n)...");
    let start = Instant::now();

    let medium = ThetaPsiMedium::new(1.0, 0.0);

    let initial_r = 10.0;
    let initial_pos = Vec3::new(initial_r, 0.0, 0.0);
    let v_circ = (medium.mass / initial_r).sqrt();
    let initial_vel = Vec3::new(0.0, v_circ * 1.15, 0.0);

    let mut sim = OrbitSimulation::new(medium, initial_pos, initial_vel);

    let orbits_to_measure = 5;
    let dt = 0.005;
    let precessions = sim.measure_perihelion_precession(orbits_to_measure, dt);

    let elapsed = start.elapsed();
    println!("  -> Измерено витков: {}", precessions.len());
    for (i, p) in precessions.iter().enumerate() {
        let arcsec_equiv = p.to_degrees() * 3600.0;
        println!("     Виток #{}: смещение перицентра = {:.6} рад ({:.2} угл. сек)", i + 1, p, arcsec_equiv);
    }
    println!("  -> Время расчета орбиты: {:.3} мс", elapsed.as_secs_f64() * 1000.0);
}

fn run_raytrace_benchmark() {
    println!("[2/2] Запуск многопоточной трассировки лучей CPU (Rayon parallel)...");
    let start = Instant::now();

    let width = 800;
    let height = 600;
    let medium = ThetaPsiMedium::new(1.0, 2.0);

    let camera_pos = Vec3::new(0.0, 5.0, -20.0);
    let target = Vec3::ZERO;
    let camera = Camera::new(width, height, camera_pos, target, 45.0);

    let max_steps = 1500;
    let step_size = 0.04;

    println!("  -> Разрешение кадра: {}x{} ({} лучей)", width, height, width * height);
    println!("  -> Потоки CPU: {}", rayon::current_num_threads());

    let pixels = camera.render(&medium, max_steps, step_size);
    let elapsed = start.elapsed();

    println!("  -> Время рендеринга кадра: {:.3} с ({:.1} FPS эквивалент)", 
             elapsed.as_secs_f64(), 1.0 / elapsed.as_secs_f64());

    let filename = "render_compact_object.ppm";
    let file = File::create(filename).expect("Не удалось создать файл PPM");
    let mut writer = BufWriter::new(file);

    writeln!(writer, "P6").unwrap();
    writeln!(writer, "{} {}", width, height).unwrap();
    writeln!(writer, "255").unwrap();

    for pixel in pixels {
        writer.write_all(&[pixel.r, pixel.g, pixel.b]).unwrap();
    }
    writer.flush().unwrap();

    println!("  -> Кадр успешно сохранен в: {}", filename);
}
