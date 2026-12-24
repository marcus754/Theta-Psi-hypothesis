use crate::bvp_solver::{BvpSolver, FieldParameters, SolvedFieldProfile};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use std::time::Instant;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct Uniforms {
    camera_pos: [f32; 4],
    camera_target: [f32; 4],
    resolution: [f32; 2],
    cursor_pos: [f32; 2],
    time: f32,
    mass: f32,
    r_max_table: f32,
    num_samples: u32,
    view_mode: f32, // 0: Телескоп, 1: Сетка, 2: Шапиро, 3: Отклонение
    fov: f32,
    lang: f32, // 0.0: RU, 1.0: EN
    pad1: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct GpuProfileSample {
    n: f32,
    dn_dr: f32,
    rho: f32,
    _pad: f32,
}

const TABLE_SIZE: usize = 512;
const R_MAX: f64 = 30.0;

struct GpuState {
    window: Arc<Window>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    render_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    table_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    uniforms: Uniforms,
    bvp_solver: BvpSolver,
    solved_profile: SolvedFieldProfile,
    start_time: Instant,
    fps_last_time: Instant,
    fps_counter: u32,

    // Камера и инспектор
    cam_dist: f32,
    cam_yaw: f32,
    cam_pitch: f32,
    is_dragging: bool,
    last_mouse: (f64, f64),
}

mod application;
mod initialization;
pub use application::{App, run_gpu_app};

impl GpuState {
    fn build_table_data(profile: &SolvedFieldProfile) -> Vec<GpuProfileSample> {
        let mut samples = Vec::with_capacity(TABLE_SIZE);
        for i in 0..TABLE_SIZE {
            let r = (i as f64) * R_MAX / ((TABLE_SIZE - 1) as f64);
            let (n, dn_dr, rho) = profile.sample_optics(r);
            samples.push(GpuProfileSample {
                n: n as f32,
                dn_dr: dn_dr as f32,
                rho: rho as f32,
                _pad: 0.0,
            });
        }
        samples
    }

    pub fn print_mode_legend(mode: u32, is_ru: bool) {
        println!("\n============================================================");
        if is_ru {
            match mode {
                0 => {
                    println!(" [РЕЖИМ 0] АСТРОФИЗИЧЕСКИЙ ТЕЛЕСКОП (JWST / EHT observation)");
                    println!(
                        " Физика: Прямой снимок точечных звезд в глубоком космосе (чистая эмуляция Ферма)"
                    );
                    println!(" Легенда:");
                    println!("   - Изображения звезд расщепляются на дуги и кратные точки");
                    println!(
                        "   - Фотонные кольца: возникают строго от линзирования фоновых звезд"
                    );
                    println!("   - Черный центр: Тень за счет замедления времени I ~ 1/n^4");
                }
                1 => {
                    println!(" [РЕЖИМ 1] ДЕФОРМАЦИЯ МЕТРИЧЕСКОЙ СЕТКИ ПРОСТРАНСТВА");
                    println!(" Физика: Трассировка лучей к ортогональной сетке бесконечности.");
                    println!(" Легенда:");
                    println!("   - Красная линия: Экваториальная плоскость (y = 0)");
                    println!("   - Зеленая линия: Нулевой меридиан (x = 0, z > 0)");
                    println!("   - Белая сетка: Шаг координат Δθ = Δφ = 15°");
                    println!("   - Черный центр: Тень компактного тела");
                }
                2 => {
                    println!(" [РЕЖИМ 2] КАРТА ЗАДЕРЖКИ ВРЕМЕНИ ШАПИРО (Delta tau)");
                    println!(
                        " Физика: Интеграл замедления времени вдоль луча Δτ = ∫ (n(r) - 1) dλ"
                    );
                    println!(" Палитра INFERNO + Топографические изохроны:");
                    println!("   - Черный/Тёмно-фиолетовый: Фоновое невозмущенное время (Δτ ≈ 0)");
                    println!(
                        "   - Рубиновый/Оранжевый: Умеренное замедление времени (слабое поле)"
                    );
                    println!("   - Ярко-золотой/Белый: Экстремальная потенциальная воронка ядра");
                    println!(
                        "   - Белые ступени: Высококонтрастные изохроны равного времени (Δτ = const)"
                    );
                }
                3 => {
                    println!(" [РЕЖИМ 3] КАРТА УГЛА ГРАВИТАЦИОННОГО ОТКЛОНЕНИЯ ЛУЧА (Delta theta)");
                    println!(" Физика: Угол поворота волнового вектора Δθ = arccos(p_нач · p_кон)");
                    println!(" Палитра TURBO (шкала от 0° до 90°+):");
                    println!("   - Синий: Прямолинейный луч (Δθ ≈ 0°)");
                    println!("   - Зеленый/Желтый: Угол отклонения от 10° до 45°");
                    println!("   - Красный/Бордовый: Экстремальное отклонение (до 90° и выше)");
                    println!("   - Белые кольца: Изолинии равного угла отклонения");
                }
                _ => {}
            }
            println!(" [L] - Переключить язык интерфейса (RU / EN)");
            println!(" Инспектор: Наведите мышь — точный прицельный параметр b и α в заголовке");
        } else {
            match mode {
                0 => {
                    println!(" [MODE 0] ASTROPHYSICAL TELESCOPE (JWST / EHT Observation)");
                    println!(
                        " Physics: Direct raymarching of background point stars (Fermat principle)"
                    );
                    println!(" Legend:");
                    println!(
                        "   - Star images are split into gravitational arcs and multiple images"
                    );
                    println!("   - Photon rings: Formed strictly by lensed background stars");
                    println!(
                        "   - Black core: Shadow formed via pure Liouville redshift I ~ 1/n^4"
                    );
                }
                1 => {
                    println!(" [MODE 1] METRIC GRID LENSING (Coordinate Space Deformation)");
                    println!(
                        " Physics: Tracing geodesics to asymptotic celestial coordinate grid."
                    );
                    println!(" Legend:");
                    println!("   - Red line: Equatorial plane (y = 0)");
                    println!("   - Green line: Prime meridian (x = 0, z > 0)");
                    println!("   - White grid: Angular coordinate step Δθ = Δφ = 15°");
                    println!("   - Black center: Gravitational capture shadow");
                }
                2 => {
                    println!(" [MODE 2] SHAPIRO TIME DELAY MAP (Delta tau)");
                    println!(" Physics: Integrated proper time lag along ray Δτ = ∫ (n(r) - 1) dλ");
                    println!(" INFERNO Scientific Colormap + Topographic Isochrones:");
                    println!("   - Black/Deep Purple: Unperturbed asymptotic time (Δτ ≈ 0)");
                    println!("   - Ruby/Orange: Moderate relativistic time lag (weak field)");
                    println!("   - Bright Gold/White: Deep gravitational time well (strong field)");
                    println!("   - White steps: High-contrast isochrone contours (Δτ = const)");
                }
                3 => {
                    println!(" [MODE 3] GRAVITATIONAL DEFLECTION ANGLE MAP (Delta theta)");
                    println!(" Physics: Wavevector deflection angle Δθ = arccos(p_init · p_final)");
                    println!(" TURBO Colormap (0° to 90°+ scale):");
                    println!("   - Blue: Undeflected straight ray (Δθ ≈ 0°)");
                    println!("   - Green/Yellow: Deflection angle from 10° to 45°");
                    println!("   - Red/Crimson: Extreme deflection (>90°)");
                    println!("   - White rings: Equal deflection isolines");
                }
                _ => {}
            }
            println!(" [L] - Switch interface language (RU / EN)");
            println!(" Inspector: Hover mouse to inspect impact parameter b and deflection α");
        }
        println!("============================================================\n");
    }

    pub fn update_mass(&mut self, new_mass: f64) {
        self.uniforms.mass = new_mass as f32;
        self.solved_profile = self.bvp_solver.solve_for_mass(new_mass);
        let table_data = Self::build_table_data(&self.solved_profile);
        self.queue
            .write_buffer(&self.table_buffer, 0, bytemuck::cast_slice(&table_data));
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
            self.uniforms.resolution = [new_size.width as f32, new_size.height as f32];
        }
    }

    fn update_camera(&mut self) {
        let x = self.cam_dist * self.cam_pitch.cos() * self.cam_yaw.sin();
        let y = self.cam_dist * self.cam_pitch.sin();
        let z = -self.cam_dist * self.cam_pitch.cos() * self.cam_yaw.cos();
        self.uniforms.camera_pos = [x, y, z, 1.0];
    }

    fn render(&mut self) {
        self.fps_counter += 1;
        let is_ru = self.uniforms.lang < 0.5;

        if self.fps_last_time.elapsed().as_secs_f32() >= 0.5 {
            let fps = self.fps_counter as f32 / self.fps_last_time.elapsed().as_secs_f32();

            // Расчет физических параметров луча под курсором
            let aspect = self.uniforms.resolution[0] / self.uniforms.resolution[1];
            let fov_rad = (self.uniforms.fov as f32).to_radians();
            let half_h = (fov_rad * 0.5).tan();
            let half_w = aspect * half_h;

            let uv_x = (self.uniforms.cursor_pos[0] * 2.0 - 1.0) * half_w;
            let uv_y = (1.0 - self.uniforms.cursor_pos[1] * 2.0) * half_h;
            let theta_ray = (uv_x * uv_x + uv_y * uv_y).sqrt();
            let b_impact = theta_ray * self.cam_dist; // Прицельный параметр в единицах M

            // Теоретическое отклонение PPN / Theta-Psi: alpha ~ 4M / b
            let alpha_pred = if b_impact > 1.5 {
                (4.0 * self.uniforms.mass / b_impact).to_degrees()
            } else {
                0.0
            };

            let title = if is_ru {
                let mode_name = match self.uniforms.view_mode as i32 {
                    0 => "[0] Астрофизический телескоп (JWST/EHT)",
                    1 => "[1] Метрическая сетка пространства",
                    2 => "[2] Задержка Шапиро Δτ (Inferno)",
                    3 => "[3] Угол отклонения Δθ (Turbo)",
                    _ => "Телескоп",
                };
                format!(
                    "{} | Дистанция R={:.1}M, FOV={:.0}° | M={:.1}, n(0)={:.1} | Курсор: b={:.2}M, α={:.1}° | Язык: [L] РУС | FPS: {:.0}",
                    mode_name,
                    self.cam_dist,
                    self.uniforms.fov,
                    self.uniforms.mass,
                    self.solved_profile.n_peak,
                    b_impact,
                    alpha_pred,
                    fps
                )
            } else {
                let mode_name = match self.uniforms.view_mode as i32 {
                    0 => "[0] Astrophysical Telescope (JWST/EHT)",
                    1 => "[1] Metric Grid Lensing",
                    2 => "[2] Shapiro Time Delay Δτ (Inferno)",
                    3 => "[3] Deflection Angle Δθ (Turbo)",
                    _ => "Telescope",
                };
                format!(
                    "{} | Distance R={:.1}M, FOV={:.0}° | M={:.1}, n(0)={:.1} | Cursor: b={:.2}M, α={:.1}° | Lang: [L] ENG | FPS: {:.0}",
                    mode_name,
                    self.cam_dist,
                    self.uniforms.fov,
                    self.uniforms.mass,
                    self.solved_profile.n_peak,
                    b_impact,
                    alpha_pred,
                    fps
                )
            };
            self.window.set_title(&title);
            self.fps_counter = 0;
            self.fps_last_time = Instant::now();
        }

        self.uniforms.time = self.start_time.elapsed().as_secs_f32();
        self.update_camera();

        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[self.uniforms]),
        );

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.resize(winit::dpi::PhysicalSize::new(
                    self.config.width,
                    self.config.height,
                ));
                return;
            }
            _ => return,
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Primary Command Encoder"),
            });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Scientific Raymarching Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        self.queue.present(output);
    }
}
