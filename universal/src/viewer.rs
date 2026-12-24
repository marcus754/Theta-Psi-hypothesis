use minifb::{Key, MouseButton, MouseMode, Window, WindowOptions};
use rayon::prelude::*;
use std::time::Instant;

use crate::dynamics::OrbitBody;
use crate::optics::Camera;
use crate::physics::ThetaPsiMedium;
use crate::vec3::Vec3;

const WIDTH: usize = 960;
const HEIGHT: usize = 720;

#[derive(PartialEq)]
pub enum ViewMode {
    Orbits2D,
    Raytrace3D,
}

pub struct InteractiveViewer {
    pub window: Window,
    pub buffer: Vec<u32>,
    pub medium: ThetaPsiMedium,
    pub mode: ViewMode,

    // Состояние орбит
    pub bodies: Vec<(OrbitBody, u32)>, // (тело, цвет)
    pub trails: Vec<(Vec3, u32, f32)>, // (позиция, цвет, альфа/яркость)
    pub is_paused: bool,
    pub sim_speed: f64,
    pub scale: f64, // пикселей на единицу M

    // Состояние мыши для создания орбит
    pub drag_start: Option<Vec3>,

    // Состояние 3D камеры
    pub camera_pos: Vec3,
    pub camera_target: Vec3,
    pub camera_fov: f64,
    pub raytrace_needs_update: bool,
}

impl InteractiveViewer {
    pub fn new() -> Result<Self, minifb::Error> {
        let mut window = Window::new(
            "UNIVERSAL: Визуализатор динамики и оптики Theta-Psi [TAB: Режимы | SPACE: Пауза | ЛКМ: Создать тело]",
            WIDTH,
            HEIGHT,
            WindowOptions {
                resize: false,
                scale: minifb::Scale::X1,
                ..WindowOptions::default()
            },
        )?;

        window.set_target_fps(60);

        let medium = ThetaPsiMedium::new(1.0, 2.0);
        let mut viewer = Self {
            window,
            buffer: vec![0; WIDTH * HEIGHT],
            medium,
            mode: ViewMode::Orbits2D,
            bodies: Vec::new(),
            trails: Vec::new(),
            is_paused: false,
            sim_speed: 1.0,
            scale: 25.0,
            drag_start: None,
            camera_pos: Vec3::new(0.0, 4.0, -18.0),
            camera_target: Vec3::ZERO,
            camera_fov: 45.0,
            raytrace_needs_update: true,
        };

        viewer.reset_orbits();
        Ok(viewer)
    }

    pub fn reset_orbits(&mut self) {
        self.bodies.clear();
        self.trails.clear();

        // 1. Меркуриеподобная эксцентричная орбита (e ~ 0.206, r_peri ~ 6 M)
        let r1 = 6.0;
        let v1 = (self.medium.mass / r1).sqrt() * 1.18;
        self.bodies.push((
            OrbitBody::new(Vec3::new(r1, 0.0, 0.0), Vec3::new(0.0, v1, 0.0)),
            0x00FF8800, // Оранжевый
        ));

        // 2. Круговая орбита (r = 12 M)
        let r2 = 12.0;
        let v2 = (self.medium.mass / r2).sqrt();
        self.bodies.push((
            OrbitBody::new(Vec3::new(0.0, r2, 0.0), Vec3::new(-v2, 0.0, 0.0)),
            0x0000D0FF, // Голубой
        ));

        // 3. Высокоэксцентричная орбита (глубокий пролет, r_peri ~ 3.5 M)
        let r3 = 18.0;
        let v3 = (self.medium.mass / r3).sqrt() * 0.70;
        self.bodies.push((
            OrbitBody::new(Vec3::new(-r3, 0.0, 0.0), Vec3::new(0.0, -v3, 0.0)),
            0x00FF00AA, // Розовый
        ));
    }

    pub fn run(&mut self) {
        let mut last_fps_time = Instant::now();
        let mut frame_count = 0;

        while self.window.is_open() && !self.window.is_key_down(Key::Escape) {
            self.handle_input();

            match self.mode {
                ViewMode::Orbits2D => {
                    if !self.is_paused {
                        self.update_physics();
                    }
                    self.render_orbits_frame();
                }
                ViewMode::Raytrace3D => {
                    if self.raytrace_needs_update {
                        self.render_raytrace_frame();
                        self.raytrace_needs_update = false;
                    }
                }
            }

            self.window.update_with_buffer(&self.buffer, WIDTH, HEIGHT).unwrap();

            frame_count += 1;
            if last_fps_time.elapsed().as_secs_f32() >= 1.0 {
                let title = match self.mode {
                    ViewMode::Orbits2D => format!(
                        "UNIVERSAL [Орбиты 2D] FPS: {} | Тел: {} | Скорость: {:.1}x | TAB: 3D Линзирование",
                        frame_count, self.bodies.len(), self.sim_speed
                    ),
                    ViewMode::Raytrace3D => format!(
                        "UNIVERSAL [3D Линзирование] WASD/Стрелки: Камера | TAB: Орбиты 2D"
                    ),
                };
                self.window.set_title(&title);
                frame_count = 0;
                last_fps_time = Instant::now();
            }
        }
    }

    fn handle_input(&mut self) {
        // Переключение режимов
        if self.window.is_key_pressed(Key::Tab, minifb::KeyRepeat::No) {
            self.mode = match self.mode {
                ViewMode::Orbits2D => {
                    self.raytrace_needs_update = true;
                    ViewMode::Raytrace3D
                }
                ViewMode::Raytrace3D => ViewMode::Orbits2D,
            };
        }

        // Пауза
        if self.window.is_key_pressed(Key::Space, minifb::KeyRepeat::No) {
            self.is_paused = !self.is_paused;
        }

        // Сброс орбит
        if self.window.is_key_pressed(Key::R, minifb::KeyRepeat::No) {
            self.reset_orbits();
        }

        // Очистить следы
        if self.window.is_key_pressed(Key::C, minifb::KeyRepeat::No) {
            self.trails.clear();
        }

        // Скорость симуляции
        if self.window.is_key_pressed(Key::Up, minifb::KeyRepeat::Yes) {
            self.sim_speed = (self.sim_speed * 1.2).min(10.0);
        }
        if self.window.is_key_pressed(Key::Down, minifb::KeyRepeat::Yes) {
            self.sim_speed = (self.sim_speed / 1.2).max(0.1);
        }

        // Масштаб отображения
        if self.window.is_key_pressed(Key::Equal, minifb::KeyRepeat::Yes) {
            self.scale = (self.scale * 1.1).min(100.0);
        }
        if self.window.is_key_pressed(Key::Minus, minifb::KeyRepeat::Yes) {
            self.scale = (self.scale / 1.1).max(5.0);
        }

        // Управление в 3D режиме
        if self.mode == ViewMode::Raytrace3D {
            let mut moved = false;
            let move_speed = 1.0;

            if self.window.is_key_down(Key::W) || self.window.is_key_down(Key::Up) {
                self.camera_pos.z += move_speed;
                moved = true;
            }
            if self.window.is_key_down(Key::S) || self.window.is_key_down(Key::Down) {
                self.camera_pos.z -= move_speed;
                moved = true;
            }
            if self.window.is_key_down(Key::A) || self.window.is_key_down(Key::Left) {
                self.camera_pos.x -= move_speed;
                moved = true;
            }
            if self.window.is_key_down(Key::D) || self.window.is_key_down(Key::Right) {
                self.camera_pos.x += move_speed;
                moved = true;
            }
            if self.window.is_key_down(Key::E) {
                self.camera_pos.y += move_speed;
                moved = true;
            }
            if self.window.is_key_down(Key::Q) {
                self.camera_pos.y -= move_speed;
                moved = true;
            }

            if moved {
                self.raytrace_needs_update = true;
            }
        }

        // Мышь: создание новых орбит в 2D
        if self.mode == ViewMode::Orbits2D {
            let cx = (WIDTH / 2) as f64;
            let cy = (HEIGHT / 2) as f64;

            if let Some((mx, my)) = self.window.get_mouse_pos(MouseMode::Pass) {
                let world_pos = Vec3::new((mx as f64 - cx) / self.scale, (cy - my as f64) / self.scale, 0.0);

                if self.window.get_mouse_down(MouseButton::Left) {
                    if self.drag_start.is_none() {
                        self.drag_start = Some(world_pos);
                    }
                } else if let Some(start_pos) = self.drag_start.take() {
                    // Скорость пропорциональна вектору перетаскивания
                    let vel = (world_pos - start_pos) * 0.15;
                    if vel.length() > 0.01 {
                        let color = match self.bodies.len() % 4 {
                            0 => 0x0000FF88,
                            1 => 0x00FFFF00,
                            2 => 0x00FF4444,
                            _ => 0x00FFFFFF,
                        };
                        self.bodies.push((OrbitBody::new(start_pos, vel), color));
                    }
                }
            }
        }
    }

    fn update_physics(&mut self) {
        let substeps = (10.0 * self.sim_speed) as usize;
        let dt = 0.005 * self.sim_speed / (substeps as f64);

        for _ in 0..substeps {
            for (body, color) in self.bodies.iter_mut() {
                body.step_rk4(&self.medium, dt);
                self.trails.push((body.pos, *color, 1.0));
            }
        }

        // Ограничиваем длину следов
        if self.trails.len() > 6000 {
            let overflow = self.trails.len() - 6000;
            self.trails.drain(0..overflow);
        }
    }

    fn render_orbits_frame(&mut self) {
        let cx = (WIDTH / 2) as f64;
        let cy = (HEIGHT / 2) as f64;

        // 1. Отрисовка градиента поля времени Theta-Psi на фоне
        self.buffer
            .par_chunks_mut(WIDTH)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    let dx = (x as f64 - cx) / 25.0;
                    let dy = (cy - y as f64) / 25.0;
                    let r = (dx * dx + dy * dy).sqrt();

                    let phi = 1.0 / (r + 0.1);
                    let intensity = (phi * 25.0).clamp(0.0, 255.0) as u32;

                    // Темно-сине-фиолетовый градиент глубины потенциала
                    let red = intensity / 4;
                    let green = intensity / 6;
                    let blue = (intensity + 15).min(80);
                    *pixel = (red << 16) | (green << 8) | blue;
                }
            });

        // 2. Отрисовка координатной сетки
        let grid_step = (5.0 * self.scale) as i32;
        if grid_step > 10 {
            for x in (0..WIDTH as i32).step_by(grid_step as usize) {
                for y in 0..HEIGHT {
                    self.buffer[y * WIDTH + x as usize] = blend_color(self.buffer[y * WIDTH + x as usize], 0x00334466, 0.3);
                }
            }
            for y in (0..HEIGHT as i32).step_by(grid_step as usize) {
                for x in 0..WIDTH {
                    self.buffer[y as usize * WIDTH + x] = blend_color(self.buffer[y as usize * WIDTH + x], 0x00334466, 0.3);
                }
            }
        }

        // 3. Отрисовка следов орбит (прецессия розетки)
        for (pos, color, alpha) in &self.trails {
            let sx = (cx + pos.x * self.scale) as i32;
            let sy = (cy - pos.y * self.scale) as i32;

            if sx >= 0 && sx < WIDTH as i32 && sy >= 0 && sy < HEIGHT as i32 {
                let idx = sy as usize * WIDTH + sx as usize;
                self.buffer[idx] = blend_color(self.buffer[idx], *color, *alpha * 0.7);
            }
        }

        // 4. Отрисовка центрального компактного объекта
        let core_r = (2.0 * self.scale).max(3.0) as i32;
        for dy in -core_r..=core_r {
            for dx in -core_r..=core_r {
                if dx * dx + dy * dy <= core_r * core_r {
                    let px = (cx as i32 + dx) as usize;
                    let py = (cy as i32 + dy) as usize;
                    if px < WIDTH && py < HEIGHT {
                        self.buffer[py * WIDTH + px] = 0x00000000; // Черное ядро
                    }
                }
            }
        }
        // Свечение вокруг ядра (рефракционное кольцо)
        let ring_r = core_r + 2;
        for dy in -ring_r..=ring_r {
            for dx in -ring_r..=ring_r {
                let dist_sq = dx * dx + dy * dy;
                if dist_sq > core_r * core_r && dist_sq <= ring_r * ring_r {
                    let px = (cx as i32 + dx) as usize;
                    let py = (cy as i32 + dy) as usize;
                    if px < WIDTH && py < HEIGHT {
                        self.buffer[py * WIDTH + px] = 0x00FFCC44; // Золотистое кольцо
                    }
                }
            }
        }

        // 5. Отрисовка тел
        for (body, color) in &self.bodies {
            let bx = (cx + body.pos.x * self.scale) as i32;
            let by = (cy - body.pos.y * self.scale) as i32;

            for dy in -3..=3 {
                for dx in -3..=3 {
                    if dx * dx + dy * dy <= 9 {
                        let px = bx + dx;
                        let py = by + dy;
                        if px >= 0 && px < WIDTH as i32 && py >= 0 && py < HEIGHT as i32 {
                            self.buffer[py as usize * WIDTH + px as usize] = *color;
                        }
                    }
                }
            }
        }

        // 6. Отрисовка вектора перетаскивания мыши
        if let (Some(start_pos), Some((mx, my))) = (self.drag_start, self.window.get_mouse_pos(MouseMode::Pass)) {
            let x0 = (cx + start_pos.x * self.scale) as i32;
            let y0 = (cy - start_pos.y * self.scale) as i32;
            let x1 = mx as i32;
            let y1 = my as i32;
            draw_line(&mut self.buffer, WIDTH, HEIGHT, x0, y0, x1, y1, 0x0000FF00);
        }
    }

    fn render_raytrace_frame(&mut self) {
        // Уменьшенное разрешение для быстрого интерактивного предпросмотра
        let render_w = 480;
        let render_h = 360;

        let camera = Camera::new(render_w, render_h, self.camera_pos, self.camera_target, self.camera_fov);
        let pixels = camera.render(&self.medium, 800, 0.08);

        // Масштабирование на полный экран (2x)
        self.buffer
            .par_chunks_mut(WIDTH)
            .enumerate()
            .for_each(|(y, row)| {
                let ry = y * render_h / HEIGHT;
                for (x, pixel) in row.iter_mut().enumerate() {
                    let rx = x * render_w / WIDTH;
                    let p = pixels[ry * render_w + rx];
                    *pixel = ((p.r as u32) << 16) | ((p.g as u32) << 8) | (p.b as u32);
                }
            });
    }
}

fn blend_color(bg: u32, fg: u32, alpha: f32) -> u32 {
    let a = alpha.clamp(0.0, 1.0);
    let inv_a = 1.0 - a;

    let r_bg = ((bg >> 16) & 0xFF) as f32;
    let g_bg = ((bg >> 8) & 0xFF) as f32;
    let b_bg = (bg & 0xFF) as f32;

    let r_fg = ((fg >> 16) & 0xFF) as f32;
    let g_fg = ((fg >> 8) & 0xFF) as f32;
    let b_fg = (fg & 0xFF) as f32;

    let r = (r_bg * inv_a + r_fg * a) as u32;
    let g = (g_bg * inv_a + g_fg * a) as u32;
    let b = (b_bg * inv_a + b_fg * a) as u32;

    (r << 16) | (g << 8) | b
}

fn draw_line(buf: &mut [u32], w: usize, h: usize, mut x0: i32, mut y0: i32, x1: i32, y1: i32, color: u32) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;

    loop {
        if x0 >= 0 && x0 < w as i32 && y0 >= 0 && y0 < h as i32 {
            buf[y0 as usize * w + x0 as usize] = color;
        }
        if x0 == x1 && y0 == y1 { break; }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}
