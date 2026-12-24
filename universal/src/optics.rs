use crate::physics::ThetaPsiMedium;
use crate::vec3::Vec3;
use rayon::prelude::*;

/// Луч света в оптической среде
#[derive(Clone, Copy, Debug)]
pub struct LightRay {
    pub pos: Vec3,
    pub mom: Vec3, // Импульс p, где |p| = n
}

impl LightRay {
    pub fn new(pos: Vec3, dir: Vec3, medium: &ThetaPsiMedium) -> Self {
        let n = medium.refractive_index(pos.length());
        Self {
            pos,
            mom: dir.normalize() * n,
        }
    }

    /// Интегрирование одного шага траектории луча методом Рунге–Кутты 4-го порядка
    /// Уравнения Гамильтона для принципа Ферма:
    /// dx/dlambda = p
    /// dp/dlambda = n * grad(n)
    #[inline(always)]
    pub fn step_rk4(&mut self, medium: &ThetaPsiMedium, d_lambda: f64) {
        let x0 = self.pos;
        let p0 = self.mom;

        // k1
        let n0 = medium.refractive_index(x0.length());
        let f0 = medium.grad_n(x0) * n0;
        let dx1 = p0 * d_lambda;
        let dp1 = f0 * d_lambda;

        // k2
        let x1 = x0 + dx1 * 0.5;
        let p1 = p0 + dp1 * 0.5;
        let n1 = medium.refractive_index(x1.length());
        let f1 = medium.grad_n(x1) * n1;
        let dx2 = p1 * d_lambda;
        let dp2 = f1 * d_lambda;

        // k3
        let x2 = x0 + dx2 * 0.5;
        let p2 = p0 + dp2 * 0.5;
        let n2 = medium.refractive_index(x2.length());
        let f2 = medium.grad_n(x2) * n2;
        let dx3 = p2 * d_lambda;
        let dp3 = f2 * d_lambda;

        // k4
        let x3 = x0 + dx3;
        let p3 = p0 + dp3;
        let n3 = medium.refractive_index(x3.length());
        let f3 = medium.grad_n(x3) * n3;
        let dx4 = p3 * d_lambda;
        let dp4 = f3 * d_lambda;

        self.pos += (dx1 + dx2 * 2.0 + dx3 * 2.0 + dx4) * (1.0 / 6.0);
        self.mom += (dp1 + dp2 * 2.0 + dp3 * 2.0 + dp4) * (1.0 / 6.0);
    }
}

/// Результат трассировки пикселя
#[derive(Clone, Copy, Debug)]
pub struct PixelColor {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl PixelColor {
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0 };
    pub const WHITE: Self = Self { r: 255, g: 255, b: 255 };

    pub fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Камера для рендеринга оптического искривления и тени объекта
pub struct Camera {
    pub width: usize,
    pub height: usize,
    pub pos: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_degrees: f64,
}

impl Camera {
    pub fn new(width: usize, height: usize, pos: Vec3, target: Vec3, fov_degrees: f64) -> Self {
        Self {
            width,
            height,
            pos,
            target,
            up: Vec3::new(0.0, 1.0, 0.0),
            fov_degrees,
        }
    }

    /// Параллельный рендеринг изображения сетки и тени через Rayon
    pub fn render(&self, medium: &ThetaPsiMedium, max_steps: usize, step_size: f64) -> Vec<PixelColor> {
        let aspect = self.width as f64 / self.height as f64;
        let fov_rad = self.fov_degrees.to_radians();
        let half_height = (fov_rad * 0.5).tan();
        let half_width = aspect * half_height;

        let forward = (self.target - self.pos).normalize();
        let right = forward.cross(self.up).normalize();
        let actual_up = right.cross(forward).normalize();

        let mut buffer = vec![PixelColor::BLACK; self.width * self.height];

        buffer
            .par_chunks_mut(self.width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    let u = (2.0 * (x as f64 + 0.5) / self.width as f64 - 1.0) * half_width;
                    let v = (1.0 - 2.0 * (y as f64 + 0.5) / self.height as f64) * half_height;
                    let ray_dir = (forward + right * u + actual_up * v).normalize();

                    let mut ray = LightRay::new(self.pos, ray_dir, medium);
                    let mut hit_core = false;
                    let mut hit_disk = false;
                    let mut disk_radius = 0.0;

                    let mut prev_y = ray.pos.y;

                    for _ in 0..max_steps {
                        let r = ray.pos.length();

                        // Попадание в компактное ядро высокой плотности (тень)
                        if r < 1.5 * medium.mass {
                            hit_core = true;
                            break;
                        }

                        // Уход на бесконечность
                        if r > 50.0 * medium.mass && ray.pos.dot(ray_dir) > 0.0 {
                            break;
                        }

                        ray.step_rk4(medium, step_size);

                        // Проверка пересечения экваториального диска (y = 0)
                        if prev_y * ray.pos.y <= 0.0 {
                            let disk_r = (ray.pos.x * ray.pos.x + ray.pos.z * ray.pos.z).sqrt();
                            if disk_r >= 2.5 * medium.mass && disk_r <= 10.0 * medium.mass {
                                hit_disk = true;
                                disk_radius = disk_r;
                            }
                        }
                        prev_y = ray.pos.y;
                    }

                    if hit_core {
                        *pixel = PixelColor::BLACK;
                    } else if hit_disk {
                        // Цветовая градация аккреционного кольца (температурная окраска)
                        let intensity = ((10.0 * medium.mass - disk_radius) / (7.5 * medium.mass)).clamp(0.0, 1.0);
                        let red = (255.0 * (0.8 + 0.2 * intensity)) as u8;
                        let green = (180.0 * intensity.powf(1.5)) as u8;
                        let blue = (50.0 * intensity.powf(3.0)) as u8;
                        *pixel = PixelColor::rgb(red, green, blue);
                    } else {
                        // Фоновая сетка координат неба
                        let dir = ray.mom.normalize();
                        let grid_u = ((dir.x.atan2(dir.z) * 10.0).sin() > 0.0) as i32;
                        let grid_v = ((dir.y.asin() * 10.0).sin() > 0.0) as i32;
                        if (grid_u ^ grid_v) != 0 {
                            *pixel = PixelColor::rgb(35, 45, 65);
                        } else {
                            *pixel = PixelColor::rgb(15, 20, 30);
                        }
                    }
                }
            });

        buffer
    }
}
