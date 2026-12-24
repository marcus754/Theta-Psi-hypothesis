use crate::physics::ThetaPsiMedium;
use crate::vec3::Vec3;

/// Пробное тело на орбите в поле Theta-Psi
#[derive(Clone, Copy, Debug)]
pub struct OrbitBody {
    pub pos: Vec3,
    pub vel: Vec3,
}

impl OrbitBody {
    pub fn new(pos: Vec3, vel: Vec3) -> Self {
        Self { pos, vel }
    }

    /// Интегрирование шага движения методом Рунге–Кутты 4-го порядка для a = grad(ln n)
    #[inline(always)]
    pub fn step_rk4(&mut self, medium: &ThetaPsiMedium, dt: f64) {
        let x0 = self.pos;
        let v0 = self.vel;

        // k1
        let a0 = medium.acceleration(x0);
        let dx1 = v0 * dt;
        let dv1 = a0 * dt;

        // k2
        let x1 = x0 + dx1 * 0.5;
        let v1 = v0 + dv1 * 0.5;
        let a1 = medium.acceleration(x1);
        let dx2 = v1 * dt;
        let dv2 = a1 * dt;

        // k3
        let x2 = x0 + dx2 * 0.5;
        let v2 = v0 + dv2 * 0.5;
        let a2 = medium.acceleration(x2);
        let dx3 = v2 * dt;
        let dv3 = a2 * dt;

        // k4
        let x3 = x0 + dx3;
        let v3 = v0 + dv3;
        let a3 = medium.acceleration(x3);
        let dx4 = v3 * dt;
        let dv4 = a3 * dt;

        self.pos += (dx1 + dx2 * 2.0 + dx3 * 2.0 + dx4) * (1.0 / 6.0);
        self.vel += (dv1 + dv2 * 2.0 + dv3 * 2.0 + dv4) * (1.0 / 6.0);
    }
}

/// Симулятор орбит с отслеживанием прецессии перигелия
pub struct OrbitSimulation {
    pub medium: ThetaPsiMedium,
    pub body: OrbitBody,
    pub trajectory: Vec<Vec3>,
}

impl OrbitSimulation {
    pub fn new(medium: ThetaPsiMedium, initial_pos: Vec3, initial_vel: Vec3) -> Self {
        Self {
            medium,
            body: OrbitBody::new(initial_pos, initial_vel),
            trajectory: Vec::new(),
        }
    }

    /// Запуск симуляции на N шагов
    pub fn run(&mut self, steps: usize, dt: f64, record_interval: usize) {
        self.trajectory.clear();
        self.trajectory.reserve(steps / record_interval + 1);

        for i in 0..steps {
            if i % record_interval == 0 {
                self.trajectory.push(self.body.pos);
            }
            self.body.step_rk4(&self.medium, dt);
        }
    }

    /// Измерение аномальной прецессии перигелия (угол смещения перицентра за оборот)
    pub fn measure_perihelion_precession(&mut self, total_orbits: usize, dt: f64) -> Vec<f64> {
        let mut precessions = Vec::new();
        let mut prev_r = self.body.pos.length();
        let mut r_derivative_sign = 0; // -1: приближение, +1: удаление
        let mut prev_perihelion_angle = None;

        let mut step = 0;
        let max_steps = total_orbits * 500_000;

        while precessions.len() < total_orbits && step < max_steps {
            self.body.step_rk4(&self.medium, dt);
            let current_r = self.body.pos.length();
            let current_deriv = if current_r > prev_r { 1 } else { -1 };

            // Прохождение перицентра (локальный минимум радиуса: r убывал, стал расти)
            if r_derivative_sign == -1 && current_deriv == 1 {
                let current_angle = self.body.pos.y.atan2(self.body.pos.x);
                if let Some(prev_angle) = prev_perihelion_angle {
                    let mut delta = current_angle - prev_angle;
                    while delta < -std::f64::consts::PI { delta += 2.0 * std::f64::consts::PI; }
                    while delta > std::f64::consts::PI { delta -= 2.0 * std::f64::consts::PI; }
                    precessions.push(delta);
                }
                prev_perihelion_angle = Some(current_angle);
            }

            r_derivative_sign = current_deriv;
            prev_r = current_r;
            step += 1;
        }

        precessions
    }
}
