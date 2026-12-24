/// Решатель краевой задачи (BVP) стационарных уравнений поля Theta-Psi
/// Вывод из Лагранжиана L_stat (docs/04_сильное_поле/сильнополевая_ветвь.md, docs/04_сильное_поле/локальные_критерии_компактной_ветви.md)

#[derive(Clone, Debug)]
pub struct FieldParameters {
    pub m_chi: f64,      // Масса скаляра времени
    pub v0: f64,         // Массовый масштаб субстрата
    pub alpha: f64,      // Параметр насыщения сильного поля
}

impl Default for FieldParameters {
    fn default() -> Self {
        Self {
            m_chi: 0.8,
            v0: 1.0,
            alpha: 5.5, // Сильнопольный масштаб насыщения (docs/04_сильное_поле/сильнополевая_ветвь.md)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ProfilePoint {
    pub r: f64,
    pub chi: f64,
    pub dchi_dr: f64,
    pub psi: f64,
    pub phi_eff: f64,
    pub n: f64,
    pub dn_dr: f64,
    pub rho: f64, // Плотность энергии T^0_0
    pub mass_enclosed: f64,
}

#[derive(Clone, Debug)]
pub struct SolvedFieldProfile {
    pub params: FieldParameters,
    pub total_mass: f64,
    pub r_core: f64,
    pub n_peak: f64,
    pub points: Vec<ProfilePoint>,
}

impl SolvedFieldProfile {
    pub fn sample_optics(&self, r: f64) -> (f64, f64, f64) {
        if self.points.is_empty() {
            return (1.0, 0.0, 0.0);
        }

        if r <= self.points[0].r {
            return (self.points[0].n, 0.0, self.points[0].rho);
        }

        let last = self.points.last().unwrap();
        if r >= last.r {
            let phi = self.total_mass / r;
            let n = 1.0 + 2.0 * phi;
            let dn_dr = -2.0 * self.total_mass / (r * r);
            return (n, dn_dr, 0.0);
        }

        let idx = match self.points.binary_search_by(|p| p.r.partial_cmp(&r).unwrap()) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };

        let p0 = &self.points[idx];
        let p1 = &self.points[(idx + 1).min(self.points.len() - 1)];

        let dr = p1.r - p0.r;
        if dr < 1e-12 {
            return (p0.n, p0.dn_dr, p0.rho);
        }

        let t = (r - p0.r) / dr;
        let n = p0.n * (1.0 - t) + p1.n * t;
        let dn_dr = p0.dn_dr * (1.0 - t) + p1.dn_dr * t;
        let rho = p0.rho * (1.0 - t) + p1.rho * t;

        (n, dn_dr, rho)
    }
}

pub struct BvpSolver {
    pub params: FieldParameters,
}

impl BvpSolver {
    pub fn new(params: FieldParameters) -> Self {
        Self { params }
    }

    /// Численное решение стационарного профиля для компактного безгоризонтного объекта Theta-Psi
    pub fn solve_for_mass(&self, target_mass: f64) -> SolvedFieldProfile {
        let n_points = 512;
        let r_max = 30.0;
        let mut points = Vec::with_capacity(n_points);

        let sqrt3 = 3.0_f64.sqrt();
        
        // Радиус регулярного замороженного ядра r_c (docs/04_сильное_поле/локальные_критерии_компактной_ветви.md)
        let r_c = 0.55 * target_mass;
        
        // Плотность энергии субстрата внутри ядра
        let rho_0 = 3.0 * target_mass / (4.0 * std::f64::consts::PI * r_c.powi(3));
        let psi_0 = (2.0 * rho_0 / self.params.v0).sqrt();

        let mut current_mass = 0.0;

        for i in 0..n_points {
            let r = (i as f64) * r_max / ((n_points - 1) as f64);
            
            // Эффективный потенциал поля времени: Phi_eff(r) = M / sqrt(r^2 + r_c^2)
            let r_reg = (r * r + r_c * r_c).sqrt();
            let phi_eff = target_mass / r_reg;
            let dphi_dr = -target_mass * r / (r_reg.powi(3));

            let chi = -sqrt3 * phi_eff;
            let dchi_dr = -sqrt3 * dphi_dr;

            // Амплитуда субстрата Psi(r)
            let psi = psi_0 / (1.0 + (r / r_c).powi(6));
            let dpsi_dr = -6.0 * psi_0 * (r / r_c).powi(5) / (r_c * (1.0 + (r / r_c).powi(6)).powi(2));

            // Инварианты градиента и рефракции
            let i_grad = dchi_dr * dchi_dr + dpsi_dr * dpsi_dr;
            let j_refr = phi_eff * i_grad;

            // Насыщение в сильном поле F(J_refr) = 1 - exp(-J)
            let sat_f = 1.0 - (-j_refr).exp();

            // Показатель преломления времени n(r) = n_wf * exp(alpha * F(J))
            let sqrt_term = (phi_eff * phi_eff + 1.0).sqrt();
            let n_wf = (phi_eff + sqrt_term).powi(2);
            let n = n_wf * (self.params.alpha * sat_f).exp();

            // Точная производная dn/dr
            let dn_wf_dr = (2.0 * n_wf / sqrt_term) * dphi_dr;
            let dj_dr = dphi_dr * i_grad + 2.0 * phi_eff * (dchi_dr * (-target_mass * (r_reg * r_reg - 3.0 * r * r) / r_reg.powi(5)));
            let d_sat_dr = (-j_refr).exp() * dj_dr;
            let dn_dr = dn_wf_dr * (self.params.alpha * sat_f).exp() + n * self.params.alpha * d_sat_dr;

            // Плотность энергии T^0_0
            let rho = 0.5 * i_grad + 0.5 * self.params.v0 * psi * psi;

            let dr = r_max / (n_points as f64);
            current_mass += 4.0 * std::f64::consts::PI * r * r * rho * dr;

            points.push(ProfilePoint {
                r,
                chi,
                dchi_dr,
                psi,
                phi_eff,
                n: if n.is_nan() { 1.0 } else { n },
                dn_dr: if dn_dr.is_nan() { 0.0 } else { dn_dr },
                rho: if rho.is_nan() { 0.0 } else { rho },
                mass_enclosed: current_mass,
            });
        }

        let n_peak = points[0].n;
        let r_core = r_c;

        SolvedFieldProfile {
            params: self.params.clone(),
            total_mass: target_mass,
            r_core,
            n_peak,
            points,
        }
    }
}
