use crate::vec3::Vec3;

/// Параметры центрального объекта и свойств среды Theta-Psi
#[derive(Clone, Copy, Debug)]
pub struct ThetaPsiMedium {
    /// Масса источника (гравитационный радиус в геом. единицах M)
    pub mass: f64,
    /// Сила нелинейного сильнопольного отклика (alpha)
    pub strong_field_alpha: f64,
    /// Масштаб насыщения J_star
    pub j_star: f64,
    /// Внутренний радиус регуляризации ядра (r_core > 0)
    pub r_core: f64,
}

impl Default for ThetaPsiMedium {
    fn default() -> Self {
        Self {
            mass: 1.0,
            strong_field_alpha: 2.0,
            j_star: 1.0,
            r_core: 1e-4,
        }
    }
}

impl ThetaPsiMedium {
    pub fn new(mass: f64, strong_field_alpha: f64) -> Self {
        Self {
            mass,
            strong_field_alpha,
            ..Default::default()
        }
    }

    /// Эффективный логарифмический потенциал Phi_eff(r) = ln(theta_0 / theta_eff)
    #[inline(always)]
    pub fn phi_eff(&self, r: f64) -> f64 {
        let r_reg = (r * r + self.r_core * self.r_core).sqrt();
        self.mass / r_reg
    }

    /// Производная d(Phi_eff)/dr
    #[inline(always)]
    pub fn d_phi_eff_dr(&self, r: f64) -> f64 {
        let r_reg_sq = r * r + self.r_core * self.r_core;
        let r_reg = r_reg_sq.sqrt();
        -self.mass * r / (r_reg_sq * r_reg)
    }

    /// Показатель преломления n(r)
    #[inline(always)]
    pub fn refractive_index(&self, r: f64) -> f64 {
        let phi = self.phi_eff(r);
        // Канонический слабополевой профиль n_wf = exp(2 * asinh(phi))
        // asinh(phi) = ln(phi + sqrt(phi^2 + 1))
        let sqrt_term = (phi * phi + 1.0).sqrt();
        let n_wf = (phi + sqrt_term).powi(2);

        // Сильнопольный множитель насыщения F(J_refr)
        if self.strong_field_alpha > 0.0 {
            let dphi = self.d_phi_eff_dr(r);
            let i_grad = dphi * dphi;
            let j_refr = phi * i_grad;
            let saturation = self.strong_field_alpha * (1.0 - (-j_refr / self.j_star).exp());
            n_wf * saturation.exp()
        } else {
            n_wf
        }
    }

    /// Градиент показателя преломления grad(n) в точке r
    #[inline(always)]
    pub fn grad_n(&self, pos: Vec3) -> Vec3 {
        let r = pos.length();
        if r < 1e-12 {
            return Vec3::ZERO;
        }

        // Численный шаг для точного градиента любого профиля
        let dr = 1e-6 * r.max(1.0);
        let n_plus = self.refractive_index(r + dr);
        let n_minus = self.refractive_index(r - dr);
        let dn_dr = (n_plus - n_minus) / (2.0 * dr);

        (pos / r) * dn_dr
    }

    /// Рефракционное ускорение материи: a = grad(ln n) = (grad n) / n
    #[inline(always)]
    pub fn acceleration(&self, pos: Vec3) -> Vec3 {
        let r = pos.length();
        let n = self.refractive_index(r);
        if n <= 0.0 {
            return Vec3::ZERO;
        }
        self.grad_n(pos) / n
    }
}
