"""Ориентационная вариационная проба Θ с сохранением массового тождества.

Причинное отражение задаёт фазовый член Ψ. Дополнительный пространственный
член ориентации здесь выбран явно, не объявлен единственным выведенным.
Расчёт при c=mu=gamma=1; поток задан каноническими начальными данными.
"""

from dataclasses import dataclass
import json

import numpy as np
from scipy.integrate import simpson, solve_bvp
import sympy as sp


def phase_legendre_transform():
    """Получить канонический направленный источник из отражённого Θ."""
    s, momentum, gradient, velocity, mu, psi = sp.symbols(
        "s pi g psi_t mu psi", real=True
    )
    chi = sp.Symbol("chi", real=True)
    cosine, sine = sp.symbols("C S", real=True, nonzero=True)
    lagrangian = (
        cosine*velocity**2/(2*s)+sine*velocity*gradient
        -s*cosine*gradient**2/2-s*mu**2*psi**2/2
    )
    solved_velocity = sp.solve(
        sp.diff(lagrangian, velocity)-momentum, velocity
    )[0]
    hamiltonian = (momentum*velocity-lagrangian).subs(
        velocity, solved_velocity
    )
    hamiltonian = sp.simplify(hamiltonian.subs({
        cosine: 1/sp.cosh(2*chi), sine: -sp.tanh(2*chi),
    }))
    expected = s/2*(
        sp.cosh(2*chi)*(momentum**2+gradient**2)
        +2*sp.sinh(2*chi)*momentum*gradient+mu**2*psi**2
    )
    return {
        "hamiltonian_residual": sp.simplify(hamiltonian-expected),
        "orientation_source_at_zero": sp.simplify(
            sp.diff(expected, chi).subs(chi, 0)
        ),
        "outward_speed": s*sp.exp(-2*chi),
        "inward_speed": -s*sp.exp(2*chi),
        "kinetic_matrix_determinant": sp.simplify(
            sp.cosh(2*chi)**2-sp.sinh(2*chi)**2
        ),
    }


def rotational_normalization():
    """Нормировать χ по коэффициенту прецессии без выбора знака на глаз."""
    coefficient, c, gravity = sp.symbols("kappa_chi c G", nonzero=True)
    # b=2cχ; Δχ=-2 kappa_chi c j для физического импульса j=-π∇Ψ.
    current_coupling = -4*coefficient*c**2
    precession = current_coupling/(8*sp.pi)
    fixed = sp.solve(precession-2*gravity/c**2, coefficient)[0]
    return {
        "orientation_coefficient": fixed,
        "newtonian_coefficient": 4*sp.pi*gravity/c**4,
        "precession_residual": sp.simplify(
            precession.subs(coefficient, fixed)-2*gravity/c**2
        ),
    }


def spatial_source_from_same_phase():
    """Материальный источник пространственного собственного значения Θ."""
    s, length, chi, pi, grad, psi, c, mu = sp.symbols(
        "s L chi pi g psi c mu", real=True, nonzero=True
    )
    hamiltonian = s/2*(
        sp.cosh(2*chi)*(pi**2/length**3+c**2*length*grad**2)
        +2*c*sp.sinh(2*chi)*pi*grad/length
        +mu**2*length**3*psi**2
    )
    expected = s/2*(
        sp.cosh(2*chi)*(-3*pi**2/length**4+c**2*grad**2)
        -2*c*sp.sinh(2*chi)*pi*grad/length**2
        +3*mu**2*length**2*psi**2
    )
    return {
        "spatial_source": sp.diff(hamiltonian, length),
        "source_residual": sp.simplify(sp.diff(hamiltonian, length)-expected),
        "cold_on_shell_source": sp.simplify(
            expected.subs({length: 1, chi: 0, grad: 0, pi: mu*psi})
        ),
    }


def joint_variation_residuals():
    """Независимо варьировать радиальные уравнения v и χ."""
    r, kappa, gamma = sp.symbols("r kappa gamma", positive=True)
    v, chi = sp.Function("v")(r), sp.Function("chi")(r)
    matter = sp.Function("rho")(chi, r)
    orientation = (sp.diff(chi, r)**2+2*chi**2/r**2)/(2*kappa)
    density = r**2*(v**2*(matter+orientation)+2*sp.diff(v, r)**2/gamma)

    def euler(field):
        return sp.diff(density, field)-sp.diff(
            sp.diff(density, sp.diff(field, r)), r
        )

    v_equation = (
        sp.diff(v, r, 2)+2*sp.diff(v, r)/r-gamma*v*(matter+orientation)/2
    )
    chi_equation = (
        sp.diff(chi, r, 2)+(2/r+2*sp.diff(v, r)/v)*sp.diff(chi, r)
        -2*chi/r**2-kappa*sp.diff(matter, chi)
    )
    return [
        sp.simplify(euler(v)+4*r**2/gamma*v_equation),
        sp.simplify(euler(chi)+r**2*v**2/kappa*chi_equation),
    ]


@dataclass
class OrientedSnapshot:
    amplitude: float = .2
    width: float = 3.
    phase_gradient: float = .3
    outer_radius: float = 100.
    # Нормировка по слабому вращательному отклику: kappa_chi=-gamma.
    orientation_coefficient: float = -1.

    def data(self, radius):
        """Две действительные компоненты Ψ, π=iΨ, фаза kr²/(2w)."""
        phi = self.amplitude*np.exp(-radius**2/(2*self.width**2))
        phi_prime = -radius/self.width**2*phi
        phase_prime = self.phase_gradient*radius/self.width
        return (
            phi**2, phi**2, phi_prime**2+phi**2*phase_prime**2,
            phi**2*self.phase_gradient/self.width,
        )

    def rhs(self, radius, fields):
        v, v_prime, eta, eta_prime = fields
        chi = radius*eta
        chi_prime = eta+radius*eta_prime
        psi2, pi2, gradient2, current_over_r = self.data(radius)
        cosine, sine = np.cosh(2*chi), np.sinh(2*chi)
        matter = (
            cosine*(pi2+gradient2)+2*sine*radius*current_over_r+psi2
        )/2
        orient = (chi_prime**2+2*eta**2)/(2*self.orientation_coefficient)
        source = matter+orient
        v_prime_over_r = np.divide(
            v_prime, radius, out=v*source/6, where=radius != 0
        )
        sine_over_r = np.divide(
            sine, radius, out=2*eta.copy(), where=radius != 0
        )
        return np.array([
            v_prime, v*source/2, eta_prime,
            -2*v_prime/v*eta_prime-2*v_prime_over_r/v*eta
            + self.orientation_coefficient*(
                sine_over_r*(pi2+gradient2)+2*cosine*current_over_r
            ),
        ])

    def boundary(self, left, right):
        radius, kappa = self.outer_radius, self.orientation_coefficient
        chi = radius*right[2]
        # Первые внешние поправки от убывающей ориентации χ~C/r².
        return np.array([
            left[1], left[3],
            right[0]+radius*right[1]+3*chi**2/(8*kappa)-1,
            right[3]+3*right[2]/radius,
        ])

    def solve(self):
        radius = self.outer_radius*np.linspace(0, 1, 800)**2
        guess = np.zeros((4, len(radius)))
        guess[0] = 1
        solution = solve_bvp(
            self.rhs, self.boundary, radius, guess,
            S=np.diag([0, -2, 0, -4]), tol=1e-9, max_nodes=30000,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return solution

    def report(self, solution):
        radius = self.outer_radius*np.linspace(0, 1, 20001)**2
        v, vp, eta, etap = solution.sol(radius)
        chi, chip = radius*eta, eta+radius*etap
        psi2, pi2, gradient2, jr = self.data(radius)
        matter = (
            np.cosh(2*chi)*(pi2+gradient2)
            +2*np.sinh(2*chi)*radius*jr+psi2
        )/2
        orientation = (chip**2+2*eta**2)/(2*self.orientation_coefficient)
        interior = 4*np.pi*simpson(
            radius**2*(v**2*(matter+orientation)+2*vp**2), x=radius
        )
        a = self.outer_radius**2*vp[-1]
        kappa, radius_b = self.orientation_coefficient, self.outer_radius
        tail = 8*np.pi*a*a/radius_b+4*np.pi*radius_b*chi[-1]**2/kappa
        # Асимптотическая поправка к потоку v от внешнего χ-хвоста.
        far = 8*np.pi*(a+radius_b*chi[-1]**2/(2*kappa))
        return {
            "phase_gradient": self.phase_gradient,
            "central_rate": float(v[0]**2),
            "minimum_orientation": float(chi.min()),
            "maximum_orientation": float(chi.max()),
            "minimum_outward_speed": float((v*v*np.exp(-2*chi)).min()),
            "energy": float(interior+tail),
            "far_energy": float(far),
            "relative_mass_gap": float((interior+tail-far)/(interior+tail)),
            "maximum_boundary_residual": float(abs(self.boundary(
                solution.y[:, 0], solution.y[:, -1]
            )).max()),
        }


if __name__ == "__main__":
    for phase_gradient in (0., .3, -.3):
        snapshot = OrientedSnapshot(phase_gradient=phase_gradient)
        print(json.dumps(snapshot.report(snapshot.solve()), ensure_ascii=False))
