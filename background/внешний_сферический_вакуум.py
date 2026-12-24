"""Внешний вакуум направленного действия в площадном радиусе.

L здесь — коэффициент радиального распространения: фазовая характеристика
имеет скорость c*s/L. Равенство L*dr длине материальной линейки не выводится.
"""

import sympy as sp

from сферическая_направленная_связь import vacuum_mass_identities


def areal_zero_transfer_reduction():
    """Получить уравнения хода и радиального масштаба без подстановки ОТО."""
    result = vacuum_mass_identities()
    symbols = result["symbols"]
    time, radius = symbols["t"], symbols["R"]
    clock, radial_scale = symbols["s"], symbols["L"]
    gauge = {symbols["rho"]: radius, symbols["w"]: 0}
    equations = tuple(
        sp.factor(equation.subs(gauge).doit())
        for equation in result["field_equations"]
    )
    mass_length = sp.factor(
        result["mass_length"].subs(gauge).doit(),
    )
    expected_clock_equation = 2*(
        2*radius*sp.diff(radial_scale, radius)
        +radial_scale**3-radial_scale
    )/radial_scale**2
    expected_transfer_equation = (
        4*radius*sp.diff(radial_scale, time)/clock
    )
    expected_radial_equation = -2*(
        2*radius*sp.diff(clock, radius)
        -radial_scale**2*clock+clock
    )/radial_scale**2

    mass_charge = sp.Symbol("m", positive=True, finite=True)
    regular_rate = sp.sqrt(1-2*mass_charge/radius)
    solution = {
        clock: regular_rate,
        radial_scale: 1/regular_rate,
    }
    solution_residuals = tuple(
        sp.simplify(equation.subs(solution).doit())
        for equation in equations
    )
    solution_mass_residual = sp.simplify(
        mass_length.subs(solution)-mass_charge,
    )
    return {
        "mass_length": mass_length,
        "clock_equation_residual": sp.simplify(
            equations[0]-expected_clock_equation,
        ),
        "radial_equation_residual": sp.simplify(
            equations[1]-expected_radial_equation,
        ),
        "transfer_equation_residual": sp.simplify(
            equations[3]-expected_transfer_equation,
        ),
        "solution_residuals": solution_residuals,
        "solution_mass_residual": solution_mass_residual,
        "symbols": {
            "R": radius, "t": time, "m": mass_charge,
            "s": clock, "L": radial_scale,
        },
    }


def radial_relabeling_covariance():
    """Проверить цепное правило для произвольных полей и смены метки."""
    s, l, rho, w = sp.symbols("s L rho w", nonzero=True)
    s_r, l_t, l_r, rho_t, rho_r, w_r = sp.symbols(
        "s_R L_t L_R rho_t rho_R w_R",
    )
    f_t, f_x, f_tx, f_xx = sp.symbols(
        "F_t F_x F_tx F_xx", nonzero=True,
    )

    # R=F(t,x); исходные поля и их производные взяты в точке R=F.
    new_scale = l*f_x
    new_transfer = (f_t+w)/f_x
    new_scale_t = (l_t+l_r*f_t)*f_x+l*f_tx
    new_scale_x = l_r*f_x**2+l*f_xx
    new_transfer_x = (
        (f_tx+w_r*f_x)*f_x-(f_t+w)*f_xx
    )/f_x**2
    new_s_x = s_r*f_x
    new_rho_t = rho_t+rho_r*f_t
    new_rho_x = rho_r*f_x

    old_radial_rate = (l_t-w*l_r)/l-w_r
    old_tangential_rate = (rho_t-w*rho_r)/rho
    new_radial_rate = (
        (new_scale_t-new_transfer*new_scale_x)/new_scale
        -new_transfer_x
    )
    new_tangential_rate = (
        new_rho_t-new_transfer*new_rho_x
    )/rho
    old_spatial = 2*s*l+2*s*rho_r**2/l+4*s_r*rho*rho_r/l
    new_spatial = (
        2*s*new_scale+2*s*new_rho_x**2/new_scale
        +4*new_s_x*rho*new_rho_x/new_scale
    )
    old_kinetic = -l*rho**2/s*(
        4*old_radial_rate*old_tangential_rate
        +2*old_tangential_rate**2
    )
    new_kinetic = -new_scale*rho**2/s*(
        4*new_radial_rate*new_tangential_rate
        +2*new_tangential_rate**2
    )
    return {
        "radial_rate_residual": sp.simplify(
            new_radial_rate-old_radial_rate,
        ),
        "tangential_rate_residual": sp.simplify(
            new_tangential_rate-old_tangential_rate,
        ),
        "spatial_density_residual": sp.simplify(
            new_spatial-f_x*old_spatial,
        ),
        "kinetic_density_residual": sp.simplify(
            new_kinetic-f_x*old_kinetic,
        ),
    }


if __name__ == "__main__":
    result = areal_zero_transfer_reduction()
    print("Уравнения:", result["clock_equation_residual"],
          result["radial_equation_residual"],
          result["transfer_equation_residual"])
    print("Внешнее решение:", result["solution_residuals"])
    print("Смена меток:", radial_relabeling_covariance())
