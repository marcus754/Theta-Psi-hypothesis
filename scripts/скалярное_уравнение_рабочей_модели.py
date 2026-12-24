"""Приведённое уравнение Θ на статической изотропной ветви."""
import sympy as sp


def reduced_coefficients():
    """Статические коэффициенты изотропной ветви u=-ln(s)."""
    u = sp.symbols('u', real=True)
    s = sp.exp(-u)
    d = ((1+s)/2)**4
    spatial = sp.sech(u/2)**4
    x = 2*sp.log((1+s)/2)
    return dict(
        u=u, s=s, d=d, x=x,
        spatial=spatial,
    )


def reduced_scalar_equation():
    """Статическое уравнение Эйлера для ветви Θ и вещества Ψ."""
    coefficients = reduced_coefficients()
    u = coefficients['u']
    grad_u_sq, laplace_u = sp.symbols(
        'grad_u_sq laplace_u', real=True)
    psi_t_sq, grad_psi_sq, matter_potential = sp.symbols(
        'psi_t_sq grad_psi_sq W', nonnegative=True)
    a, c = sp.symbols('A c', positive=True)
    potential_prime = sp.symbols('V_prime', real=True)
    s = coefficients['s']
    d = coefficients['d']
    spatial = coefficients['spatial']
    matter_source = (
        psi_t_sq/(2*s)
        +s*c**2*(d-sp.diff(d, u))*grad_psi_sq/2
        +s*matter_potential
    )
    equation = (
        -a*c**2*spatial*laplace_u
        -a*c**2*sp.diff(spatial, u)*grad_u_sq/2
        +potential_prime-matter_source
    )
    return dict(
        **coefficients, a=a, c=c,
        grad_u_sq=grad_u_sq, laplace_u=laplace_u,
        psi_t_sq=psi_t_sq, grad_psi_sq=grad_psi_sq,
        matter_potential=matter_potential,
        potential_prime=potential_prime,
        matter_source=matter_source, equation=equation,
    )


def weak_static_limit():
    """Нормировка связи u с массой в слабом поле."""
    gravitational, c, mass, radius = sp.symbols('G c M R', positive=True)
    a = c**2/(4*sp.pi*gravitational)
    rest_energy = mass*c**2
    coefficient = sp.simplify(rest_energy/(4*sp.pi*a*c**2))
    outside_solution = coefficient/radius
    return dict(
        gravitational=gravitational, c=c, mass=mass, radius=radius,
        a=a, rest_energy=rest_energy, coefficient=coefficient,
        outside_solution=outside_solution,
    )


def exact_static_solution():
    """Проверка эталонного сферического вакуумного продолжения."""
    radius, mu = sp.symbols('R mu', positive=True)
    field_u = sp.symbols('u', real=True)
    u = 2*sp.atanh(mu/(2*radius))
    coefficient_function = sp.sech(field_u/2)**4
    coefficient = coefficient_function.subs(field_u, u)
    u_r = sp.diff(u, radius)
    laplace = sp.diff(u, radius, 2)+2*u_r/radius
    residual = sp.simplify(sp.trigsimp(
        (coefficient*laplace
         +sp.diff(coefficient_function, field_u).subs(field_u, u)
         *u_r**2/2).rewrite(sp.exp)))
    return dict(
        radius=radius, mu=mu, u=u, coefficient=coefficient,
        u_r=u_r, laplace=laplace, residual=residual,
    )


def boundary_potential():
    """Непертурбативный энергетический барьер замедления."""
    u, scale, threshold = sp.symbols('u Lambda4 u_star', positive=True)
    potential = 2*scale*(sp.cosh(u)-1)*sp.exp(-threshold**2/u**2)
    return dict(
        u=u, scale=scale, threshold=threshold, potential=potential,
        derivative=sp.diff(potential, u),
    )


if __name__ == '__main__':
    weak = weak_static_limit()
    print('Слабое поле u(R):', weak['outside_solution'])
    exact = exact_static_solution()
    print('Остаток точного вакуумного уравнения:', exact['residual'])
