"""Локальное сохранение фазового заряда в прежнем семействе сжатия.

Проверяются уравнение заряда, остатки других уравнений и фронт заданного семейства.
Решение полной эволюции не строится. Новое действие не вводится.
"""
import json
import math

import sympy as sp


def continuity_expressions():
    y = sp.symbols('y', nonnegative=True)
    # Компактный профиль: F=(1−y²)^3 при y≤1 и F=0 снаружи.
    density = (1-y*y)**6
    dilation = 3*density+y*sp.diff(density,y)
    normalization = sp.integrate(4*sp.pi*y*y*density,(y,0,1))
    integrated_rate = sp.integrate(4*sp.pi*y*y*dilation,(y,0,1))
    squared_relative = (sp.integrate(y*y*dilation*dilation,(y,0,1))
                        /sp.integrate(y*y*density*density,(y,0,1)))
    return dict(y=y,density=density,dilation=dilation,
                normalization=normalization,integrated_rate=integrated_rate,
                squared_relative=sp.factor(squared_relative))


def phase_compatibility():
    size, rate, acceleration = sp.symbols('size rate acceleration', real=True, positive=True)
    amplitude_power, slowing_power = sp.symbols('amplitude_power slowing_power',real=True)
    exponent = 2*amplitude_power-slowing_power-4
    coefficient = rate*size**exponent
    time_derivative = sp.diff(coefficient,size)*rate+sp.diff(coefficient,rate)*acceleration
    return dict(size=size,rate=rate,acceleration=acceleration,
                amplitude_power=amplitude_power,slowing_power=slowing_power,
                coefficient=coefficient,time_derivative=time_derivative)


def core_escape(emission_size, kappa=1., c=1., length=1.):
    """Точное пересечение исходящего фронта с краем сжимающегося ядра.

    εdot=−κ ε⁴, внутри ядра s=ε², X=w=0. Здесь считается выход только
    до r=length*ε; прохождение внешней переходной области не моделируется.
    """
    if not all(math.isfinite(v) and v>0 for v in (emission_size,kappa,c,length)):
        raise ValueError('Размер и коэффициенты должны быть положительными и конечными')
    # x=ε_exit/ε_emit; a*x²+x−1=0. Такая запись устойчива при малом a.
    a=kappa*length*emission_size**2/c
    x=2/(1+math.sqrt(1+4*a))
    size=emission_size*x
    # (x^-3−1)/ε³ = a*(1+x+x²)/(x ε³), без вычитания близких чисел.
    duration=length*(1+x+x*x)/(3*c*emission_size*x)
    return dict(emission_size=emission_size,exit_size=size,
                exit_radius=length*size,duration=duration,
                frozen_crossing_time=length/(c*emission_size))


def remaining_equations():
    """Прямая подстановка прежнего семейства в локальные уравнения внутри ядра.

    R=ε^-1 F(r/ε), s=ε², εdot=−κ ε⁴, φt=ω₀ε,
    φr=ω₀κr/c²; X=w=0. W=m²R²/2+gR⁴/4.
    """
    size,radius,y=sp.symbols('epsilon radius y',positive=True)
    kappa,c,mass,coupling,omega,weight,scale=sp.symbols(
        'kappa c mass coupling omega weight scale',positive=True)
    amplitude=(1-(radius/size)**2)**3/size
    slowing=size**2
    phase_time=omega*size
    phase_radial=omega*kappa*radius/c**2
    def dt(expr): return -kappa*size**4*sp.diff(expr,size)
    amplitude_time=dt(amplitude)
    amplitude_radial=sp.diff(amplitude,radius)
    laplacian=sp.diff(amplitude,radius,2)+2*amplitude_radial/radius
    # Уравнение R умножено на положительный s. Нулевой остаток не меняется.
    amplitude_residual=slowing*(dt(amplitude_time/slowing)
        -amplitude*phase_time**2/slowing
        -slowing*c**2*(laplacian-amplitude*phase_radial**2)
        +slowing*(mass**2*amplitude+coupling*amplitude**3))
    amplitude_residual=sp.expand(amplitude_residual.subs(radius,size*y))
    f=(1-y*y)**3
    dilation=f+y*sp.diff(f,y)
    radial_x_source=-c**2*(amplitude_radial**2+amplitude**2*phase_radial**2)
    radial_w_source=-c*(amplitude_time*amplitude_radial
                       +amplitude**2*phase_time*phase_radial)
    density=((amplitude_time**2+amplitude**2*phase_time**2)/(2*slowing)
             +slowing*(c**2*(amplitude_radial**2+amplitude**2*phase_radial**2)/2
                       +mass**2*amplitude**2/2+coupling*amplitude**4/4))
    density=sp.factor(density.subs(radius,size*y))
    u=-2*sp.log(size)
    u_left=sp.simplify(weight/slowing*(dt(dt(u))+dt(u)**2/2)
                       +scale*(size**-2-size**2+4*sp.log(size)))
    return dict(size=size,y=y,f=f,dilation=dilation,kappa=kappa,c=c,
                mass=mass,coupling=coupling,omega=omega,
                amplitude_residual=amplitude_residual,
                radial_x_source=sp.factor(radial_x_source.subs(radius,size*y)),
                radial_w_source=sp.factor(radial_w_source.subs(radius,size*y)),
                density=density,u_left=u_left)


def report():
    expressions=continuity_expressions()
    remaining=remaining_equations()
    return dict(
        scope='Проверка заданного семейства; оно несовместимо с остальными уравнениями L_loc',
        action='L_loc, ζ=0; ток из фазовой вариации существующего действия',
        profile='F(y)=(1−y²)^3 для 0≤y≤1, ноль снаружи',
        uniform_phase=dict(
            total_charge_derivative=str(expressions['integrated_rate']),
            local_continuity_relative_norm=float(sp.sqrt(expressions['squared_relative'])),
            relative_norm_squared=str(expressions['squared_relative']),
            status='Суммарный заряд сохраняется, локальное уравнение при сжатии нарушено'),
        transporting_phase=dict(
            size_law='epsilon_dot = -kappa * epsilon**4',
            phase_gradient='Q*kappa*r/(C_F*c**2), при L0=1',
            status='Локальное уравнение заряда выполнено; уравнения R,u,X,w не выполнены'),
        remaining_equations=dict(
            amplitude_epsilon_cubed_coefficient=str(sp.expand(remaining['amplitude_residual']).coeff(remaining['size'],3)),
            radial_x_source=str(remaining['radial_x_source']),
            radial_w_source=str(remaining['radial_w_source']),
            u_source_center=str(remaining['density'].subs(remaining['y'],0)),
            u_source_core_edge=str(remaining['density'].subs(remaining['y'],1)),
            status='Семейство отклонено как решение полных уравнений. Траектории ниже относятся только к заданному фону'),
        core_escape=[core_escape(e) for e in (1.,.5,.25,.125,.0625)],
    )


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,indent=2))
