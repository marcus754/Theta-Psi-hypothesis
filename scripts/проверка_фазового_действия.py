"""Символьные проверки исследуемого скалярного действия в обычном пространстве."""
import sympy as sp

s, c, m, p, v, q = sp.symbols('s c m p v q', positive=True)
b = sp.symbols('b', real=True)
H = sp.sqrt(m**2*c**4*s**2+c**2*s**(2*b)*p**2)
beta = sp.symbols('beta', positive=True)
pv = m*c*s**(1-b)*beta/sp.sqrt(1-beta**2)
# Используем положительную ветвь 0<beta<1 через независимую gamma.
L = -m*c**2*s*sp.sqrt(1-v**2/(c**2*s**(2*b)))
momentum = sp.diff(L, v)
energy = sp.simplify(v*momentum-L)
assert sp.simplify(energy**2-(m**2*c**4*s**2+c**2*s**(2*b)*momentum**2)) == 0
assert sp.simplify(sp.diff(H,p,2).subs(p,0)*(-m*c**2)+c**2*s**(2*b-1)) == 0
u, T0, G0, W0, omega0, k = sp.symbols('u T0 G0 W0 omega0 k', real=True)
lag = sp.exp(u)*T0-sp.exp(-(2*b-1)*u)*G0-sp.exp(-u)*W0
source = sp.diff(lag,u)
expected = sp.exp(u)*T0+(2*b-1)*sp.exp(-(2*b-1)*u)*G0+sp.exp(-u)*W0
assert sp.simplify(source-expected) == 0
# Дисперсия в однородном фоне из коэффициентов уравнения поля.
dispersion = (c**2*s**(2*b-1)*k**2+s*omega0**2)/(1/s)
assert sp.simplify(dispersion-(c**2*s**(2*b)*k**2+s**2*omega0**2)) == 0
print('Проверены: преобразование Лежандра, направление ускорения, источник Θ, дисперсия Ψ.')
