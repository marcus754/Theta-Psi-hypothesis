"""Линейные следствия L_loc: число возбуждений, источники и тензорный сектор.

Диагностика формул черновика; новое нелинейное действие не определяется.
"""
import sympy as sp


def expressions():
    u = sp.Symbol('u', real=True)
    x = sp.symbols('x0:6', real=True)
    w = sp.Matrix(sp.symbols('w0:3', real=True))
    X = sp.Matrix([[x[0], x[3]/sp.sqrt(2), x[4]/sp.sqrt(2)],
                   [x[3]/sp.sqrt(2), x[1], x[5]/sp.sqrt(2)],
                   [x[4]/sp.sqrt(2), x[5]/sp.sqrt(2), x[2]]])
    q = [u, *x, *w]
    v = sp.Matrix(sp.symbols('v0:10', real=True))
    au, ax, aw, c = sp.symbols('A_u A_X A_w c', positive=True)
    weights = sp.diag(au, *([ax]*6), *([aw]*3))
    scale, lx, lw = sp.symbols('Lambda4 lambda_X lambda_w', positive=True)
    potential = scale*(2*(sp.cosh(u)-1)-u*u)+lx*sp.trace(X*X)**2+lw*w.dot(w)**2
    potential_hessian = sp.hessian(potential, q).subs(dict.fromkeys(q, 0))
    # Линейная связь с одной действительной компонентой; для Ψ берётся сумма двух.
    velocity, W = sp.symbols('psi_t W', real=True)
    gradient = sp.Matrix(sp.symbols('psi_x psi_y psi_z', real=True))
    epsilon = sp.Symbol('epsilon', real=True)
    matter = (sp.exp(epsilon*u)*velocity**2/2-epsilon*c*velocity*w.dot(gradient)
              -sp.exp(-epsilon*u)*c*c*(gradient.T*(sp.eye(3)+2*epsilon*X)*gradient)[0]/2
              -sp.exp(-epsilon*u)*W)
    interaction = sp.expand(sp.diff(matter, epsilon).subs(epsilon, 0))
    plus = sp.diag(1, -1, 0)/sp.sqrt(2)
    cross = sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]])/sp.sqrt(2)
    n = sp.Matrix([0, 0, 1])
    transverse = sp.eye(3)-n*n.T
    projected = transverse*X*transverse-transverse*sp.trace(transverse*X)/2
    return dict(q=q, v=v, weights=weights, potential_hessian=potential_hessian,
                X=X, u=u, w=w, c=c, velocity=velocity, W=W, gradient=gradient,
                interaction=interaction, plus=plus, cross=cross, n=n, projected=projected,
                potential=potential, potential_parameters=(scale, lx, lw))


def probe_response():
    """Линейный длинноволновый отклик свободных Ψ-часов на волну вдоль z.

Начальные смещения и скорости до волны нулевые. Сигнал — характеристика
Ψ; часы — фаза медленного массивного пакета. Конечного прибора здесь нет.
"""
    e = expressions()
    n, w, X, u = e['n'], e['w'], e['X'], e['u']
    displacement = (n*w.T+w*n.T)/2+u*n*n.T
    radar = displacement-X
    differential = radar-sp.eye(3)*sp.trace(radar)/3
    return dict(**e, displacement=displacement, radar=radar,
                differential=differential,
                radar_map=sp.Matrix(list(radar)).jacobian(e['q']),
                differential_map=sp.Matrix(list(differential)).jacobian(e['q']))


def conserved_source_response():
    """Дальний линейный отклик на сохраняющийся источник, направление z.

Общий множитель 1/(4πc²r) опущен. Спектр берётся при k=ω/c, ω≠0.
Связи сохранения необходимы, но не определяют спектр конкретного Ψ.
"""
    e = probe_response()
    au, ax, aw = e['weights'][0, 0], e['weights'][1, 1], e['weights'][7, 7]
    xx, yy, zz, xy, xz, yz = sp.symbols('Txx Tyy Tzz Txy Txz Tyz', real=True)
    stress = sp.Matrix([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    matter_lagrangian = sp.Symbol('L_psi', real=True)
    # Из сохранения: rho=Tzz, F_i=c*Tiz. Jw=F/c, JX=-T+I*Lψ.
    source_u = zz/au
    source_w = stress*e['n']/aw
    source_x = (-stress+sp.eye(3)*matter_lagrangian)/ax
    response = (-source_x+(e['n']*source_w.T+source_w*e['n'].T)/2
                +source_u*e['n']*e['n'].T)
    scalar = sp.simplify(response[2, 2]-(response[0, 0]+response[1, 1])/2)
    return dict(response=response, scalar=scalar, stress=stress,
                au=au, ax=ax, aw=aw, matter_lagrangian=matter_lagrangian)


def isotropic_vacuum_blocks():
    """Разрешённые вращениями структуры, без вычисления квантовых коэффициентов."""
    root = sp.sqrt
    basis = [sp.diag(1, -1, 0)/root(2),
             sp.Matrix([[0, 1, 0], [1, 0, 0], [0, 0, 0]])/root(2),
             sp.Matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])/root(2),
             sp.Matrix([[0, 0, 0], [0, 0, 1], [0, 1, 0]])/root(2),
             sp.diag(-1, -1, 2)/root(6)]
    n = sp.Matrix([0, 0, 1])
    gram = sp.Matrix(5, 5, lambda i, j: sp.trace(basis[i]*basis[j]))
    divergence = sp.Matrix(5, 5, lambda i, j: (basis[i]*n).dot(basis[j]*n))
    return dict(basis=basis, gram=gram, divergence=divergence)


def full_velocity_structure():
    """Невырожденность полного L_loc, включая обе компоненты Ψ."""
    e = expressions()
    s = sp.Symbol('s', positive=True)
    velocities = sp.Matrix(sp.symbols('velocity0:12', real=True))
    gradients = sp.Matrix(12, 3, sp.symbols('gradient0:36', real=True))
    weights = sp.diag(*list(e['weights'].diagonal()), 1, 1)
    kinetic = (velocities.T*weights*velocities)[0]/(2*s)
    mixed = -e['c']*(velocities.T*weights*gradients*e['w'])[0]
    hessian = sp.hessian(kinetic+mixed, velocities)
    return dict(s=s, weights=weights, hessian=hessian, velocities=velocities)


if __name__ == '__main__':
    e = expressions()
    print('Ранг кинетической матрицы Θ:', e['weights'].rank())
    print('Ранг матрицы масс Θ на опорном состоянии:', e['potential_hessian'].rank())
    print('Линейная связь с действительной компонентой Ψ:', e['interaction'])
    print('Тензорный поперечный сектор имеет две компоненты; остальные восемь не исключены.')
