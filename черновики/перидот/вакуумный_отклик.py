"""I025: нелинейная реакция расширения и ускорения в безвихревом вакууме.

Проверяет только явно указанный класс F R[g]+P(K,A²), не полную нелинейную
эволюцию и не произвольные производные Θ. K — расширение направления,
A — знаковая радиальная компонента его ускорения.
"""
import sympy as s

K, A = s.symbols("K A", real=True)
F = s.Symbol("F", positive=True)


def zero(x):
    return s.cancel(x) == 0


def principal(p, f=F):
    """Скалярный главный символ после исключения переноса и хода."""
    H = s.hessian(p, (K, A))
    det = s.factor(H.det())
    if zero(det):
        return H, det, None
    inv = H.inv()
    return H, det, tuple(s.factor(x) for x in (
        6*f-8*f**2*inv[0, 0],
        8*f**2*inv[0, 1],
        2*f-8*f**2*inv[1, 1]))


def diagnose(p, f=s.Integer(1)):
    """Точный отбор полиномов и рациональных функций, гладких в нуле."""
    H, det, coeff = principal(p, f)
    origin = {K: 0, A: 0}
    weak = all(zero(x.subs(origin)) for x in [p, s.diff(p,K), s.diff(p,A), *H])
    parity = zero(p-p.subs(A, -A))
    if not parity:
        raise ValueError("Нужно чётное по A пространственное действие")
    # На PG A=0 и K=-3√(r_g/r³)/2; у максимального профиля K=0.
    # Для чётности по K и A, ненулевая чистая часть производит
    # направленную вариацию. Никакого вывода об иных решениях.
    even_k = zero(p-p.subs(K,-K))
    pg = zero(s.diff(p,K,2).subs(A,0))
    maximal = zero(s.diff(p,A).subs(K,0)) if even_k else None
    out = dict(P=str(p), weak_quadratic_unchanged=weak, det_H=str(det),
               PG_direction_unaltered=pg,
               maximal_direction_unaltered=maximal,
               scalar_coefficients=None if coeff is None else list(map(str,coeff)))
    if coeff is None:
        out["status"] = "RANK_DEFICIENT_REQUIRES_CONSTRAINT_CHECK"
    else:
        c, d, g = coeff
        common = zero(d) and zero(c+g) and not zero(c)
        out["common_radial_cone_identity"] = common
        out["status"] = ("COMMON_SCALAR_CONE_CHECK_ENERGY" if common else
                         "NO_TIME_QUADRATIC_CHECK_CONSTRAINTS" if zero(c) else
                         "RADIAL_SCALAR_NOT_COMMON")
        # Check actual slopes/energy at a set of explicitly nondegenerate jets.
        witness = []
        for k,a in [(s.Rational(1,100),s.Rational(1,200)),
                    (s.Rational(1,10),s.Rational(1,5)),
                    (s.Rational(1,2),s.Rational(1,3)),(1,1)]:
            at = {K:k,A:a}
            if zero(det.subs(at)):
                continue
            cc,dd,gg=(s.factor(x.subs(at)) for x in coeff)
            if cc==0 or any(x.is_finite is not True for x in (cc,dd,gg)):
                continue
            disc=s.factor(dd**2-cc*gg)
            witness.append(dict(K=str(k),A=str(a),kinetic=str(cc),
                discriminant=str(disc),gradient=str(gg),
                characteristic_speeds=([str(s.N((dd-s.sqrt(disc))/cc,8)),
                                          str(s.N((dd+s.sqrt(disc))/cc,8))]
                                        if disc>=0 else None),
                positive_energy=bool(cc>0 and gg<0)))
        out["witnesses"]=witness
    return out


def families():
    """Разные знаки, степени и смешанные поправки; не подбор доказательства."""
    return [
        ("EH",s.Integer(0)),
        ("K4",K**4),("A4",A**4),("mixed",K**2*A**2),
        ("positive4",K**4+A**4),("negative4",-K**4-A**4),
        ("opposed4",-K**4+A**4),("opposed_reverse",K**4-A**4),
        ("sum_squared",(K**2+A**2)**2),("diff_squared",(K**2-A**2)**2),
        ("mixed_negative",-K**4+A**4+K**2*A**2),
        ("opposed6",-K**6+A**6),("different_orders",-K**4+A**6),
        ("weak_saturation",-K**4/(1+K**2)+A**4/(1+A**2)),
        ("exact_luminal_quadratic",-K**2+A**2/3),
    ]


def scan():
    return [dict(name=name,**diagnose(p)) for name,p in families()]


def phase_reference():
    """Проверка другого механизма: ненулевой фазовый ход в плоском вакууме.

    P(X) с постоянной амплитудой; затем P(Y,Z) с уже имеющимся направлением m.
    X=-(∂φ)^2, Y=m·∂φ, Z=(g+mm)(∂φ,∂φ).
    Не устанавливает полную устойчивость направления.
    """
    X,Y,Z,w=s.symbols("X Y Z w",positive=True)
    p,q=s.symbols("p q",positive=True)
    L=s.Function("P")(X)
    rho=2*X*s.diff(L,X)-L
    pressure=L
    # Для X>0 нулевые rho и p дают P=P'=0; градиент фазы исчезает.
    kinetic=s.diff(L,X)+2*X*s.diff(L,X,2)
    gradient=s.diff(L,X)
    aligned=p*(Y-w)**2/2-q*Z/2
    vacuum={Y:w,Z:0}
    # Z — квадрат пространственной проекции, поэтому δZ=0 на ∂φ=-w m,
    # даже при изменении m,g; P_Y также 0. Все первые вариации равны нулю.
    return dict(covariant_pressure=str(pressure),covariant_density=str(rho),
        covariant_kinetic=str(kinetic),covariant_gradient=str(gradient),
        stressless_nonzero_X_requires_P_and_PX_zero=True,
        aligned_first_variations_zero=zero(aligned.subs(vacuum)) and
            zero(s.diff(aligned,Y).subs(vacuum)),
        aligned_fixed_direction_kinetic=str(s.diff(aligned,Y,2)),
        aligned_fixed_direction_gradient=str(-2*s.diff(aligned,Z)),
        aligned_PG_stealth=True,
        scope="Фаза φ=wT в геодезическом PG, m=-∂T; ненулевой ход не меняет исходный вакуум. Полный символ m не выведен.")


def polynomial(candidate):
    """JSON: {"name": "...", "terms":[[степень K, степень A, "дробь"], ...]}."""
    terms=candidate["terms"]
    if not isinstance(terms,list) or len(terms)>100:
        raise ValueError("Нужно не более 100 мономов")
    p=s.Integer(0)
    for k,a,c in terms:
        if type(k) is not int or type(a) is not int or not 0<=k+a<=20 or min(k,a)<0 or a%2:
            raise ValueError("Неотрицательные степени, чётная степень A, сумма ≤20")
        p+=s.Rational(c)*K**k*A**a
    return p


def from_terms(candidate):
    return dict(name=str(candidate["name"]),**diagnose(polynomial(candidate)))
