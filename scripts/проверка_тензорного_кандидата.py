"""Проверки кандидата из черновика о фазовой динамике; физический отбор открыт."""
import sympy as sp

s, c, d, mass, k = sp.symbols('s c d mass k', positive=True)
w, p, g, velocity = sp.symbols('w p g velocity', real=True)
# Один направленный канал; матричные тождества проверяются ниже отдельно.
hamiltonian = s*((p+c*w*g)**2/2+c**2*d*g**2/2+mass**2/2)
momentum = velocity/s-c*w*g
lagrangian = sp.expand((p*velocity-hamiltonian).subs(p,momentum))
expected = velocity**2/(2*s)-c*w*velocity*g-s*c**2*d*g**2/2-s*mass**2/2
assert sp.simplify(lagrangian-expected) == 0
assert sp.simplify(lagrangian.subs({w:0,d:1})-(velocity**2/(2*s)-s*(c**2*g**2+mass**2)/2)) == 0
assert sp.diff(lagrangian,w) == -c*g*velocity

omega = s*(-c*w*k+sp.sqrt(mass**2+c**2*(d+w**2)*k**2))
assert sp.simplify(omega**2+2*s*c*w*k*omega-s**2*(c**2*d*k**2+mass**2)) == 0
group = sp.diff(omega,k)
phase = sp.simplify(omega-k*group)
beta2 = (group/s+c*w)**2/(c**2*(d+w**2))
assert sp.simplify(phase**2-s**2*mass**2*(1-beta2)) == 0

# Полное положительное разложение Θ и отсутствие геометрических условий.
D = sp.diag(*sp.symbols('d1 d2 d3', positive=True))
wv = sp.Matrix(sp.symbols('w1:4', real=True))
z = sp.Matrix(sp.symbols('z1:4', real=True))
a = sp.symbols('a', real=True)
theta = sp.BlockMatrix([[sp.Matrix([[s**2+(wv.T*D*wv)[0]]]), wv.T*D], [D*wv,D]]).as_explicit()
y = sp.Matrix([a,*z])
assert sp.expand((y.T*theta*y)[0]-s**2*a**2-((z+a*wv).T*D*(z+a*wv))[0]) == 0
assert sp.simplify(theta.det()-s**2*D.det()) == 0
# Любая положительная D диагонализуется ортогональным преобразованием.
# Производная exp(2X) в X=0 равна 2δX: проверка источника следовой моды.
x = sp.symbols('x', real=True)
assert sp.simplify(sp.diff(lagrangian.subs(d,sp.exp(2*x)),x).subs(x,0)+s*c**2*g**2) == 0
assert sp.diff(lagrangian,w).subs(g,0) == 0

# Выявленное ограничение: две дисперсии на анизотропном фоне различаются.
assert sp.simplify(omega.subs({w:0,mass:0})**2-s**2*c**2*k**2) == s**2*c**2*k**2*(d-1)
print('Проверены: положительное разложение Θ, преобразование Лежандра, дисперсия, фазовый ход, источники дополнительных компонент.')
print('Подтверждено ограничение: при D != I законы распространения Θ и Ψ в этом кандидате различаются.')

# Внутренний опыт: полное трёхмерное преобразование производных Ψ.
chi_w = (wv.T*D.inv()*wv)[0]
K = 1+chi_w
dtau_dt = s/sp.sqrt(K)
dtau_dx = -D.inv()*wv/(c*sp.sqrt(K))
root_inverse = sp.diag(*(1/sp.sqrt(D[i,i]) for i in range(3)))
psi_tau = sp.symbols('psi_tau', real=True)
psi_xi = sp.Matrix(sp.symbols('psi_xi1:4', real=True))
psi_t = dtau_dt*psi_tau
psi_x = dtau_dx*psi_tau+root_inverse*psi_xi
kinetic_transformed = (psi_t**2/(2*s)-c*psi_t*(wv.T*psi_x)[0]
                      -s*c**2*(psi_x.T*D*psi_x)[0]/2)
reference = s*(psi_tau**2-c**2*(psi_xi.T*psi_xi)[0])/2
assert sp.simplify(sp.expand(kinetic_transformed-reference)) == 0

# k=0 и неподвижный центр — разные условия при смешанном отклике.
F = D+wv*wv.T
krest = mass*D.inv()*wv/(c*sp.sqrt(K))
epsilon_rest = mass*sp.sqrt(K)
assert sp.simplify(mass**2+c**2*(krest.T*F*krest)[0]-epsilon_rest**2) == 0
assert sp.simplify(-c*wv+c**2*F*krest/epsilon_rest) == sp.zeros(3,1)
assert sp.simplify(s*(-c*(wv.T*krest)[0]+epsilon_rest)-s*mass/sp.sqrt(K)) == 0

# Наблюдаемая фаза полного прохода при одинаковой внутренней длине плеча.
length, omega_clock = sp.symbols('L0 Omega0', positive=True)
odd = (wv.T*D.inv()*z)[0]
even = sp.sqrt(K*(z.T*D.inv()*z)[0])
forward, backward = (even+odd)/(s*c), (even-odd)/(s*c)
assert sp.simplify(forward+backward-2*even/(s*c)) == 0
roundtrip = 2*length*sp.sqrt(K)/(s*c)
assert sp.simplify(roundtrip*omega_clock*s/sp.sqrt(K)-2*length*omega_clock/c) == 0
print('Проверены: изотропная запись уравнений Ψ, частота покоя прибора, компенсация направленности в фазе полного прохода на постоянной Θ.')

# Исправленная собственная кинетика: общий символ при произвольной D,w.
Aq, zeta, frequency = sp.symbols('Aq zeta frequency', positive=True)
kv = sp.Matrix(sp.symbols('k1:4', real=True))
kd = (kv.T*D*kv)[0]
ki = (kv.T*D.inv()*kv)[0]
wk = (wv.T*kv)[0]
weight = Aq/s+zeta*ki/s**2
symbol = ((Aq/s+zeta*ki/s**2)*frequency**2
          +2*c*(Aq+zeta*ki/s)*wk*frequency
          -c**2*(Aq*s+zeta*ki)*kd)
assert sp.simplify(symbol-weight*(frequency**2+2*s*c*wk*frequency-s**2*c**2*kd)) == 0

# Энергия смешанных производных: линейные по скоростям члены сокращаются.
rv = sp.Matrix(sp.symbols('r1:4', real=True))
h11,h22,h33,h12,h13,h23 = sp.symbols('h11 h22 h33 h12 h13 h23', real=True)
hessian = sp.Matrix([[h11,h12,h13],[h12,h22,h23],[h13,h23,h33]])
reg_time = (rv.T*D.inv()*rv)[0]/(2*s**2)
reg_cross = -c*(rv.T*D.inv()*hessian*wv)[0]/s
reg_space = c**2*sp.trace(D*hessian*D.inv()*hessian)/2
Lreg = zeta*(reg_time+reg_cross-reg_space)
Ereg = sum(rv[i]*sp.diff(Lreg,rv[i]) for i in range(3))-Lreg
assert sp.simplify(Ereg-zeta*(reg_time+reg_space)) == 0
# Неравенство в точке: разность есть сумма неотрицательных квадратов.
gap = sp.trace(D*hessian*D.inv()*hessian)-sp.trace(hessian*hessian)
positive_gap = sum((D[i,i]-D[j,j])**2/(D[i,i]*D[j,j])*hessian[i,j]**2
                   for i in range(3) for j in range(i+1,3))
assert sp.simplify(gap-positive_gap) == 0
# На скалярной ветви Фурье-символ суммы квадратов Гессиана равен k^4.
assert sp.expand(sum((kv[i]*kv[j])**2 for i in range(3) for j in range(3))-(kv.dot(kv))**2) == 0
print('Согласованная кинетика: общий символ Θ и Ψ, положительная энергия и равномерный контроль Гессиана проверены.')

# Произвольная глобальная метка при заданной полной энергии.
Tl, Bl, Up, E0, lapse, alpha = sp.symbols('Tl Bl Up E0 lapse alpha', positive=True)
LE = Tl/lapse+Bl-lapse*(Up-E0)
assert sp.simplify(alpha*LE.subs({Tl:Tl/alpha**2, Bl:Bl/alpha,
                                 lapse:lapse/alpha}, simultaneous=True)-LE) == 0
assert sp.simplify(sp.diff(LE,lapse)-(E0-Up-Tl/lapse**2)) == 0
assert sp.simplify(LE.subs(lapse,sp.sqrt(Tl/(E0-Up)))-Bl
                   -2*Tl/sp.sqrt(Tl/(E0-Up))) == 0

# Внутренняя фаза: проверка всех четырёх канонических уравнений.
uq, radius = sp.symbols('uq radius', real=True, positive=True)
pu, pr = sp.symbols('pu pr', real=True)
charge, inertia = sp.symbols('charge inertia', positive=True)
su = sp.exp(-uq)
potential = sp.Function('V')(uq)
matter = sp.Function('W')(radius)
ham = su*(pu**2/(2*inertia)+pr**2/2+charge**2/(2*radius**2)+matter)+potential
clock_rate = sp.diff(ham,charge)
q_squared = 2*radius**2*((E0-potential)/su-pu**2/(2*inertia)-pr**2/2-matter)
q_root = sp.sqrt(q_squared)
internal_ham = -q_root
assert sp.simplify(ham.subs(charge**2,q_squared)-E0) == 0
for coordinate, momentum in [(uq,pu),(radius,pr)]:
    for variable, sign in [(momentum,1),(coordinate,-1)]:
        by_phase = (sign*sp.diff(ham,variable)/clock_rate).subs(charge,q_root)
        canonical = sign*sp.diff(internal_ham,variable)
        assert sp.simplify(by_phase-canonical) == 0
print('Проверены: независимость от глобальной метки, ограничение энергии и четыре уравнения по внутренней фазе Ψ.')

# Локализованный процесс: допустимый положительный потенциал и фиксированный заряд.
amp2, attract, repel, mclock = sp.symbols('amp2 attract repel mclock', positive=True)
ratio = mclock**2-attract*amp2/2+repel*amp2**2/3
opt_amp2 = 3*attract/(4*repel)
opt_freq2 = mclock**2-3*attract**2/(16*repel)
assert sp.simplify(sp.diff(ratio,amp2).subs(amp2,opt_amp2)) == 0
assert sp.simplify(ratio-opt_freq2-repel*(amp2-opt_amp2)**2/3) == 0

# Фазовая плотность на отображённом стационарном профиле: j0=√K Ω f².
chi, omg, density = sp.symbols('chi omg density', positive=True)
assert sp.simplify(density*(omg/sp.sqrt(1+chi)
                            +omg*chi/sp.sqrt(1+chi))
                   -density*omg*sp.sqrt(1+chi)) == 0
detroot, kk, qq = sp.symbols('detroot kk qq', positive=True)
reference_energy = sp.Function('reference_energy')
factor = detroot*sp.sqrt(kk)
clock_energy = s*detroot*reference_energy(qq/factor)
assert sp.simplify(sp.diff(clock_energy,qq)
                   -s/sp.sqrt(kk)*sp.Subs(sp.diff(reference_energy(qq),qq),qq,qq/factor)) == 0

# Дискретная квадратура функционала на неоднородном фоне.
# Проверяется вариация Q²/(2I) и локальная производная энергии по s.
r1, r2, s1, s2, v1, v2 = sp.symbols('r1 r2 s1 s2 v1 v2', positive=True)
integral = r1**2/s1+r2**2/s2
fixed_energy = qq**2/(2*integral)+s1*v1+s2*v2
freq = qq/integral
assert sp.simplify(sp.diff(fixed_energy,qq)-freq) == 0
assert sp.simplify(sp.diff(qq**2/(2*integral),r1)+freq**2*r1/s1) == 0
assert sp.simplify(sp.diff(fixed_energy,s1)-(freq**2*r1**2/(2*s1**2)+v1)) == 0
print('Проверены: условие пробного связывания, заряд отображённого профиля и вариации энергии локализованных часов. Полная устойчивость не проверялась.')

# Связывание прежним положительным W через собственное u.
yy = sp.symbols('yy', nonnegative=True)
size, height, aa = sp.symbols('size height aa', positive=True)
gauss = sp.exp(-yy**2)
f2 = sp.exp(-yy**2)/sp.pi**sp.Rational(3,2)
def radial_integral(expr):
    return sp.integrate(4*sp.pi*yy**2*expr,(yy,0,sp.oo))
assert radial_integral(f2) == 1
assert radial_integral(yy**2*f2) == sp.Rational(3,2)
c_one = radial_integral(gauss*f2)
g_one = radial_integral(sp.diff(gauss,yy)**2)
assert sp.simplify(c_one-2**(-sp.Rational(3,2))) == 0
assert sp.simplify(g_one-3*sp.pi**sp.Rational(3,2)/2**sp.Rational(3,2)) == 0
leading = 3*c**2*qq/(4*mclock*size**2)-mclock*qq*height*c_one+aa*c**2*height**2*size*g_one/2
h_opt = mclock*qq/(3*sp.pi**sp.Rational(3,2)*aa*c**2*size)
assert sp.simplify(sp.diff(leading,height).subs(height,h_opt)) == 0
a_zero = 3*c**2/(4*mclock)
b_zero = mclock**2/(12*sp.sqrt(2)*sp.pi**sp.Rational(3,2)*aa*c**2)
assert sp.simplify(leading.subs(height,h_opt)-(a_zero*qq/size**2-b_zero*qq**2/size)) == 0
assert sp.simplify(leading.subs(height,h_opt).subs(size,2*a_zero/(b_zero*qq))
                   +b_zero**2*qq**3/(4*a_zero)) == 0
print('Собственное связывание: гауссовы интегралы и отрицательная поправка −κQ³ проверены; это вариационная граница, не проверка устойчивости.')

# Линейный отклик Θ: локальные источники и пространственный множитель кинетики.
rate, gradx, grady, gradz, wp, upfield, xp = sp.symbols('rate gradx grady gradz wp upfield xp', real=True)
potential0 = sp.symbols('potential0', nonnegative=True)
lmatter = (sp.exp(upfield)*rate**2/2-c*rate*wp*gradx
           -sp.exp(-upfield)*(c**2*(sp.exp(2*xp)*gradx**2+grady**2+gradz**2)/2+potential0))
vacuum = {upfield:0,xp:0,wp:0}
assert sp.simplify(sp.diff(lmatter,upfield).subs(vacuum)
                   -(rate**2+c**2*(gradx**2+grady**2+gradz**2))/2-potential0) == 0
assert sp.diff(lmatter,xp).subs(vacuum) == -c**2*gradx**2
assert sp.diff(lmatter,wp).subs(vacuum) == -c*rate*gradx

rr, tt, ell, a_wave, kk_wave, omega_wave = sp.symbols('rr tt ell a_wave kk_wave omega_wave', positive=True)
green_out = sp.exp(-rr/ell)*sp.sinh(c*tt/ell)/(4*sp.pi*a_wave*c*ell*rr)
green_in = sp.exp(-c*tt/ell)*sp.sinh(rr/ell)/(4*sp.pi*a_wave*c*ell*rr)
def laplace_radial(expr):
    return sp.diff(expr,rr,2)+2*sp.diff(expr,rr)/rr
for green in (green_out,green_in):
    wave_residual = sp.diff(green,tt,2)-c**2*laplace_radial(green)
    assert sp.simplify(wave_residual) == 0
assert sp.simplify((green_out-green_in).subs(rr,c*tt)) == 0
assert sp.simplify(sp.diff(green_out,tt).subs(tt,0)
                   -sp.exp(-rr/ell)/(4*sp.pi*a_wave*ell**2*rr)) == 0
# Независимая нормировка: пространственный интеграл ядра равен t/A.
integrated = (sp.integrate(4*sp.pi*rr**2*green_in,(rr,0,c*tt))
              +sp.integrate(4*sp.pi*rr**2*green_out,(rr,c*tt,sp.oo)))
assert sp.simplify(integrated-tt/a_wave) == 0
green_fourier = sp.sin(c*kk_wave*tt)/(a_wave*(1+ell**2*kk_wave**2)*c*kk_wave)
assert sp.simplify(sp.diff(green_fourier,tt,2)+c**2*kk_wave**2*green_fourier) == 0
assert sp.simplify(sp.diff(green_fourier,tt).subs(tt,0)-1/(a_wave*(1+ell**2*kk_wave**2))) == 0
# Волновая часть стационарного отклика на частоту omega имеет вес 1/(A+ζk²).
zspace = sp.symbols('zspace',positive=True)
assert sp.simplify(1/((1+ell**2*zspace)*(c**2*zspace-omega_wave**2))
                   -(1/(c**2*zspace-omega_wave**2)-ell**2/(c**2*(1+ell**2*zspace)))
                   /(1+ell**2*omega_wave**2/c**2)) == 0
print('Линейный отклик: источники Θ и запаздывающее ядро проверены. При ζ>0 ядро ненулевое при r>ct, впереди фронта пробного Ψ.')

# Локальная двухпроизводная основа: общий главный оператор всех полей.
sv, cv, dw, aw = sp.symbols('sv cv dw aw',positive=True)
wv0 = sp.symbols('wv0',real=True)
vels = sp.Matrix(sp.symbols('v0:3',real=True))
grads = sp.Matrix(sp.symbols('g0:3',real=True))
weights = [aw,sp.Integer(1),sp.Integer(1)]
local_l = sum(weights[i]*(vels[i]**2/(2*sv)-cv*wv0*vels[i]*grads[i]
                         -sv*cv**2*dw*grads[i]**2/2) for i in range(3))
for i in range(3):
    assert sp.diff(local_l,vels[i],vels[i]) == weights[i]/sv
    assert sp.diff(local_l,vels[i],grads[i]) == -weights[i]*cv*wv0
    assert sp.diff(local_l,grads[i],grads[i]) == -weights[i]*sv*cv**2*dw
local_energy = sum(vels[i]*sp.diff(local_l,vels[i]) for i in range(3))-local_l
assert sp.simplify(local_energy-sum(weights[i]*(vels[i]**2/(2*sv)
                     +sv*cv**2*dw*grads[i]**2/2) for i in range(3))) == 0

# Контрпример к равномерной энергетической границе без ζ.
height_limit = sp.symbols('height_limit',positive=True)
assert sp.limit(height_limit**2*sp.exp(-height_limit),height_limit,sp.oo) == 0
assert sp.limit(sp.exp(-2*height_limit),height_limit,sp.oo) == 0
# Добавление (∇u)^4 отдельно создаёт другое распространение на градиентном фоне.
gamma, background_gradient = sp.symbols('gamma background_gradient',positive=True)
vt, gx = sp.symbols('vt gx',real=True)
invariant = (vt**2/cv**2-gx**2)/2
trial_l = invariant-gamma*invariant**2
time_weight = sp.diff(trial_l,vt,vt).subs({vt:0,gx:background_gradient})
space_weight = -sp.diff(trial_l,gx,gx).subs({vt:0,gx:background_gradient})
assert sp.simplify(time_weight-(1+gamma*background_gradient**2)/cv**2) == 0
assert sp.simplify(space_weight/time_weight-cv**2
                   -2*cv**2*gamma*background_gradient**2/(1+gamma*background_gradient**2)) == 0
print('Пересмотр: локальная общая кинетика и положительная энергия проверены. Без ζ общей поточечной границы из прежней энергии нет; простая четвёртая степень производных меняет фронт.')

# Исходящий сферический фронт: рационализированная форма строго положительна.
radial_w = sp.symbols('radial_w',real=True)
radial_d, radial_s = sp.symbols('radial_d radial_s',positive=True)
outward = radial_s*c*(sp.sqrt(radial_d+radial_w**2)-radial_w)
assert sp.simplify(outward-radial_s*c*radial_d/(sp.sqrt(radial_d+radial_w**2)+radial_w)) == 0
# Применение прежней инерционной оценки к локальному действию с V*.
epsilon = sp.symbols('epsilon',positive=True)
assert sp.limit(epsilon*sp.log(epsilon)**2,epsilon,0,dir='+') == 0
assert sp.limit(epsilon**(-sp.Rational(1,2)),epsilon,0,dir='+') == sp.oo
assert sp.diff(-2/sp.sqrt(epsilon),epsilon) == epsilon**(-sp.Rational(3,2))
print('Локальный источник: положительный исходящий фронт и расходимость времени сжатия в фиксированном семействе проверены.')
