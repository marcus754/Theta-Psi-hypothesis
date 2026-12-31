#!/usr/bin/env python3
"""Отбор рациональных семейств двухпроизводного A₂, c=1.

Не решатель произвольных полевых уравнений. PASS_LOCAL не означает
прохождение нелинейных связей, наблюдений или запрет горизонта.
Поздние члены ell,nu,eta и hr,hk в этом входном классе равны нулю.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import sympy as s

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, *HERE.parents)
             if (p / "background/полный_символ_наблюдателя.py").is_file()), None)
if ROOT is None:
    raise SystemExit("Запустите из репозитория Θ–Ψ.")
sys.path.insert(0, str(ROOT))
from background.полный_символ_наблюдателя import (  # noqa: E402
    full_symbol, scalar_blocks, common_cone_conditions,
)

R = s.Symbol("R", positive=True)
FIELDS = "F ca ct cs cw At As Bt Bs Ct Cs dr dk er ek U".split()


def clean(expr):
    return s.cancel(expr)


def equal(a, b=0):
    return clean(a - b) == 0


def matrix_clean(mat):
    return mat.applyfunc(clean)


def polynomial(values):
    if not isinstance(values, list) or not values or len(values) > 25:
        raise ValueError("Нужен непустой список до 25 рациональных коэффициентов.")
    out = 0
    for i, v in enumerate(values):
        if type(v) not in (str, int) or not re.fullmatch(r"[+-]?\d+(?:/\d+)?", str(v)):
            raise ValueError("Коэффициенты: целые или строки вида '1/10'.")
        out += s.Rational(v) * R**i
    return out


def rational(value):
    if isinstance(value, list):
        return polynomial(value)
    if not isinstance(value, dict) or set(value) != {"num", "den"}:
        raise ValueError("Ожидается список коэффициентов или {num,den}.")
    den = polynomial(value["den"])
    if den == 0:
        raise ValueError("Нулевой знаменатель.")
    return clean(polynomial(value["num"]) / den)


def without_zero(poly):
    p = s.Poly(poly, R, domain=s.QQ)
    if not p.is_zero:
        while p.eval(0) == 0:
            p = p.exquo(s.Poly(R, R, domain=s.QQ))
    return p


@lru_cache(maxsize=4096)
def has_positive_root(poly):
    p = without_zero(poly)
    return p.is_zero or bool(p.count_roots(0, s.oo))


def regular(expr):
    _, den = s.fraction(clean(expr))
    return not has_positive_root(den)


def positive(expr):
    """Точное условие >0 на ВСЕЙ полуоси R>0, не сетка."""
    x = clean(expr)
    if not regular(x):
        return False
    num, _ = s.fraction(x)
    return not has_positive_root(num) and x.subs(R, 1) > 0


def nonzero(expr):
    x = clean(expr)
    num, _ = s.fraction(x)
    return regular(x) and not has_positive_root(num)


def at_zero(expr):
    return s.limit(clean(expr), R, 0, dir="+")


def finite(x):
    return x.is_finite is True


def cartesian(p):
    """Необходимая регулярность полярных функций в декартовом Ψ.
    Для рациональных функций аналитичность около нуля проверяется
    конечным пределом и чётностью после удаления известных R-факторов.
    """
    problems = []
    powers = {k: 0 for k in ("F", "ca", "ct", "cs", "cw", "U", "At", "As")}
    powers.update({k: 1 for k in ("dr", "er")})
    powers.update({k: 2 for k in ("Bt", "Bs", "dk", "ek")})
    powers.update({k: 3 for k in ("Ct", "Cs")})
    for k, n in powers.items():
        x = clean(p[k] / R**n)
        if not equal(x, x.subs(R, -R)) or not finite(at_zero(x)):
            problems.append(k)
    for a, b in (("At", "Bt"), ("As", "Bs")):
        # Изотропный вакуум U(1) допускает разность только O(R²).
        if not equal(at_zero(p[a]), at_zero(p[b] / R**2)):
            problems.append(a + "/" + b)
    return problems


def pd(mat):
    """Критерий Сильвестра, точный на R>0."""
    return all(positive(clean(mat[:i, :i].det()))
               for i in range(1, mat.rows + 1))


def complete(p):
    result = {k: clean(s.sympify(p[k])) for k in FIELDS}
    result["FR"] = s.diff(result["F"], R)
    result.update(hr=s.S.Zero, hk=s.S.Zero)
    return result


def from_json(row):
    if set(row) != {"name", "coefficients"}:
        raise ValueError("Кандидат: {name,coefficients}.")
    c = row["coefficients"]
    if set(c) != set(FIELDS):
        raise ValueError("Нужны ровно: " + ", ".join(FIELDS))
    return row["name"], complete({k: rational(v) for k, v in c.items()})


def make_double(F, er=0, ek=0, As=-1, Bs=-R**2, Cs=0):
    """Контроли I014, не самостоятельное физическое решение."""
    F, er, ek, As, Bs, Cs = map(s.sympify, (F, er, ek, As, Bs, Cs))
    FR = s.diff(F, R)
    x = s.Matrix([2*FR-er, -ek])
    z = s.Matrix([FR, 0])
    Ps = -s.Matrix([[As, Cs], [Cs, Bs]])
    Pt = Ps - x*x.T/F + (z*x.T+x*z.T)/F
    return complete(dict(F=F, ca=0, ct=-8*F/3, cs=4*F, cw=2*F,
                         At=Pt[0, 0], Bt=Pt[1, 1], Ct=Pt[0, 1],
                         As=As, Bs=Bs, Cs=Cs, dr=er-4*FR, dk=ek,
                         er=er, ek=ek, U=R**2/2))


def regular_family(F, ca, er, ek):
    pars = dict(make_double(F, er, ek), ca=ca)
    x = full_symbol()
    syms = x["coeff"]
    for key, expr in common_cone_conditions().items():
        pars[str(key)] = clean(expr.subs({syms[k]: v for k, v in pars.items()
                                         if k in syms}, simultaneous=True))
    return complete(pars)


def scan_families():
    """Конструктивная сетка по свободным функциям; каждый отбор точен по R."""
    for a in (s.S.Zero, s.Rational(1, 10)):
        F = 1+a*R**2
        for mix in (s.S.Zero, s.Rational(1, 10)):
            er, ek = mix*R, mix*R**2/2
            for kind, ca in (("double", 0), ("regular_const", F/5),
                             ("regular_vac_zero", F*R**2/(5*(1+R**2)))):
                name = f"scan_F{a}_e{mix}_{kind}"
                p = make_double(F, er, ek) if kind == "double" else regular_family(F, ca, er, ek)
                yield name, p


def controls():
    minimal = make_double(1)
    coupled = make_double(1+R**2/10, R/10, R**2/20)
    bad_cone = {**minimal, "At": s.Integer(2), "Bt": 2*R**2}
    bad_energy = make_double(1, As=1, Bs=R**2)
    bad_constraint = {**minimal, "dr": R}
    # Поздний полюс пропускается любой сеткой, не проверяющей R=101.
    bad_pole = {**minimal, "U": R**2/(R**2-101**2)**2}
    # Конус согласуется лишь при R=1; проверяем тождество, а не одну точку.
    bad_identity = {**minimal, "At": 1+R**2*(R**2-1)}
    yield from [("I014_minimal", minimal), ("I014_mixed", coupled),
                ("bad_cone", bad_cone), ("bad_energy", bad_energy),
                ("bad_constraint", bad_constraint), ("bad_pole", bad_pole),
                ("bad_identity", bad_identity)]
    x = full_symbol()
    c = x["coeff"]
    pars = dict(minimal, ca=s.Rational(1, 5))
    for key, expr in common_cone_conditions().items():
        pars[str(key)] = clean(expr.subs({c[k]: v for k, v in pars.items()
                                         if k in c}, simultaneous=True))
    yield "regular_common_cone", complete(pars)


def evaluate(name, p):
    gates = {}

    def put(key, verdict, detail=""):
        gates[key] = dict(status=verdict, detail=detail)

    result = dict(name=name, gates=gates)
    if any(not regular(v) for v in p.values()):
        put("regular_coefficients", "FAIL", "Полюс при R>0.")
        result["verdict"] = "REJECTED"
        return result
    put("regular_coefficients", "PASS")
    bad = cartesian(p)
    put("vacuum_cartesian", "FAIL" if bad else "PASS", ", ".join(bad))
    if bad:
        result["verdict"] = "REJECTED"
        return result
    F, ca, cs, ct, cw = [p[k] for k in ("F", "ca", "cs", "ct", "cw")]
    D = 2*cs + 3*ct
    tensor_ok = positive(F) and positive(cs-2*F) and equal(cs, 4*F)
    put("tensor", "PASS" if tensor_ok else "FAIL",
        "Две тензорные поляризации: положительная энергия, конус c=1.")
    if not tensor_ok:
        result["verdict"] = "REJECTED"
        return result

    if equal(ca) and equal(D):
        result["branch"] = "I014_double_constraint"
        compatible = equal(p["dr"], p["er"]-4*p["FR"]) and equal(p["dk"], p["ek"])
        put("two_material_components", "PASS" if compatible else "FAIL")
        if not compatible:
            result["verdict"] = "REJECTED"
            return result
        if not nonzero(cw-4*F):
            put("vector_constraint", "UNKNOWN", "Дополнительное вырождение.")
            result["verdict"] = "UNRESOLVED"
            return result
        put("vector_constraint", "PASS", "Нет свободной главной векторной волны.")
        x = s.Matrix([2*p["FR"]-p["er"], -p["ek"]])
        z = s.Matrix([p["FR"], 0])
        Pt = s.Matrix([[p["At"], p["Ct"]], [p["Ct"], p["Bt"]]])
        Ps = -s.Matrix([[p["As"], p["Cs"]], [p["Cs"], p["Bs"]]])
        K = matrix_clean(Pt + 3*x*x.T/(4*F))
        G = matrix_clean(Ps - x*x.T/(4*F) + (z*x.T+x*z.T)/F)
    elif nonzero(ca) and nonzero(D):
        result["branch"] = "regular_A2"
        aux_ok = positive(ca)
        put("vector_kinetic", "PASS" if aux_ok else "FAIL")
        vector_g = clean((2*F*cs/(cs-2*F)-cw)/2)
        put("vector_cone", "PASS" if equal(vector_g, ca) else "FAIL")
        if not aux_ok:
            result["verdict"] = "REJECTED"
            return result
        x, _, K, G = scalar_blocks()
        vals = {x["coeff"][k]: v for k, v in p.items() if k in x["coeff"]}
        K = matrix_clean(K.subs(vals, simultaneous=True))
        G = matrix_clean(G.subs(vals, simultaneous=True))
        put("mode_count", "INFO", "7 главных мод; физическая допустимость лишних не установлена.")
    else:
        put("constraint_rank", "UNKNOWN", "Необработанное или меняющееся вырождение.")
        result["verdict"] = "UNRESOLVED"
        return result

    put("kinetic", "PASS" if pd(K) else "FAIL")
    put("gradient", "PASS" if pd(G) else "FAIL")
    same = matrix_clean(K-G) == s.zeros(K.rows)
    put("common_cone", "PASS" if same else "FAIL",
        "Точное K−G=0 при всех R>0.")
    if any(v["status"] == "FAIL" for v in gates.values()):
        result["verdict"] = "REJECTED"
        return result

    weak_ca = equal(at_zero(ca))
    put("author_weak_functional", "PASS_NECESSARY" if weak_ca else "MISMATCH",
        "I019: ca(0)=0 необходимо для принятого полного слабого функционала, "
        "не для любой иной слабой динамики.")
    # В вакууме этого ограниченного гладкого класса I015 даёт точное
    # риччи-плоское решение с положительной Θ и двумя асимптотическими концами.
    # Не путать его с динамическим образованием горизонта звезды.
    vacuum = (equal(at_zero(p["U"])) and positive(F)
              and at_zero(F) > 0 and equal(at_zero(ca))
              and equal(at_zero(cs), 4*at_zero(F))
              and equal(at_zero(ct), -8*at_zero(F)/3))
    if vacuum:
        put("vacuum_trapping", "COUNTEREXAMPLE",
            "I015: точный запирающий вакуум, два асимптотических конца.")
    else:
        put("vacuum_trapping", "UNKNOWN", "Для этого вакуума нужен новый вывод.")
    for key in ("nonlinear_constraints", "weak_field_observables",
                "finite_source_global_escape", "nonlinear_initial_value"):
        put(key, "NOT_TESTED", "Нужен нелинейный оператор и связанные решения кандидата.")
    result["verdict"] = ("TRAPPED_VACUUM" if vacuum else
                         "PASS_LOCAL" if weak_ca else "WEAK_FUNCTIONAL_MISMATCH")
    return result


def run_module(path, timeout):
    module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    start = time.monotonic()
    try:
        out = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q",
                              "-p", "no:cacheprovider", "--disable-warnings", str(path)],
                             cwd=ROOT, text=True, capture_output=True, timeout=timeout,
                             env={**os.environ, "OPENBLAS_NUM_THREADS": "1",
                                  "OMP_NUM_THREADS": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                                  "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "background"),
                                       os.environ.get("PYTHONPATH", "")])})
        log = out.stdout + out.stderr
        counts = {k: int(n) for n, k in re.findall(
            r"(\d+) (passed|failed|skipped|error(?:s)?)\b", log.splitlines()[-1] if log.splitlines() else "")}
        passed = counts.get("passed", 0)
        return dict(module=module, status="PASS" if out.returncode == 0 and passed else "FAIL",
                    tests=passed+counts.get("failed", 0)+counts.get("error", 0)+counts.get("errors", 0),
                    passed_tests=passed,
                    seconds=round(time.monotonic()-start, 3),
                    detail=log[-3000:] if out.returncode or not passed else "")
    except subprocess.TimeoutExpired:
        return dict(module=module, status="TIMEOUT", tests=0,
                    seconds=round(time.monotonic()-start, 3))


def regressions(jobs, timeout):
    files = sorted((ROOT / "background").glob("*_tests.py"))
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        rows = list(ex.map(lambda p: run_module(p, timeout), files))
    return dict(modules=len(rows), tests=sum(r["tests"] for r in rows),
                passed=sum(r["status"] == "PASS" for r in rows),
                passed_tests=sum(r.get("passed_tests", 0) for r in rows), results=rows,
                scope="Проверки формул авторских ветвей, не тесты произвольного кандидата.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, help="JSON-массив кандидатов")
    ap.add_argument("--mass-barrier",action="store_true",help="I029: точная сферическая массовая связь и нулевой поток")
    ap.add_argument("--joint-tensor-candidate", type=Path, help="I028: JSON-массив [λ,m,ν,n]")
    ap.add_argument("--joint-tensor", action="store_true", help="I028: согласованная кинетика и кривизна, вторичные связи")
    ap.add_argument("--scan", action="store_true", help="Проверить 12 семейств из свободных функций общего конуса")
    ap.add_argument("--nonlinear", action="store_true", help="Проверить нелинейные связи, конечную массу и лучи в сильном поле")
    ap.add_argument("--collapse", action="store_true", help="Глобальные начальные связи и конечная совместная эволюция I027")
    ap.add_argument("--on-shell", action="store_true", help="Решить собственные стационарные уравнения, I026")
    ap.add_argument("--vacuum-candidate", type=Path, help="JSON-массив полиномов P(K,A²), I025")
    ap.add_argument("--vacuum-response", action="store_true", help="Точный отбор нелинейного вакуумного P(K,A²) I025")
    ap.add_argument("--evolve", action="store_true", help="Прогнать совместную эволюцию автора с лучами на двух сетках")
    ap.add_argument("--regressions", action="store_true", help="Параллельно запустить все background/*_tests.py")
    ap.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 6))
    ap.add_argument("--timeout", type=int, default=180, help="секунды на модуль тестов")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.jobs < 1 or args.timeout < 1:
        ap.error("jobs/timeout должны быть положительными")
    start = time.monotonic()
    candidates = ([from_json(x) for x in json.loads(args.candidate.read_text())]
                  if args.candidate else ([] if (args.vacuum_response or args.vacuum_candidate or args.on_shell or args.collapse or args.joint_tensor or args.joint_tensor_candidate or args.mass_barrier) and not (args.scan or args.nonlinear) else list(controls())))
    if args.scan:
        candidates.extend(scan_families())
    rows = []
    for name, p in candidates:
        try:
            row = evaluate(name, p)
            if args.nonlinear:
                from сильное_поле import nonlinear_stage
                row["nonlinear"] = nonlinear_stage(p, row)
            rows.append(row)
        except (ValueError, TypeError, ArithmeticError, NotImplementedError) as exc:
            rows.append(dict(name=name, verdict="UNRESOLVED", error=str(exc)))
    report = dict(candidates=rows)
    if args.vacuum_response or args.vacuum_candidate or args.on_shell or args.collapse:
        from вакуумный_отклик import families, phase_reference, polynomial, diagnose
        batch=([(str(x["name"]),polynomial(x)) for x in json.loads(args.vacuum_candidate.read_text())]
               if args.vacuum_candidate else families())
        results=[]
        for name,p in batch:
            result=dict(name=name,**diagnose(p))
            if args.on_shell:
                from стационарный_отклик import verify
                result["on_shell"]=verify(p)
            if args.collapse:
                from динамический_отклик import collapse_check
                result["collapse"]=collapse_check(p)
            results.append(result)
        report["vacuum_response"]=results
        report["phase_reference"] = phase_reference()
    if args.mass_barrier:
        from массовый_барьер import scan
        report["mass_barrier"]=scan()
    if args.joint_tensor or args.joint_tensor_candidate:
        from согласованный_тензор import scan
        report["joint_tensor"]=scan(json.loads(args.joint_tensor_candidate.read_text()) if args.joint_tensor_candidate else None)
    if args.evolve:
        from сильное_поле import evolving_reference_batch
        report["evolving_reference"] = evolving_reference_batch()
    if args.nonlinear:
        from collections import Counter
        report["nonlinear_summary"] = dict(Counter(
            x.get("nonlinear", {}).get("status", "UNRESOLVED") for x in rows))
    if args.regressions:
        report["regressions"] = regressions(args.jobs, args.timeout)
    report["seconds"] = round(time.monotonic()-start, 3)
    blob = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(blob+"\n", encoding="utf8")
    print(blob)
    if args.evolve and report["evolving_reference"]["numerical_check"] != "PASS":
        return 1
    if args.candidate:
        return int(any(x["verdict"] not in ("PASS_LOCAL",) for x in rows)
                   or (args.regressions and report["regressions"]["passed"] != report["regressions"]["modules"]))
    return int(args.regressions and report["regressions"]["passed"] != report["regressions"]["modules"])


if __name__ == "__main__":
    raise SystemExit(main())
