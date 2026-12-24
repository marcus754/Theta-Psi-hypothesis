"""Фазовое действие Ψ, восстановленное из баротропного уравнения состояния."""

import sympy as sp


def generic_polytrope():
    n, mass, stiffness, gamma = sp.symbols(
        "n m K gamma", positive=True, finite=True,
    )
    energy = mass*n+stiffness*n**gamma/(gamma-1)
    chemical = sp.diff(energy, n)
    pressure = sp.simplify(n*chemical-energy)
    reconstructed = sp.solve(
        sp.Eq(sp.Symbol("h", positive=True), chemical), n,
    )
    return {
        "n": n,
        "mass": mass,
        "stiffness": stiffness,
        "gamma": gamma,
        "energy": energy,
        "chemical": chemical,
        "pressure": pressure,
        "reconstructed_density": reconstructed,
    }


def causal_quadratic_polytrope():
    h, mass, stiffness = sp.symbols("h m K", positive=True, finite=True)
    density = (h-mass)/(2*stiffness)
    pressure = (h-mass)**2/(4*stiffness)
    energy = sp.factor(h*density-pressure)
    sound_speed_squared = sp.factor(
        sp.diff(pressure, h)/sp.diff(energy, h),
    )
    return {
        "h": h,
        "mass": mass,
        "stiffness": stiffness,
        "density": density,
        "pressure": pressure,
        "energy": energy,
        "sound_speed_squared": sound_speed_squared,
        "surface_pressure": sp.simplify(pressure.subs(h, mass)),
        "surface_density": sp.simplify(density.subs(h, mass)),
    }


def joint_phase_block():
    f, p, w, phi_t, phi_r, c = sp.symbols(
        "f p w phi_t phi_r c", positive=True, finite=True,
    )
    mass, stiffness = sp.symbols("m K", positive=True, finite=True)
    transported_phase = phi_t-w*phi_r
    phase_norm = transported_phase**2/(p/f)**2-c**2*phi_r**2/f**4
    chemical = sp.sqrt(phase_norm)
    pressure = (chemical-mass)**2/(4*stiffness)
    measure = p*f**5
    lagrangian = measure*pressure
    phase_momentum = sp.diff(lagrangian, phi_t)
    phase_radial_derivative = sp.diff(lagrangian, phi_r)
    number_density = (chemical-mass)/(2*stiffness)
    expected_momentum = sp.simplify(
        measure*number_density*transported_phase
        /(chemical*(p/f)**2)
    )
    expected_radial_derivative = sp.simplify(
        -measure*number_density/chemical
        *(w*transported_phase/(p/f)**2+c**2*phi_r/f**4)
    )
    sources = {
        "f": sp.diff(lagrangian, f),
        "p": sp.diff(lagrangian, p),
        "w": sp.diff(lagrangian, w),
    }
    lorentz_factor = f*transported_phase/(p*chemical)
    energy_density = (
        chemical*number_density*lorentz_factor**2-pressure
    )
    source_identities = {
        "energy": sp.simplify(sources["p"]+f**5*energy_density),
        "flux": sp.simplify(
            sources["w"]+f**6*number_density*lorentz_factor*phi_r
        ),
    }
    variables = {"f": f, "p": p, "w": w}
    reciprocity = {
        name: sp.simplify(
            sp.diff(phase_momentum, variable)
            -sp.diff(source, phi_t)
        )
        for (name, source), variable in zip(sources.items(), variables.values())
    }
    return {
        "phase_norm": phase_norm,
        "chemical": chemical,
        "pressure": pressure,
        "measure": measure,
        "lagrangian": lagrangian,
        "phase_momentum": phase_momentum,
        "phase_radial_derivative": phase_radial_derivative,
        "number_density": number_density,
        "current_identities": {
            "time": sp.simplify(phase_momentum-expected_momentum),
            "radial": sp.simplify(
                phase_radial_derivative-expected_radial_derivative
            ),
        },
        "sources": sources,
        "source_identities": source_identities,
        "reciprocity": reciprocity,
        "symbols": {
            "f": f, "p": p, "w": w, "phi_t": phi_t,
            "phi_r": phi_r, "c": c, "mass": mass,
            "stiffness": stiffness,
        },
    }


if __name__ == "__main__":
    print("Общий политроп:", generic_polytrope())
    print("Причинный политроп gamma=2:", causal_quadratic_polytrope())
    result = joint_phase_block()
    print("Фазовая норма:", result["phase_norm"])
    print("Взаимность вариаций:", result["reciprocity"])
