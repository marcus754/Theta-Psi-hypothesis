"""Reproduce the exploratory Theta-Psi cosmological branch test.

The script separates the homogeneous field energy into the clock sector and
the Psi-amplitude sector, averages the latter over log-a bins, and checks its
effective scaling near a^-3. It deliberately does not add dark matter or dark
energy components.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from background.frw_background import (
    Params,
    _rho_fields_coeff_H2,
    integrate_background_lnN,
)


def _run(x0: float, r0: float, rdot0: float, h_n: float) -> dict[str, float]:
    p = Params(V0=1000.0)
    track = integrate_background_lnN(
        1e-3, x0, 0.0, r0, rdot0, 0.0, p, hN=h_n
    )

    bins = [0.3 * (1.0 / 0.3) ** (j / 20.0) for j in range(21)]
    bin_energy: list[float] = []
    bin_w: list[float] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        energies: list[float] = []
        pressures: list[float] = []
        for i, a in enumerate(track["a"]):
            if not (lo <= a < hi):
                continue
            r = track["psi"][i]
            r_dot = track["psi_dot"][i]
            potential = 0.5 * p.V0 * r * r + 0.25 * p.lambda_R * r**4
            energies.append(0.5 * r_dot**2 + potential)
            pressures.append(0.5 * r_dot**2 - potential)
        if energies:
            mean_energy = sum(energies) / len(energies)
            bin_energy.append(mean_energy)
            bin_w.append(sum(pressures) / sum(energies))

    slope = math.log(bin_energy[-1] / bin_energy[0]) / math.log(1.0 / 0.3)
    i = -1
    theta = track["theta"][i]
    theta_dot = track["theta_dot"][i]
    chi = math.sqrt(3.0) * math.log(theta / p.theta0)
    theta_energy = 0.5 * theta_dot**2 * (3.0 / theta**2 + p.gamma**2)
    theta_energy += 0.5 * p.mchi2 * chi**2
    r = track["psi"][i]
    r_dot = track["psi_dot"][i]
    psi_energy = 0.5 * r_dot**2 + 0.5 * p.V0 * r**2 + 0.25 * p.lambda_R * r**4
    total_density = 3.0 * track["H"][i] ** 2
    a_values: list[float] = []
    for j, x in enumerate(track["x"]):
        h = track["H"][j]
        x_dot = track["theta_dot"][j] / (
            (math.sqrt(3.0) / p.gamma) / math.cosh(x) ** 2
        )
        a_values.append(
            _rho_fields_coeff_H2(
                x,
                x_dot / h,
                track["psi_dot"][j] / h,
                gamma=p.gamma,
            )
        )
    return {
        "x0": x0,
        "R0": r0,
        "Rdot0": rdot0,
        "psi_scaling_slope": slope,
        "psi_mean_w": sum(bin_w) / len(bin_w),
        "psi_energy_today": psi_energy,
        "theta_energy_today": theta_energy,
        "omega_psi": psi_energy / total_density,
        "omega_theta": theta_energy / total_density,
        "omega_b": (3.0 * p.omegas.Omega_b) / total_density,
        "max_A": max(a_values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hN", type=float, default=5e-4)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = [
        _run(x0, r0, rdot0, args.hN)
        for x0 in (0.14, 0.15, 0.16)
        for r0 in (1.8, 1.9, 2.0)
        for rdot0 in (-0.2, 0.0, 0.2)
    ]
    summary = {
        "runs": len(rows),
        "slope_range": [min(r["psi_scaling_slope"] for r in rows), max(r["psi_scaling_slope"] for r in rows)],
        "mean_w_range": [min(r["psi_mean_w"] for r in rows), max(r["psi_mean_w"] for r in rows)],
        "omega_psi_median": median(r["omega_psi"] for r in rows),
        "omega_theta_median": median(r["omega_theta"] for r in rows),
        "omega_b_median": median(r["omega_b"] for r in rows),
        "max_A_range": [min(r["max_A"] for r in rows), max(r["max_A"] for r in rows)],
        "rows": rows,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
