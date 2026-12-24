# -*- coding: utf-8 -*-
"""Local nondegeneracy criteria for the strong-field branch."""
from __future__ import annotations

import math
from typing import Iterable, Dict

from theory.optical_metric import canonical_clock_index_from_theta


def finite_branch_from_n_values(n_values: Iterable[float], *, eps: float = 1e-12) -> bool:
    """
    Return True if all sampled n are finite, positive and bounded away from zero.
    """
    vals = list(n_values)
    if not vals:
        return False
    for nv in vals:
        if not math.isfinite(nv):
            return False
        if nv < 1.0 - eps:
            return False
    return True


def finite_branch_from_theta(
    theta_values: Iterable[float],
    *,
    theta_scale: float = 1.0,
) -> Dict[str, float | bool | str]:
    """
    Evaluate the sampled local clock-factor condition.

    This cannot establish the absence of a global event horizon.
    """
    theta_vals = list(theta_values)
    if not theta_vals:
        return {
            "ok_finite_local_branch": False,
            "n_min": float("nan"),
            "n_peak": float("nan"),
            "n_peak_sample": float("nan"),
            "criterion_scope": "finite_sampled_local_branch",
        }
    try:
        n_vals = [
            canonical_clock_index_from_theta(th, theta_scale=theta_scale)
            for th in theta_vals
        ]
    except (TypeError, ValueError, OverflowError):
        return {
            "ok_finite_local_branch": False,
            "n_min": float("nan"),
            "n_peak": float("nan"),
            "n_peak_sample": float("nan"),
            "criterion_scope": "finite_sampled_local_branch",
        }
    ok = finite_branch_from_n_values(n_vals)
    return {
        "ok_finite_local_branch": ok,
        "n_min": min(n_vals) if n_vals else float("nan"),
        "n_peak": max(n_vals) if n_vals else float("nan"),
        "n_peak_sample": max(n_vals) if n_vals else float("nan"),
        "criterion_scope": "finite_sampled_local_branch",
    }
