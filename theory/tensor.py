# -*- coding: utf-8 -*-
"""
Tensor-sector bookkeeping.

Conditional baseline (optical response):
- A single universal index n(θ) induces an effective (optical) metric \tilde g.
- The low-energy universal response includes an Einstein–Hilbert term for \tilde g,
  is assumed and yields two transverse-traceless polarizations with luminal speed:
  c_T = 1. On FRW backgrounds the TT equation reads (in conformal time):
    h''_{ij} + 2 ℋ h'_{ij} + k^2 h_{ij} = 0.

This module keeps a minimal API (c_T^2, optional damping) so downstream code
has a single place to query tensor properties if/when the sector is extended.
"""
from dataclasses import dataclass


@dataclass
class TensorProps:
    c_T2: float = 1.0  # gravitational-wave speed squared
    nu: float = 0.0    # running/attenuation parameter (unused placeholder)
    derived_from_theta_psi: bool = False
    status: str = "assumed_eh_completion"


def tensor_properties() -> TensorProps:
    """Return properties of the assumed effective tensor completion."""
    return TensorProps()
