#!/usr/bin/env python3
"""Переход от реберных к узловым импульсам в staggered-схеме."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def assembly_matrix(sites: int, dx: float = 1.0) -> np.ndarray:
    """p_node[i] = dx/2 * (P_edge[i-1] + P_edge[i])."""
    matrix = np.zeros((sites, sites))
    for i in range(sites):
        matrix[i, i] += dx / 2.0
        matrix[i, (i - 1) % sites] += dx / 2.0
    return matrix


def analyze_component(sites: int) -> dict[str, Any]:
    matrix = assembly_matrix(sites)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-10))
    null_vector = np.array([(-1.0) ** i for i in range(sites)])
    null_residual = float(np.linalg.norm(matrix @ null_vector))
    return {
        "sites": sites,
        "assembly_rank": rank,
        "assembly_dimension": sites,
        "rank_deficiency": sites - rank,
        "minimum_singular_value": float(np.min(singular_values)),
        "checkerboard_null_residual": null_residual,
        "invertible": rank == sites,
        "status": "node_edge_map_invertible" if rank == sites else "node_edge_map_checkerboard_singular",
    }


def analyze(sites: int) -> dict[str, Any]:
    components = {name: analyze_component(sites) for name in ("a", "R", "s")}
    return {
        "sites": sites,
        "components": components,
        "all_components_invertible": all(item["invertible"] for item in components.values()),
        "checkerboard_mode_present": any(item["rank_deficiency"] for item in components.values()),
        "interpretation": "при чётном числе узлов чередующаяся реберная мода не видна узловым импульсам",
        "limitations": [
            "периодическое кольцо",
            "анализ относится к линейной сборке импульсов, не к полной алгебре связей",
            "удаление checkerboard-моды требует изменения схемы или дополнительных связей",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_edge_to_node_momentum_report.json")
    args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 6, 8, 16)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
