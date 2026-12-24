#!/usr/bin/env python3
"""Проверка взвешенной сборки реберных импульсов без checkerboard-моды."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def weighted_assembly_matrix(sites: int, weight: float = 0.75, dx: float = 1.0) -> np.ndarray:
    if not 0.0 < weight < 1.0:
        raise ValueError("вес должен лежать между 0 и 1")
    matrix = np.zeros((sites, sites))
    for i in range(sites):
        matrix[i, i] += dx * weight
        matrix[i, (i - 1) % sites] += dx * (1.0 - weight)
    return matrix


def analyze(sites: int, weight: float = 0.75) -> dict[str, Any]:
    matrix = weighted_assembly_matrix(sites, weight)
    rank = int(np.linalg.matrix_rank(matrix, tol=1e-10))
    values = np.linalg.svd(matrix, compute_uv=False)
    checkerboard = np.array([(-1.0) ** i for i in range(sites)])
    return {
        "sites": sites,
        "weight": weight,
        "rank": rank,
        "dimension": sites,
        "minimum_singular_value": float(np.min(values)),
        "checkerboard_image_norm": float(np.linalg.norm(matrix @ checkerboard)),
        "invertible": rank == sites,
        "status": "weighted_edge_node_map_regular" if rank == sites else "weighted_map_singular",
        "interpretation": "асимметричное размещение устраняет чередующуюся нулевую моду, но требует проверки симметрий и предела к непрерывной схеме",
        "limitations": [
            "весовая схема пока является кандидатной модификацией",
            "нужно вывести её из staggered-действия, а не только изменить матрицу сборки",
            "замыкание пуассоновых скобок не проверено",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "результаты" / "theta_psi_weighted_edge_assembly_report.json")
    args = parser.parse_args()
    report = {str(n): analyze(n) for n in (4, 6, 8, 16)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
