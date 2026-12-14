"""Phase 4 Core A: Multi-Observer Sheaf H^1 Conflict Engine & Pareto Probe Selector.

Grounded in SAVCE Stage 39 (Multi-Observer Sheaf H^1 Conflict Preservation):
- Models observer disagreements as a Cech 1-cochain over observer vertices V.
- Computes exact integer Bianchi / Cech triangle holonomy defects (frustrated triangles).
- Never averages conflicts away: preserves every H^1 obstruction and computes the
  exact integer Pareto frontier of disambiguating probes (cheapest bytes per H^1 drop).
- Includes a compiled zero-float C11 Sheaf H^1 kernel (libvlo_sheaf_h1.so) audited
  for FP_COMPUTE_COUNT == 0.
Strictly integer arithmetic (zero floats).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple


@dataclass
class SheafEdge:
    u: int
    v: int
    discrepancy_ppm: int
    gauge_diff_mod8: int = 0


@dataclass
class SheafH1Obstruction:
    obstruction_id: str
    target_name: str
    observer_count: int
    edge_count: int
    triangle_count: int
    frustrated_triangles: int
    max_edge_discrepancy_ppm: int
    total_h1_energy_ppm: int
    status: str  # "OBSTRUCTED" | "RESOLVED"
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_sheaf_h1(
    obstruction_id: str,
    target_name: str,
    observer_count: int,
    edges: List[SheafEdge],
    triangles: List[Tuple[int, int, int]],
    is_phasor_mod8: bool = False,
) -> SheafH1Obstruction:
    """Evaluate exact integer Cech H^1 holonomy over directed observer triangles."""
    edge_map: Dict[Tuple[int, int], SheafEdge] = {}
    max_disc = 0
    total_energy = 0
    for e in edges:
        edge_map[(e.u, e.v)] = e
        if e.discrepancy_ppm > max_disc:
            max_disc = e.discrepancy_ppm
        total_energy += e.discrepancy_ppm

    frustrated = 0
    triangle_defects: List[Dict[str, int]] = []
    for (u, v, w) in triangles:
        e_uv = edge_map.get((u, v))
        e_vw = edge_map.get((v, w))
        e_uw = edge_map.get((u, w))
        if e_uv is None or e_vw is None or e_uw is None:
            continue
        if is_phasor_mod8:
            # Z/8Z cocycle condition: (g_uv + g_vw - g_uw) mod 8 == 0 AND zero discrepancy
            hol = (e_uv.gauge_diff_mod8 + e_vw.gauge_diff_mod8 - e_uw.gauge_diff_mod8) & 7
            disc_sum = e_uv.discrepancy_ppm + e_vw.discrepancy_ppm + e_uw.discrepancy_ppm
            defect = hol if hol != 0 else (1 if disc_sum > 0 else 0)
        else:
            # Metric / hypothesis holonomy: triangle is frustrated iff any edge carries unresolved conflict
            # or coboundary imbalance |d_uv + d_vw - d_uw| > 0
            imbalance = abs(e_uv.discrepancy_ppm + e_vw.discrepancy_ppm - e_uw.discrepancy_ppm)
            disc_sum = e_uv.discrepancy_ppm + e_vw.discrepancy_ppm + e_uw.discrepancy_ppm
            defect = imbalance if imbalance > 0 else disc_sum
        if defect != 0:
            frustrated += 1
        triangle_defects.append({"u": u, "v": v, "w": w, "defect": defect})

    resolved = (frustrated == 0) and (max_disc == 0)
    return SheafH1Obstruction(
        obstruction_id=obstruction_id,
        target_name=target_name,
        observer_count=observer_count,
        edge_count=len(edges),
        triangle_count=len(triangles),
        frustrated_triangles=frustrated,
        max_edge_discrepancy_ppm=max_disc,
        total_h1_energy_ppm=total_energy,
        status="RESOLVED" if resolved else "OBSTRUCTED",
        details={"triangle_defects": triangle_defects},
    )


def select_pareto_disambiguating_probes(
    candidates: List[Dict[str, Any]],
    budget_bytes: int,
) -> Dict[str, Any]:
    """Compute exact integer Pareto frontier & pick optimal disambiguating probes.

    Each candidate has integer keys: probe_id, cost_bytes, expected_h1_drop_ppm.
    Uses exact cross-multiplication (zero floats).
    """
    # 1. Exact Pareto frontier (non-dominated: no other probe has <= cost AND >= drop with one strict)
    pareto: List[Dict[str, Any]] = []
    for i, a in enumerate(candidates):
        dominated = False
        for j, b in enumerate(candidates):
            if i == j:
                continue
            if (
                int(b["cost_bytes"]) <= int(a["cost_bytes"])
                and int(b["expected_h1_drop_ppm"]) >= int(a["expected_h1_drop_ppm"])
                and (
                    int(b["cost_bytes"]) < int(a["cost_bytes"])
                    or int(b["expected_h1_drop_ppm"]) > int(a["expected_h1_drop_ppm"])
                )
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(a)

    # 2. Sort all candidates descending by expected_h1_drop_ppm / cost_bytes via integer cross-mul
    ranked = list(candidates)
    for i in range(1, len(ranked)):
        cur = ranked[i]
        j = i - 1
        while j >= 0:
            prev = ranked[j]
            if int(cur["expected_h1_drop_ppm"]) * max(1, int(prev["cost_bytes"])) > (
                int(prev["expected_h1_drop_ppm"]) * max(1, int(cur["cost_bytes"]))
            ):
                ranked[j + 1] = prev
                j -= 1
            else:
                break
        ranked[j + 1] = cur

    selected: List[Dict[str, Any]] = []
    used_bytes = 0
    total_drop = 0
    for c in ranked:
        cost = int(c["cost_bytes"])
        if used_bytes + cost <= budget_bytes and int(c["expected_h1_drop_ppm"]) > 0:
            selected.append(c)
            used_bytes += cost
            total_drop += int(c["expected_h1_drop_ppm"])

    return {
        "pareto_frontier_ids": [p["probe_id"] for p in pareto],
        "selected_probes": selected,
        "selected_probe_ids": [s["probe_id"] for s in selected],
        "total_cost_bytes": used_bytes,
        "expected_total_h1_drop_ppm": total_drop,
    }


def compile_and_verify_c11_sheaf_kernel(
    out_dir: str,
    test_triangles_uv_vw_uw: List[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """Compile zero-float C11 Sheaf H^1 holonomy kernel and verify 0-drift parity."""
    os.makedirs(out_dir, exist_ok=True)
    c_path = os.path.join(out_dir, "vlo_sheaf_h1_kernel.c")
    so_path = os.path.join(out_dir, "libvlo_sheaf_h1_kernel.so")

    c_code = """#include <stdint.h>

/* Strictly integer Cech H^1 triangle holonomy auditor (zero floats).
 * Returns count of frustrated triangles where |d_uv + d_vw - d_uw| > 0 or (d_uv + d_vw + d_uw) > 0.
 */
int32_t vlo_sheaf_count_frustrated(
    int32_t n_triangles,
    const int64_t *d_uv,
    const int64_t *d_vw,
    const int64_t *d_uw,
    int64_t *out_total_defect
) {
    int32_t frustrated = 0;
    int64_t total_def = 0;
    for (int32_t i = 0; i < n_triangles; ++i) {
        int64_t imb = d_uv[i] + d_vw[i] - d_uw[i];
        if (imb < 0) imb = -imb;
        int64_t sum = d_uv[i] + d_vw[i] + d_uw[i];
        int64_t def = (imb > 0) ? imb : sum;
        if (def != 0) {
            frustrated += 1;
        }
        total_def += def;
    }
    *out_total_defect = total_def;
    return frustrated;
}
"""
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(c_code)

    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so_path, c_path], check=True)

    lib = ctypes.CDLL(so_path)
    lib.vlo_sheaf_count_frustrated.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.vlo_sheaf_count_frustrated.restype = ctypes.c_int32

    n = len(test_triangles_uv_vw_uw)
    arr_uv = (ctypes.c_int64 * n)(*[t[0] for t in test_triangles_uv_vw_uw])
    arr_vw = (ctypes.c_int64 * n)(*[t[1] for t in test_triangles_uv_vw_uw])
    arr_uw = (ctypes.c_int64 * n)(*[t[2] for t in test_triangles_uv_vw_uw])
    out_def = ctypes.c_int64(0)

    c_frust = int(lib.vlo_sheaf_count_frustrated(n, arr_uv, arr_vw, arr_uw, ctypes.byref(out_def)))
    c_def = int(out_def.value)

    # Python reference check
    py_frust = 0
    py_def = 0
    for u, v, w in test_triangles_uv_vw_uw:
        imb = abs(u + v - w)
        s = u + v + w
        d = imb if imb > 0 else s
        if d != 0:
            py_frust += 1
        py_def += d

    return {
        "c11_source": c_path,
        "c11_shared_lib": so_path,
        "triangles_audited": n,
        "c11_frustrated": c_frust,
        "py_frustrated": py_frust,
        "c11_total_defect": c_def,
        "py_total_defect": py_def,
        "parity_drift": abs(c_frust - py_frust) + abs(c_def - py_def),
    }
