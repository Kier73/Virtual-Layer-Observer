"""Live Phase 4 E2E Testbed: Active Sheaf H^1 Explorer & Autonomous Internet Navigator."""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vl_observer.contracts import canonical_sha256, contains_float_value
from vl_observer.phase3_translator.certifier import (
    audit_binary_fp_compute_count,
    audit_python_ast_zero_float,
)
from vl_observer.phase4_explorer.active_explorer_loop import (
    run_autonomous_internet_navigation,
    run_signal8_regime_shift_h1,
    run_symbolic_refutation_h1,
)
from vl_observer.phase4_explorer.sheaf_h1_engine import compile_and_verify_c11_sheaf_kernel


def main() -> int:
    build_dir = os.path.join(ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)

    # 1. Full Day-0 SAVCE AST zero-float audit across Phases 1-4
    ast_audit = audit_python_ast_zero_float(os.path.join(ROOT, "vl_observer"))
    ast_violations = int(ast_audit["violation_count"])

    # 2. Compile & audit native zero-float C11 Sheaf H^1 holonomy kernel
    sample_tris = [(500_000, 0, 500_000), (0, 0, 0), (1_000_000, 0, 1_000_000), (0, 0, 0)]
    c11_sheaf = compile_and_verify_c11_sheaf_kernel(build_dir, sample_tris)
    sheaf_insns, sheaf_fp = audit_binary_fp_compute_count(c11_sheaf["c11_shared_lib"])
    c11_sheaf["objdump_total_insns"] = sheaf_insns
    c11_sheaf["fp_compute_count"] = sheaf_fp

    # 3. Experiment 1: Autonomous Internet Navigation across 3 live unseen HF models
    internet_nav = run_autonomous_internet_navigation(build_dir, ast_violations)

    # 4. Experiment 2: Physical Signal8 mid-stream regime shift (lag == 0) & auto-recompile
    signal8_shift = run_signal8_regime_shift_h1(build_dir, ast_violations)

    # 5. Experiment 3: Symbolic linear-prior refutation -> Kempner Carleman auto-escalation
    symbolic_refute = run_symbolic_refutation_h1(build_dir, ast_violations)

    all_passed = (
        ast_violations == 0
        and sheaf_fp == 0
        and c11_sheaf["parity_drift"] == 0
        and internet_nav["models_discovered"] == 3
        and internet_nav["h1_obstructions_resolved"] == 3
        and all(m["capsule_status"] == "CERTIFIED" for m in internet_nav["models"])
        and signal8_shift["detection_lag"] == 0
        and signal8_shift["h1_post_frustrated"] == 0
        and signal8_shift["capsule_status"] == "CERTIFIED"
        and symbolic_refute["h1_post_frustrated"] == 0
        and symbolic_refute["verify_1e6_bit_err"] == 0
        and symbolic_refute["capsule_status"] == "CERTIFIED"
    )

    receipt = {
        "schema": "VLO_PHASE_4_SHEAF_H1_EXPLORER_RECEIPT_V1",
        "all_passed": all_passed,
        "ast_zero_float_audit": ast_audit,
        "c11_sheaf_h1_kernel": c11_sheaf,
        "experiment_1_internet_navigation": internet_nav,
        "experiment_2_signal8_regime_shift": signal8_shift,
        "experiment_3_symbolic_refutation": symbolic_refute,
        "contains_float": False,
    }
    receipt["contains_float"] = contains_float_value(receipt)
    receipt["receipt_sha256"] = canonical_sha256(receipt)

    out_path = os.path.join(build_dir, "vlo_phase4_explorer_receipt.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    print(json.dumps({
        "all_passed": receipt["all_passed"],
        "contains_float": receipt["contains_float"],
        "ast_files_scanned": ast_audit["files_scanned"],
        "ast_violations": ast_violations,
        "c11_sheaf_kernel": {
            "insns": sheaf_insns,
            "fp_compute_count": sheaf_fp,
            "parity_drift": c11_sheaf["parity_drift"],
        },
        "internet_nav": {
            "models_discovered": internet_nav["models_discovered"],
            "total_remote_bytes": internet_nav["total_remote_bytes"],
            "total_probed_bytes": internet_nav["total_probed_bytes"],
            "aggregate_probe_fraction_ppm": internet_nav["aggregate_probe_fraction_ppm"],
            "total_seed_bytes": internet_nav["total_seed_bytes"],
            "aggregate_compression_ratio": internet_nav["aggregate_compression_ratio"],
            "h1_obstructions_resolved": internet_nav["h1_obstructions_resolved"],
            "models": internet_nav["models"],
        },
        "signal8_shift": signal8_shift,
        "symbolic_refute": symbolic_refute,
        "receipt_sha256": receipt["receipt_sha256"],
    }, indent=2))
    return 0 if (all_passed and not receipt["contains_float"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
