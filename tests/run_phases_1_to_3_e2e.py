"""Live End-to-End Testbed for Virtual Layer Observer Phases 1-3.

Executes zero-hand-transcription observation, lifting, compilation, and
certification across four modalities:
  1. Unseen remote Hugging Face neural surface (Qwen/Qwen3-0.6B) via live HTTP 206
  2. Physical wavelength / Signal8 Z/8Z multi-mode wavefield across observer frames u=0, v=3
  3. Black-box Klimov-Shamir 32-bit T-function oracle via Kempner p-adic Carleman lifting (t=10^6 & t=10^18)
  4. Finite-state protocol quotient minimization + Semantic 5-adic genomic probing + Partition-Matroid acquisition

Writes a strictly-integer JSON receipt (contains_float == False) to /tmp/vl-observer/build/.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vl_observer.contracts import (
    canonical_sha256,
    contains_float_value,
)
from vl_observer.phase1_eyes.http206_surface_prober import observe_remote_safetensors
from vl_observer.phase1_eyes.signal8_wavelength import observe_wavelength_field
from vl_observer.phase1_eyes.symbolic_prober import klimov_shamir_oracle, observe_blackbox_tfunction
from vl_observer.phase1_eyes.semantic_genomic import observe_semantic_corpus
from vl_observer.phase2_reader.kempner_carleman import lift_kempner_carleman_from_oracle
from vl_observer.phase2_reader.quotient_surprise import (
    minimize_finite_quotient,
    partition_matroid_select,
)
from vl_observer.phase2_reader.signal8_lifter import lift_signal8_wavefield
from vl_observer.phase2_reader.shannon_tier_classifier import classify_remote_neural_surface
from vl_observer.phase3_translator.gtn_hybrid_emitter import emit_and_verify_gtn_hybrid_capsule
from vl_observer.phase3_translator.crn_c11_emitter import (
    emit_and_verify_kempner_carleman_twin,
    emit_and_verify_signal8_twin,
)
from vl_observer.phase3_translator.certifier import (
    audit_python_ast_zero_float,
    certify_capsule,
)


def main() -> int:
    build_dir = os.path.join(ROOT, "build")
    os.makedirs(build_dir, exist_ok=True)

    # 0. Day-0 SAVCE AST zero-float audit across entire vl_observer package
    ast_audit = audit_python_ast_zero_float(os.path.join(ROOT, "vl_observer"))
    ast_violations = int(ast_audit["violation_count"])

    # 1. LIVE UNSEEN REMOTE NEURAL SURFACE: Qwen/Qwen3-0.6B over HTTP 206
    neural_trace = observe_remote_safetensors(
        repo_id="Qwen/Qwen3-0.6B",
        safetensors_filename="model.safetensors",
        sample_tensors=8,
        sample_bytes_per_tensor=512,
    )
    neural_hyp = classify_remote_neural_surface(neural_trace)
    neural_cap = emit_and_verify_gtn_hybrid_capsule(neural_trace, neural_hyp, build_dir)
    neural_cap = certify_capsule(neural_cap, ast_violations)

    # 2. PHYSICAL WAVELENGTH / SIGNAL8 Z/8Z MULTI-MODE FIELD (frames u=0, v=3)
    # 3 distinct dispersion modes: (omega_mod8, phi0_mod8, amplitude_q12)
    true_modes = [(1, 2, 4096), (3, 5, 2048), (5, 1, 1024)]
    sig_trace = observe_wavelength_field(
        field_name="optical_acoustic_3mode",
        modes=true_modes,
        num_samples=64,
        observer_frames=(0, 3),
    )
    sig_hyp = lift_signal8_wavefield(sig_trace)
    sig_cap = emit_and_verify_signal8_twin(sig_trace, sig_hyp, build_dir)
    sig_cap = certify_capsule(sig_cap, ast_violations)

    # 3. BLACK-BOX SYMBOLIC / NONLINEAR T-FUNCTION (Klimov-Shamir 32-bit)
    sym_trace = observe_blackbox_tfunction(
        oracle_name="klimov_shamir_32bit",
        oracle_fn=klimov_shamir_oracle,
        bits_n=32,
    )
    sym_hyp, carleman_bundle = lift_kempner_carleman_from_oracle(
        sym_trace,
        oracle_fn=klimov_shamir_oracle,
        bits_n=32,
    )
    sym_cap = emit_and_verify_kempner_carleman_twin(sym_trace, sym_hyp, carleman_bundle, build_dir)
    sym_cap = certify_capsule(sym_cap, ast_violations)

    # 4. AUXILIARY PHASE 1-2 PROOFS: Semantic 5-adic Genomic + Myhill-Nerode Quotient + Partition-Matroid
    sem_trace = observe_semantic_corpus(
        corpus_name="vl_observer_smoke",
        snippets=[
            "wavelength phase gauge covariance over Z/8Z",
            "kempner falling factorial p-adic carleman fast forward",
            "http 206 byte range shannon wall hybrid spine",
            "sheaf h1 conflict driven pareto disambiguating probe",
        ],
    )
    # 6-state redundant protocol automaton collapsing to 3-state exact quotient
    fsm_trans = {
        0: {0: 1, 1: 2},
        1: {0: 3, 1: 4},
        2: {0: 4, 1: 5},
        3: {0: 1, 1: 2},
        4: {0: 3, 1: 4},
        5: {0: 4, 1: 5},
    }
    fsm_out = {0: 0, 1: 1, 2: 2, 3: 0, 4: 1, 5: 2}
    quotient_res = minimize_finite_quotient(fsm_trans, fsm_out)

    matroid_candidates = [
        {"id": idx, "group": 0 if d["assigned_tier"] == "TIER_1_STRUCTURED_SPINE" else 1,
         "gain_ppm": 1_000_000 - int(d["metrics"]["shannon_wall_score_ppm"]),
         "cost_bytes": 512}
        for idx, d in enumerate(neural_hyp.parameters["decisions"])
    ]
    matroid_selected = partition_matroid_select(
        matroid_candidates,
        group_caps={0: 2, 1: 2},
        total_budget_bytes=2048,
    )

    capsules = [neural_cap, sig_cap, sym_cap]
    all_certified = all(c.status == "CERTIFIED" for c in capsules)

    receipt = {
        "schema": "VLO_PHASES_1_TO_3_E2E_RECEIPT_V1",
        "all_certified": all_certified,
        "ast_zero_float_audit": ast_audit,
        "capsules": [c.to_dict() for c in capsules],
        "hypotheses": {
            "neural": neural_hyp.to_dict(),
            "signal8": sig_hyp.to_dict(),
            "symbolic_kempner": sym_hyp.to_dict(),
        },
        "auxiliary_proofs": {
            "semantic_genomic_buckets": [p.payload["five_adic_bucket"] for p in sem_trace.packets],
            "myhill_nerode_quotient": {
                "original_state_count": quotient_res["original_state_count"],
                "quotient_state_count": quotient_res["quotient_state_count"],
            },
            "partition_matroid_selected_ids": [c["id"] for c in matroid_selected],
            "partition_matroid_budget_used": sum(c["cost_bytes"] for c in matroid_selected),
        },
        "contains_float": False,
    }
    receipt["contains_float"] = contains_float_value(receipt)
    receipt["receipt_sha256"] = canonical_sha256(receipt)

    receipt_path = os.path.join(build_dir, "vlo_phases_1_to_3_receipt.json")
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    print(json.dumps({
        "all_certified": receipt["all_certified"],
        "contains_float": receipt["contains_float"],
        "ast_violations": ast_violations,
        "neural": {
            "target": neural_cap.target_name,
            "remote_total_bytes": neural_cap.remote_total_bytes,
            "probed_bytes": neural_trace.probed_bytes,
            "probe_fraction_ppm": neural_trace.probe_fraction_ppm(),
            "seed_bytes": neural_cap.seed_bytes,
            "tier1_spines": neural_hyp.parameters["tier1_spine_count"],
            "tier0_oracles": neural_hyp.parameters["tier0_oracle_count"],
            "parity_lsb_drift": neural_cap.parity_lsb_drift,
            "status": neural_cap.status,
        },
        "signal8": {
            "target": sig_cap.target_name,
            "discovered_modes": sig_hyp.parameters["discovered_modes"],
            "reframing_mismatches": sig_hyp.parameters["reframing_mismatches"],
            "k3_defects": sig_hyp.parameters["k3_cocycle_defects"],
            "c11_insns": sig_cap.details.get("objdump_total_insns"),
            "fp_compute_count": sig_cap.fp_compute_count,
            "parity_lsb_drift": sig_cap.parity_lsb_drift,
            "status": sig_cap.status,
        },
        "symbolic_kempner": {
            "target": sym_cap.target_name,
            "kempner_dim_mu": sym_hyp.parameters["kempner_dim_mu"],
            "verify_1e6_bit_err": sym_cap.details["c11_vs_brute_bit_err_1e6"],
            "c11_pred_1e18": sym_cap.details["c11_pred_t_1e18"],
            "c11_vs_py_bit_err_1e18": sym_cap.details["c11_vs_py_bit_err_1e18"],
            "c11_insns": sym_cap.details.get("objdump_total_insns"),
            "fp_compute_count": sym_cap.fp_compute_count,
            "status": sym_cap.status,
        },
        "quotient": receipt["auxiliary_proofs"]["myhill_nerode_quotient"],
        "receipt_sha256": receipt["receipt_sha256"],
    }, indent=2))
    return 0 if (all_certified and not receipt["contains_float"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
