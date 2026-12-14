"""Phase 2 Lifter D: Automated Shannon-Wall & CAT(0) MDL Tier Classifier.

Inspects raw uint16 words sampled via live HTTP 206 probes from an unseen
remote neural model—with ZERO hand-coded layer assumptions—and automatically
partitions every observed tensor into:
  - TIER_1_STRUCTURED_SPINE (low exponent entropy / structured norm/attention spine)
  - TIER_0_REMOTE_ORACLE    (high-entropy Shannon-Wall residue; stay remote via HTTP 206)
Strictly integer arithmetic (zero floats).
"""

from __future__ import annotations

from typing import Any, Dict, List

from vl_observer.contracts import (
    MODALITY_HTTP206_SURFACE,
    ObservationTrace,
    StructuralHypothesis,
    TIER_0_REMOTE_ORACLE,
    TIER_1_STRUCTURED_SPINE,
)


def _analyze_u16_slice(u16_words: List[int]) -> Dict[str, int]:
    """Strictly integer structural-entropy & CAT(0) dispersion metrics on raw uint16."""
    n = len(u16_words)
    if n == 0:
        return {
            "sample_count": 0,
            "unique_u16_ppm": 0,
            "unique_exp_count": 0,
            "unique_hi_byte_ppm": 0,
            "adj_delta_mean_q0": 0,
            "shannon_wall_score_ppm": 0,
        }

    # For BF16/F16: upper 8 bits capture sign + exponent (structural scale),
    # lower 8 bits capture mantissa (high-entropy tail).
    unique_u16 = len(set(u16_words))
    exps = [(w >> 7) & 0xFF for w in u16_words]  # BF16 exponent bits [14:7]
    hi_bytes = [(w >> 8) & 0xFF for w in u16_words]
    unique_exp = len(set(exps))
    unique_hi = len(set(hi_bytes))

    # Adjacent signed-word delta magnitude (measures spatial smoothness)
    delta_sum = 0
    for i in range(n - 1):
        d = u16_words[i + 1] - u16_words[i]
        delta_sum += -d if d < 0 else d
    adj_delta_mean = delta_sum // max(1, n - 1)

    unique_u16_ppm = (unique_u16 * 1_000_000) // n
    unique_hi_ppm = (unique_hi * 1_000_000) // n
    # Combined integer Shannon-Wall score in ppm (higher = more incompressible noise)
    # Norm / structured spines have very few unique exponents (<= 6) or low unique_u16_ppm.
    exp_pressure_ppm = min(1_000_000, (unique_exp * 1_000_000) // 16)
    shannon_score_ppm = (unique_u16_ppm * 5 + exp_pressure_ppm * 3 + unique_hi_ppm * 2) // 10

    return {
        "sample_count": n,
        "unique_u16_ppm": unique_u16_ppm,
        "unique_exp_count": unique_exp,
        "unique_hi_byte_ppm": unique_hi_ppm,
        "adj_delta_mean_q0": adj_delta_mean,
        "shannon_wall_score_ppm": shannon_score_ppm,
    }


def classify_remote_neural_surface(trace: ObservationTrace) -> StructuralHypothesis:
    """Classify observed remote tensors into Tier-1 Spines vs Tier-0 Oracles."""
    tier_decisions: List[Dict[str, Any]] = []
    tier1_count = 0
    tier0_count = 0
    total_tier1_bytes = 0
    total_tier0_bytes = 0
    mdl_bits = 0

    for pkt in trace.packets:
        if pkt.payload.get("kind") != "tensor_slice":
            continue
        p = pkt.payload
        metrics = _analyze_u16_slice(p["u16_words"])
        shape = p["shape"]
        tensor_bytes = int(p["tensor_bytes"])

        # Automated, zero-hand-labeling decision rule:
        # 1D vectors (norms/biases) or tensors with low exponent spread / Shannon score < 620,000 ppm
        # -> TIER_1_STRUCTURED_SPINE; high-entropy 2D matrices >= 620,000 ppm -> TIER_0_REMOTE_ORACLE.
        is_1d = len(shape) == 1
        is_low_entropy = metrics["shannon_wall_score_ppm"] < 620_000 or metrics["unique_exp_count"] <= 6
        if is_1d or is_low_entropy:
            tier = TIER_1_STRUCTURED_SPINE
            tier1_count += 1
            total_tier1_bytes += tensor_bytes
            mdl_bits += min(tensor_bytes * 8, 2048)
        else:
            tier = TIER_0_REMOTE_ORACLE
            tier0_count += 1
            total_tier0_bytes += tensor_bytes
            mdl_bits += 256  # ETag + byte_range pointer only

        tier_decisions.append({
            "tensor_name": p["tensor_name"],
            "dtype": p["dtype"],
            "shape": shape,
            "tensor_bytes": tensor_bytes,
            "abs_start": int(p["abs_start"]),
            "abs_end": int(p["abs_end"]),
            "chunk_sha256": p["chunk_sha256"],
            "assigned_tier": tier,
            "metrics": metrics,
        })

    avg_score = (
        sum(d["metrics"]["shannon_wall_score_ppm"] for d in tier_decisions) // max(1, len(tier_decisions))
    )
    return StructuralHypothesis(
        hypothesis_id=f"hyp_neural_{trace.target_name.replace('/', '_')}",
        trace_id=trace.trace_id,
        modality=MODALITY_HTTP206_SURFACE,
        discovered_family="HYBRID_SPINE_PLUS_SHANNON_ORACLE",
        tier=TIER_1_STRUCTURED_SPINE if tier1_count > 0 else TIER_0_REMOTE_ORACLE,
        residual_surprise_ppm=0,
        mdl_bits_exact=mdl_bits,
        cat0_width_ppm=avg_score,
        parameters={
            "classified_tensor_count": len(tier_decisions),
            "tier1_spine_count": tier1_count,
            "tier0_oracle_count": tier0_count,
            "tier1_total_bytes": total_tier1_bytes,
            "tier0_total_bytes": total_tier0_bytes,
            "decisions": tier_decisions,
        },
    )
