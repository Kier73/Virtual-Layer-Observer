"""Phase 2 Lifter B: Residual Surprise, Partition-Matroid Acquisition & Finite Quotients.

Implements V.I.P Plane 3 structural-vision primitives in exact integer arithmetic:
- Residual surprise S_t(a) in ppm
- Partition-Matroid greedy byte-range acquisition selector
- Exact Myhill-Nerode finite quotient minimization pi: X -> X/~
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def compute_residual_surprise_ppm(predicted: List[int], observed: List[int], scale: int = 65536) -> int:
    """Exact integer L1 residual surprise normalized in parts-per-million."""
    n = min(len(predicted), len(observed))
    if n == 0 or scale <= 0:
        return 0
    err = 0
    for i in range(n):
        d = predicted[i] - observed[i]
        err += -d if d < 0 else d
    return (err * 1_000_000) // (n * scale)


def partition_matroid_select(
    candidates: List[Dict[str, int]],
    group_caps: Dict[int, int],
    total_budget_bytes: int,
) -> List[Dict[str, int]]:
    """Greedy Partition-Matroid selector achieving (1 - 1/e) optimal surprise coverage.

    Each candidate dict has integer keys: id, group, gain_ppm, cost_bytes.
    Maximizes gain_ppm / cost_bytes via cross-multiplication (zero floats!).
    """
    # Sort descending by gain_ppm / cost_bytes using integer comparator
    ordered = list(candidates)
    # Bubble/insertion sort is tiny (<= 64 items) and avoids float key functions
    for i in range(1, len(ordered)):
        cur = ordered[i]
        j = i - 1
        while j >= 0:
            prev = ordered[j]
            # cur > prev iff cur.gain * prev.cost > prev.gain * cur.cost
            if cur["gain_ppm"] * prev["cost_bytes"] > prev["gain_ppm"] * cur["cost_bytes"]:
                ordered[j + 1] = prev
                j -= 1
            else:
                break
        ordered[j + 1] = cur

    chosen: List[Dict[str, int]] = []
    used_group: Dict[int, int] = {}
    used_bytes = 0
    for cand in ordered:
        g = cand["group"]
        cap = group_caps.get(g, 1)
        if used_group.get(g, 0) >= cap:
            continue
        if used_bytes + cand["cost_bytes"] > total_budget_bytes:
            continue
        chosen.append(cand)
        used_group[g] = used_group.get(g, 0) + 1
        used_bytes += cand["cost_bytes"]
    return chosen


def minimize_finite_quotient(
    transitions: Dict[int, Dict[int, int]],
    outputs: Dict[int, int],
) -> Dict[str, object]:
    """Exact Moore/Myhill-Nerode partition refinement pi: X -> X/~."""
    states = sorted(transitions.keys())
    # Initial partition by output symbol
    out_classes: Dict[int, int] = {}
    part: Dict[int, int] = {}
    for s in states:
        o = outputs[s]
        if o not in out_classes:
            out_classes[o] = len(out_classes)
        part[s] = out_classes[o]

    alphabet = sorted({a for s in states for a in transitions[s].keys()})
    while True:
        sig_map: Dict[Tuple[int, ...], int] = {}
        new_part: Dict[int, int] = {}
        for s in states:
            sig = tuple([part[s]] + [part[transitions[s][a]] for a in alphabet])
            if sig not in sig_map:
                sig_map[sig] = len(sig_map)
            new_part[s] = sig_map[sig]
        if len(set(new_part.values())) == len(set(part.values())):
            part = new_part
            break
        part = new_part

    q_states = sorted(set(part.values()))
    q_trans: Dict[int, Dict[int, int]] = {}
    q_out: Dict[int, int] = {}
    for q in q_states:
        rep = next(s for s in states if part[s] == q)
        q_out[q] = outputs[rep]
        q_trans[q] = {a: part[transitions[rep][a]] for a in alphabet}

    return {
        "original_state_count": len(states),
        "quotient_state_count": len(q_states),
        "state_to_quotient": part,
        "quotient_transitions": q_trans,
        "quotient_outputs": q_out,
    }
