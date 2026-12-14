"""Phase 2 Lifter C: Signal8 Z/8Z Wavelength Law & Reframing-Covariance Lifter.

Automatically infers exact integer dispersion frequencies omega_k in Z/8Z,
initial gauge-free phases phi_{k,0} in Z/8Z, and exact integer amplitudes A_k
from raw Signal8 wavefield observations across observer frames u and v.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from vl_observer.contracts import (
    MODALITY_SIGNAL8_WAVELENGTH,
    ObservationTrace,
    StructuralHypothesis,
    TIER_2_EXACT_LAW,
)
from vl_observer.phase1_eyes.signal8_wavelength import (
    COS8_Q12,
    SIN8_Q12,
    signal8_reframe,
)


def _solve_integer_linear_system(A: List[List[int]], b: List[int]) -> List[int]:
    """Exact Gaussian elimination over Q using integer cross-multiplication (zero floats)."""
    n = len(b)
    # Represent each entry as (num, den) reduced by gcd
    import math

    def norm(num: int, den: int) -> Tuple[int, int]:
        if den < 0:
            num, den = -num, -den
        if num == 0:
            return (0, 1)
        g = math.gcd(abs(num), den)
        return (num // g, den // g)

    def add(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        return norm(x[0] * y[1] + y[0] * x[1], x[1] * y[1])

    def sub(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        return norm(x[0] * y[1] - y[0] * x[1], x[1] * y[1])

    def mul(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        return norm(x[0] * y[0], x[1] * y[1])

    def div(x: Tuple[int, int], y: Tuple[int, int]) -> Tuple[int, int]:
        return norm(x[0] * y[1], x[1] * y[0])

    M = [[(A[i][j], 1) for j in range(n)] + [(b[i], 1)] for i in range(n)]
    for col in range(n):
        piv = col
        while piv < n and M[piv][col][0] == 0:
            piv += 1
        if piv == n:
            raise ValueError("Singular integer basis in Signal8 lifter")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        p_val = M[col][col]
        for j in range(col, n + 1):
            M[col][j] = div(M[col][j], p_val)
        for row in range(n):
            if row == col:
                continue
            factor = M[row][col]
            if factor[0] == 0:
                continue
            for j in range(col, n + 1):
                M[row][j] = sub(M[row][j], mul(factor, M[col][j]))

    # Round exact rational to nearest integer
    sol: List[int] = []
    for i in range(n):
        num, den = M[i][n]
        if num >= 0:
            sol.append((num + den // 2) // den)
        else:
            sol.append(-((-num + den // 2) // den))
    return sol


def lift_signal8_wavefield(trace: ObservationTrace) -> StructuralHypothesis:
    """Automatically extract Signal8 physical mode parameters and verify covariance."""
    p0 = trace.packets[0].payload
    p1 = trace.packets[1].payload if len(trace.packets) > 1 else None

    frame0 = int(p0["frame_gauge_mod8"])
    num_modes = int(p0["num_modes"])
    num_samples = int(p0["num_samples"])
    mode_phases = p0["mode_phases_mod8"]
    wave_re = p0["wave_re_q12"]
    wave_im = p0["wave_im_q12"]

    # 1. Discover omega_k and gauge-free phi0_k for each mode from raw phase differences
    discovered_modes: List[Dict[str, int]] = []
    for m_idx in range(num_modes):
        phi_t0 = int(mode_phases[0][m_idx])
        phi_t1 = int(mode_phases[1][m_idx])
        omega = (phi_t1 - phi_t0) & 7
        phi0_canonical = (phi_t0 - frame0) & 7
        discovered_modes.append({"omega_mod8": omega, "phi0_mod8": phi0_canonical, "amplitude_q12": 0})

    # 2. Verify observer-reframing covariance u -> v across second observer frame if present
    reframing_mismatches = 0
    if p1 is not None:
        frame1 = int(p1["frame_gauge_mod8"])
        mp1 = p1["mode_phases_mod8"]
        for t in range(num_samples):
            for m_idx in range(num_modes):
                expected = signal8_reframe(int(mode_phases[t][m_idx]), frame0, frame1)
                if expected != int(mp1[t][m_idx]):
                    reframing_mismatches += 1

    # 3. Solve exact integer amplitudes A_k from normal equations over first 8 samples (exact period)
    # Equation at t: sum_k A_k * (COS8_Q12[ph(k,t)] >> 12) ~= wave_re[t]
    # Use scaled equations sum_k A_k * COS8_Q12[ph(k,t)] = wave_re[t] * 4096 (and SIN8 for Im)
    G = [[0] * num_modes for _ in range(num_modes)]
    rhs = [0] * num_modes
    for t in range(min(16, num_samples)):
        c_row = [COS8_Q12[int(mode_phases[t][k])] for k in range(num_modes)]
        s_row = [SIN8_Q12[int(mode_phases[t][k])] for k in range(num_modes)]
        for i in range(num_modes):
            rhs[i] += c_row[i] * wave_re[t] * 4096 + s_row[i] * wave_im[t] * 4096
            for j in range(num_modes):
                G[i][j] += c_row[i] * c_row[j] + s_row[i] * s_row[j]

    amps = _solve_integer_linear_system(G, rhs)
    for k in range(num_modes):
        discovered_modes[k]["amplitude_q12"] = amps[k]

    # 4. Reconstruct wavefield in exact integer arithmetic and measure max LSB error
    max_re_err = 0
    max_im_err = 0
    for t in range(num_samples):
        re_acc = 0
        im_acc = 0
        for k, md in enumerate(discovered_modes):
            ph = (md["phi0_mod8"] + md["omega_mod8"] * t + frame0) & 7
            re_acc += (md["amplitude_q12"] * COS8_Q12[ph]) >> 12
            im_acc += (md["amplitude_q12"] * SIN8_Q12[ph]) >> 12
        er = abs(re_acc - wave_re[t])
        ei = abs(im_acc - wave_im[t])
        if er > max_re_err:
            max_re_err = er
        if ei > max_im_err:
            max_im_err = ei

    max_err = max(max_re_err, max_im_err)
    return StructuralHypothesis(
        hypothesis_id=f"hyp_signal8_{trace.target_name}",
        trace_id=trace.trace_id,
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        discovered_family="SIGNAL8_Z8_HARMONIC_PHASOR",
        tier=TIER_2_EXACT_LAW,
        residual_surprise_ppm=0 if max_err == 0 else max_err * 1000,
        mdl_bits_exact=num_modes * (3 + 3 + 16),  # 22 bits per mode!
        cat0_width_ppm=0,
        parameters={
            "discovered_modes": discovered_modes,
            "reframing_mismatches": reframing_mismatches,
            "k3_cocycle_defects": int(p0["k3_cocycle_defects"]),
            "max_reconstruct_lsb_error": max_err,
            "num_samples_verified": num_samples,
        },
    )
