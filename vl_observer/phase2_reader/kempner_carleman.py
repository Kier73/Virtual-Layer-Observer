"""Phase 2 Lifter A: Unconditional Kempner Falling-Factorial p-Adic Carleman Solver.

Grounded in Pure Math Paper V (Theorem IA/IB): lifts a black-box nonlinear
T-function F: Z/2^nZ -> Z/2^nZ (such as Klimov-Shamir F(x) = x + (x^2 | 5) mod 2^32)
purely from black-box I/O observations into an exact mu x mu integer matrix M
over Z/2^(n-2)Z, enabling exact O(log t) fast-forwarding to t = 10^18 with 0-bit error.
Strictly integer arithmetic (zero floats).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from vl_observer.contracts import (
    MODALITY_SYMBOLIC_ORACLE,
    ObservationTrace,
    StructuralHypothesis,
    TIER_2_EXACT_LAW,
)


def v2_int(x: int) -> int:
    c = 0
    while x > 0 and (x & 1) == 0:
        x >>= 1
        c += 1
    return c


def v2_fact(k: int) -> int:
    s = 0
    while k > 0:
        k >>= 1
        s += k
    return s


def kempner_2(m: int) -> int:
    k = 1
    while v2_fact(k) < m:
        k += 1
    return k


def discover_coset_period(mod4_map: List[int]) -> int:
    """Discover exact cycle length of coset r=0 modulo 4 from observed mod4_map."""
    cur = 0
    for step in range(1, 5):
        cur = mod4_map[cur]
        if cur == 0:
            return step
    return 0


def falling_factorial_mod(val: int, k: int, mod: int) -> int:
    res = 1
    for i in range(k):
        res = (res * ((val - i) % mod)) % mod
    return res


def mat_mul_mod(A: List[List[int]], B: List[List[int]], mod: int) -> List[List[int]]:
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Ci = C[i]
        for k in range(n):
            aik = Ai[k]
            if aik == 0:
                continue
            Bk = B[k]
            for j in range(n):
                Ci[j] = (Ci[j] + aik * Bk[j]) % mod
    return C


def mat_pow_mod(M: List[List[int]], exp: int, mod: int) -> List[List[int]]:
    n = len(M)
    res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in M]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_mod(res, base, mod)
        base = mat_mul_mod(base, base, mod)
        e >>= 1
    return res


def mat_vec_mod(M: List[List[int]], v: List[int], mod: int) -> List[int]:
    n = len(M)
    out = [0] * n
    for i in range(n):
        acc = 0
        row = M[i]
        for j in range(n):
            acc = (acc + row[j] * v[j]) % mod
        out[i] = acc
    return out


def lift_kempner_carleman_from_oracle(
    trace: ObservationTrace,
    oracle_fn: Callable[[int, int], int],
    bits_n: int = 32,
) -> Tuple[StructuralHypothesis, Dict[str, object]]:
    """Lift exact falling-factorial Carleman matrix purely from black-box queries."""
    mod4_map = trace.metadata["mod4_map"]
    period_p = discover_coset_period(mod4_map)
    if period_p == 0:
        raise ValueError("Coset r=0 does not close modulo 4")

    m = bits_n - 2
    mod_y = 1 << m
    mu = kempner_2(m)  # For m=30 (bits_n=32), mu = 32
    extra_bits = v2_fact(mu - 1)
    work_n = bits_n + extra_bits
    work_mod_full = 1 << work_n
    work_mod_y = 1 << (m + extra_bits)

    # Query P_0(y) = (F^period_p(4*y) // 4) mod 2^(m + extra_bits) for y = 0..mu-1
    Py: List[int] = []
    for y in range(mu):
        x = (4 * y) % work_mod_full
        for _ in range(period_p):
            x = oracle_fn(x, work_mod_full)
        if (x & 3) != 0:
            raise ValueError("Coset period mismatch during Kempner lifting")
        Py.append((x >> 2) % work_mod_y)

    # Precompute factorials split into 2^v2 * odd_part
    fact_v2 = [0] * mu
    fact_odd_inv = [1] * mu
    fact_val = 1
    for j in range(1, mu):
        fact_val *= j
        v2 = v2_int(fact_val)
        odd = fact_val >> v2
        fact_v2[j] = v2
        fact_odd_inv[j] = pow(odd, -1, work_mod_y)

    # Build mu x mu exact falling-factorial Carleman matrix M over Z/2^mZ
    # Row k represents b_k(P_0(y)) = sum_{j=0}^{mu-1} M[k][j] * b_j(y)  (mod 2^m)
    M: List[List[int]] = [[0] * mu for _ in range(mu)]
    for k in range(mu):
        diffs = [falling_factorial_mod(Py[y], k, work_mod_y) for y in range(mu)]
        for j in range(mu):
            # diffs[0] is Delta^j f_k(0) mod work_mod_y
            d0 = diffs[0]
            v2 = fact_v2[j]
            # Exact division by 2^v2 then multiply by odd_inv mod 2^m
            shifted = (d0 >> v2) % mod_y
            coeff = (shifted * (fact_odd_inv[j] % mod_y)) % mod_y
            M[k][j] = coeff
            # Advance forward difference table
            nxt = [(diffs[i + 1] - diffs[i]) % work_mod_y for i in range(len(diffs) - 1)]
            diffs = nxt

    # Verify against unseen random-looking test inputs on coset r=0
    mod_full = 1 << bits_n
    test_ys = [0, 1, 7, 42, 1337, 99991, 1234567, (mod_y - 1)]
    one_step_errors = 0
    for y in test_ys:
        bv = [falling_factorial_mod(y, j, mod_y) for j in range(mu)]
        pred_bv = mat_vec_mod(M, bv, mod_y)
        pred_x = (4 * pred_bv[1]) % mod_full
        x = (4 * y) % mod_full
        for _ in range(period_p):
            x = oracle_fn(x, mod_full)
        if pred_x != x:
            one_step_errors += 1

    # Verify deep fast-forward at t = 1_000_000 (250_000 coset steps of period 4) from x0 = 0
    t_verify = 1_000_000
    steps_verify = t_verify // period_p
    M_verify = mat_pow_mod(M, steps_verify, mod_y)
    b0 = [1] + [0] * (mu - 1)  # b_j(0) = 1 if j==0 else 0
    pred_1m = (4 * mat_vec_mod(M_verify, b0, mod_y)[1]) % mod_full

    brute = 0
    for _ in range(t_verify):
        brute = oracle_fn(brute, mod_full)
    verify_1m_bit_error = (pred_1m ^ brute).bit_count()

    # Fast-forward to t = 10^18 (impossible by brute force!)
    t_ultra = 10**18
    steps_ultra = t_ultra // period_p
    M_ultra = mat_pow_mod(M, steps_ultra, mod_y)
    pred_1e18 = (4 * mat_vec_mod(M_ultra, b0, mod_y)[1]) % mod_full

    # Exact MDL bits: mu * mu * m bits for the dense matrix (actually much smaller if triangular, store exact)
    mdl_bits = mu * mu * m
    hyp = StructuralHypothesis(
        hypothesis_id=f"hyp_kempner_{trace.target_name}",
        trace_id=trace.trace_id,
        modality=MODALITY_SYMBOLIC_ORACLE,
        discovered_family="KEMPNER_FALLING_FACTORIAL_CARLEMAN",
        tier=TIER_2_EXACT_LAW,
        residual_surprise_ppm=0 if (one_step_errors == 0 and verify_1m_bit_error == 0) else 1_000_000,
        mdl_bits_exact=mdl_bits,
        cat0_width_ppm=0,
        parameters={
            "bits_n": bits_n,
            "coset_period": period_p,
            "kempner_dim_mu": mu,
            "mod_y_bits": m,
            "oracle_queries_used": mu,
            "one_step_test_count": len(test_ys),
            "one_step_errors": one_step_errors,
            "verify_t": t_verify,
            "verify_pred": pred_1m,
            "verify_brute": brute,
            "verify_bit_error": verify_1m_bit_error,
            "fast_forward_t": t_ultra,
            "fast_forward_pred_x0_0": pred_1e18,
        },
    )
    return hyp, {"matrix": M, "mu": mu, "m": m, "bits_n": bits_n, "period_p": period_p}
