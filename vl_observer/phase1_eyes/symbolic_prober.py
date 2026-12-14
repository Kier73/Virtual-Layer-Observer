"""Phase 1 Adapter C: Black-Box Symbolic & Nonlinear Dynamical Oracle Prober.

Probes an unknown discrete/algebraic black-box function f: Z/2^nZ -> Z/2^nZ
(such as the Klimov-Shamir single-cycle T-function F(x) = x + (x^2 | 5) mod 2^n)
and a finite-state protocol automaton using only black-box I/O queries—never
inspecting the hidden formula. Strictly integer arithmetic.
"""

from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Tuple

from vl_observer.contracts import (
    MODALITY_SYMBOLIC_ORACLE,
    ObservationPacket,
    ObservationTrace,
)


def klimov_shamir_oracle(x: int, mod: int) -> int:
    """Hidden ground-truth T-function (used ONLY as an opaque black-box oracle)."""
    return (x + ((x * x) | 5)) % mod


def observe_blackbox_tfunction(
    oracle_name: str,
    oracle_fn: Callable[[int, int], int],
    bits_n: int = 32,
    sample_inputs: List[int] | None = None,
) -> ObservationTrace:
    """Observe a black-box modular dynamical system via sparse I/O probes."""
    mod = 1 << bits_n
    # 1. Low-bit coset probe mod 4 to discover residue permutation without knowing formula
    mod4_map = [oracle_fn(r, 4) for r in range(4)]

    # 2. Orbit trajectory probes from x0 = 0 and x0 = 1337
    orbit_0 = [0]
    x = 0
    for _ in range(16):
        x = oracle_fn(x, mod)
        orbit_0.append(x)

    if sample_inputs is None:
        sample_inputs = [0, 4, 8, 12, 16, 20, 24, 28, 1337, 65536]
    io_pairs = [[inp % mod, oracle_fn(inp % mod, mod)] for inp in sample_inputs]

    digest = hashlib.sha256(f"{oracle_name}:{bits_n}:{orbit_0[:6]}".encode("utf-8")).hexdigest()[:16]
    packets = [
        ObservationPacket(
            packet_id=0,
            modality=MODALITY_SYMBOLIC_ORACLE,
            source_uri=f"oracle://symbolic/{oracle_name}/mod4",
            etag_sha256=digest,
            byte_range=(0, 3),
            observer_frame_id=0,
            payload={"kind": "mod4_coset_probe", "bits_n": bits_n, "mod4_map": mod4_map},
        ),
        ObservationPacket(
            packet_id=1,
            modality=MODALITY_SYMBOLIC_ORACLE,
            source_uri=f"oracle://symbolic/{oracle_name}/orbit",
            etag_sha256=digest,
            byte_range=(0, len(orbit_0) * 8 - 1),
            observer_frame_id=0,
            payload={"kind": "orbit_probe", "bits_n": bits_n, "orbit_from_0": orbit_0, "io_pairs": io_pairs},
        ),
    ]

    # Full truth table would be 2^bits_n * (bits_n // 8) bytes
    remote_total_bytes = (1 << bits_n) * (bits_n // 8)
    probed_bytes = (4 + len(orbit_0) + len(io_pairs)) * (bits_n // 8)

    return ObservationTrace(
        trace_id=f"trace_symbolic_{oracle_name}",
        modality=MODALITY_SYMBOLIC_ORACLE,
        target_name=oracle_name,
        source_uri=f"oracle://symbolic/{oracle_name}",
        remote_total_bytes=remote_total_bytes,
        probed_bytes=probed_bytes,
        packets=packets,
        metadata={"bits_n": bits_n, "mod4_map": mod4_map},
    )
