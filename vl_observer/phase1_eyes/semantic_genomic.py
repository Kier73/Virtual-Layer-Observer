"""Phase 1 Adapter D: Semantic Genomic-Coordinate Prober (5-adic / int32).

Projects symbolic text/token sequences into strictly-integer genomic signatures
compatible with VLD Genomic-Algebra / embeddinggemma-2 5-adic routing buckets.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List

from vl_observer.contracts import (
    MODALITY_SEMANTIC_GENOMIC,
    ObservationPacket,
    ObservationTrace,
)


def text_to_genomic_int32(text: str, dim: int = 16) -> List[int]:
    """Deterministic zero-float integer genomic projection in [-32768, 32767]."""
    vec = [0] * dim
    tokens = text.lower().split()
    for pos, tok in enumerate(tokens):
        h = hashlib.sha256(f"{tok}:{pos % 4}".encode("utf-8")).digest()
        for i in range(dim):
            b = h[i]
            # Signed integer contribution in [-128, 127]
            signed = b - 256 if b >= 128 else b
            vec[i] += signed * 16
    return vec


def five_adic_bucket(vec: List[int]) -> int:
    """Map integer genomic vector to a 5-adic MoE routing bucket in [0, 24]."""
    s0 = sum(vec[0::2])
    s1 = sum(vec[1::2])
    return ((s0 % 5) * 5) + (s1 % 5)


def observe_semantic_corpus(corpus_name: str, snippets: List[str], dim: int = 16) -> ObservationTrace:
    packets: List[ObservationPacket] = []
    probed = 0
    for idx, text in enumerate(snippets):
        vec = text_to_genomic_int32(text, dim=dim)
        bucket = five_adic_bucket(vec)
        raw_len = len(text.encode("utf-8"))
        probed += raw_len
        packets.append(ObservationPacket(
            packet_id=idx,
            modality=MODALITY_SEMANTIC_GENOMIC,
            source_uri=f"genomic://semantic/{corpus_name}/{idx}",
            etag_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
            byte_range=(0, raw_len - 1),
            observer_frame_id=0,
            payload={
                "kind": "genomic_int32_coord",
                "dim": dim,
                "five_adic_bucket": bucket,
                "coord_int32": vec,
            },
        ))
    return ObservationTrace(
        trace_id=f"trace_semantic_{corpus_name}",
        modality=MODALITY_SEMANTIC_GENOMIC,
        target_name=corpus_name,
        source_uri=f"genomic://semantic/{corpus_name}",
        remote_total_bytes=probed,
        probed_bytes=probed,
        packets=packets,
        metadata={"snippet_count": len(snippets), "dim": dim},
    )
