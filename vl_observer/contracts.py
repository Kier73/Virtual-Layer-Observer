"""Strictly-integer core data contracts for Virtual Layer Observer (VLO).

Composes directly with mailcpu.observed_orbit_pipeline (GGE-001) without
creating a parallel authority layer. Enforces Day-0 SAVCE Zero-Float Purity:
zero float literals, zero float casts, zero true-division (/) operators.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple


MODALITY_HTTP206_SURFACE = "HTTP206_SURFACE"
MODALITY_SIGNAL8_WAVELENGTH = "SIGNAL8_WAVELENGTH"
MODALITY_SYMBOLIC_ORACLE = "SYMBOLIC_ORACLE"
MODALITY_SEMANTIC_GENOMIC = "SEMANTIC_GENOMIC"

TIER_2_EXACT_LAW = "TIER_2_EXACT_LAW"
TIER_1_STRUCTURED_SPINE = "TIER_1_STRUCTURED_SPINE"
TIER_0_REMOTE_ORACLE = "TIER_0_REMOTE_ORACLE"

STATUS_FITTED = "FITTED"
STATUS_CERTIFIED = "CERTIFIED"
STATUS_REFUTED = "REFUTED"


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 over canonical integer-only JSON."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def contains_float_value(obj: Any) -> bool:
    """Recursively verify that no Python float exists anywhere in a payload."""
    if isinstance(obj, float):
        return True
    if isinstance(obj, dict):
        return any(contains_float_value(k) or contains_float_value(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(contains_float_value(x) for x in obj)
    return False


@dataclass
class ObservationPacket:
    packet_id: int
    modality: str
    source_uri: str
    etag_sha256: str
    byte_range: Tuple[int, int]
    observer_frame_id: int
    payload: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["byte_range"] = [self.byte_range[0], self.byte_range[1]]
        return d


@dataclass
class ObservationTrace:
    trace_id: str
    modality: str
    target_name: str
    source_uri: str
    remote_total_bytes: int
    probed_bytes: int
    packets: List[ObservationPacket] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def probe_fraction_ppm(self) -> int:
        if self.remote_total_bytes <= 0:
            return 0
        return (self.probed_bytes * 1_000_000) // self.remote_total_bytes

    def provenance_hash(self) -> str:
        return canonical_sha256({
            "trace_id": self.trace_id,
            "modality": self.modality,
            "target_name": self.target_name,
            "probed_bytes": self.probed_bytes,
            "remote_total_bytes": self.remote_total_bytes,
            "packet_count": len(self.packets),
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "modality": self.modality,
            "target_name": self.target_name,
            "source_uri": self.source_uri,
            "remote_total_bytes": self.remote_total_bytes,
            "probed_bytes": self.probed_bytes,
            "probe_fraction_ppm": self.probe_fraction_ppm(),
            "packet_count": len(self.packets),
            "provenance_hash": self.provenance_hash(),
            "metadata": self.metadata,
            "packets": [p.to_dict() for p in self.packets],
        }


@dataclass
class StructuralHypothesis:
    hypothesis_id: str
    trace_id: str
    modality: str
    discovered_family: str
    tier: str
    residual_surprise_ppm: int
    mdl_bits_exact: int
    cat0_width_ppm: int
    parameters: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class VirtualLayerCapsule:
    capsule_id: str
    target_name: str
    modality: str
    tier: str
    artifact_paths: Dict[str, str]
    seed_bytes: int
    remote_total_bytes: int
    compression_ratio_x1000: int
    parity_lsb_drift: int
    ast_float_violations: int
    fp_compute_count: int
    status: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
