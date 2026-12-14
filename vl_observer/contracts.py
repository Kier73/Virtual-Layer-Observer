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

# Canonical lowercase Virtual Layer epistemic tags (aligned with vl.triad & VL-Math OperationalLTS)
VL_STATUS_CERTIFIED_GROUND = "certified_ground"
VL_STATUS_HYPOTHESIS = "hypothesis"
VL_STATUS_REFUSED = "refused"

K3_FALSE = "false"
K3_UNKNOWN = "unknown"
K3_TRUE = "true"

DOMAIN_OBSERVATION_TRACE = "vlo.observation-trace.v1"
DOMAIN_VIRTUAL_LAYER_CAPSULE = "vlo.capsule.v1"
DOMAIN_CI_LEDGER = "vlo.ci-ledger.v1"


def contains_float_value(obj: Any) -> bool:
    """Recursively verify that no Python float exists anywhere in a payload."""
    if isinstance(obj, float):
        return True
    if isinstance(obj, dict):
        return any(contains_float_value(k) or contains_float_value(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(contains_float_value(x) for x in obj)
    return False


def canonical_bytes(obj: Any) -> bytes:
    """Deterministic compact sorted UTF-8 JSON bytes (ensure_ascii=False, zero floats).

    Matches `vl.canonical.canonical_bytes` byte-for-byte on all integer-pure payloads.
    """
    if contains_float_value(obj):
        raise ValueError("SAVCE violation: float value rejected in canonical_bytes")
    return json.dumps(
        obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8", errors="strict")


def domain_sha256(domain: str, obj: Any) -> str:
    """Domain-separated SHA-256 matching `vl.canonical.domain_digest`:
    SHA256(domain_utf8 || 0x00 || canonical_bytes(obj)).
    """
    if type(domain) is not str or not domain or "\x00" in domain:
        raise ValueError("Invalid domain tag for domain_sha256")
    h = hashlib.sha256()
    h.update(domain.encode("utf-8", errors="strict"))
    h.update(b"\x00")
    h.update(canonical_bytes(obj))
    return h.hexdigest()


def canonical_sha256(obj: Any, domain: Optional[str] = None) -> str:
    """Deterministic SHA-256 over canonical integer-only UTF-8 JSON (optionally domain-separated)."""
    if domain is not None:
        return domain_sha256(domain, obj)
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def to_vl_epistemic_tag(status: str, conflict_h1: bool = False) -> Dict[str, Any]:
    """Map VLO status + H^1 conflict bit to canonical Virtual Layer epistemic & K3+conflict tags.

    Fail-closed invariant: an unresolved H^1 obstruction (`conflict_h1=True`) never certifies.
    """
    h1_flag = bool(conflict_h1)
    norm = str(status).strip().upper()
    if norm in (STATUS_CERTIFIED, "CERTIFIED_GROUND"):
        if h1_flag:
            return {
                "epistemic_status": VL_STATUS_REFUSED,
                "k3_status": K3_UNKNOWN,
                "conflict_h1": True,
            }
        return {
            "epistemic_status": VL_STATUS_CERTIFIED_GROUND,
            "k3_status": K3_TRUE,
            "conflict_h1": False,
        }
    if norm in (STATUS_FITTED, "HYPOTHESIS", "OBSERVED"):
        return {
            "epistemic_status": VL_STATUS_HYPOTHESIS,
            "k3_status": K3_UNKNOWN,
            "conflict_h1": h1_flag,
        }
    if norm in (STATUS_REFUTED, "REFUSED"):
        return {
            "epistemic_status": VL_STATUS_REFUSED,
            "k3_status": K3_FALSE,
            "conflict_h1": h1_flag,
        }
    raise ValueError("Unsupported VLO epistemic status: " + str(status))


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
        return domain_sha256(
            DOMAIN_OBSERVATION_TRACE,
            {
                "trace_id": self.trace_id,
                "modality": self.modality,
                "target_name": self.target_name,
                "probed_bytes": self.probed_bytes,
                "remote_total_bytes": self.remote_total_bytes,
                "packet_count": len(self.packets),
            },
        )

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
    conflict_h1: bool = False

    def vl_epistemic_tag(self) -> Dict[str, Any]:
        return to_vl_epistemic_tag(self.status, conflict_h1=self.conflict_h1)

    def domain_digest(self) -> str:
        return domain_sha256(DOMAIN_VIRTUAL_LAYER_CAPSULE, self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        tag = self.vl_epistemic_tag()
        d["vl_epistemic_status"] = tag["epistemic_status"]
        d["k3_status"] = tag["k3_status"]
        d["conflict_h1"] = tag["conflict_h1"]
        return d
