"""Lossless structural adapter from VLO observations to interpreter probe requests.

Raw packet payloads are intentionally not forwarded. Their ETags, byte ranges,
observer-frame identifiers, and trace provenance remain in the typed context.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from .contracts import ObservationPacket, ObservationTrace

ALLOWED_SYSTEMS = frozenset({
    "all",
    "hidden_mode_protocol",
    "unknown_isa",
    "stream_checksum",
})
MAX_PROBE_BYTES = 1_048_576


def _reject_binary_float(value: Any, path: str) -> None:
    if value.__class__.__name__ == "float":
        raise ValueError(f"floating-point value is forbidden at {path}")
    if isinstance(value, dict):
        for key, child in value.items():
            _reject_binary_float(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_binary_float(child, f"{path}[{index}]")


def build_probe_request(
    trace_id: str,
    modality: str,
    target_name: str,
    source_uri: str,
    remote_total_bytes: int,
    probed_bytes: int,
    probe_fraction_ppm: int,
    packet_count: int,
    provenance_hash: str,
    metadata: Mapping[str, Any],
    packets: list[Mapping[str, Any]],
    system: str = "unknown_isa",
    max_probe_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate an ObservationTrace and emit a typed interpreter probe request."""
    for name, value in (
        ("trace_id", trace_id),
        ("modality", modality),
        ("target_name", target_name),
        ("source_uri", source_uri),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")
    for name, value in (
        ("remote_total_bytes", remote_total_bytes),
        ("probed_bytes", probed_bytes),
        ("probe_fraction_ppm", probe_fraction_ppm),
        ("packet_count", packet_count),
    ):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
    if remote_total_bytes <= 0 or probed_bytes < 0 or probed_bytes > remote_total_bytes:
        raise ValueError("observation byte counts are outside the source bounds")
    if probe_fraction_ppm != (probed_bytes * 1_000_000) // remote_total_bytes:
        raise ValueError("probe_fraction_ppm does not match the exact byte ratio")
    if not isinstance(provenance_hash, str) or len(provenance_hash) != 64:
        raise ValueError("provenance_hash must be a SHA-256 digest")
    if any(ch not in "0123456789abcdef" for ch in provenance_hash.lower()):
        raise ValueError("provenance_hash must be hexadecimal")
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    if not isinstance(packets, list) or packet_count != len(packets):
        raise ValueError("packet_count must equal the supplied packet list")
    if system not in ALLOWED_SYSTEMS:
        raise ValueError("system is not supported by the interpreter capability")
    _reject_binary_float(dict(metadata), "$.metadata")

    typed_packets: list[ObservationPacket] = []
    packet_relations: list[dict[str, Any]] = []
    for index, packet in enumerate(packets):
        if not isinstance(packet, Mapping):
            raise TypeError(f"packets[{index}] must be a mapping")
        byte_range = packet.get("byte_range")
        if not isinstance(byte_range, (list, tuple)) or len(byte_range) != 2:
            raise ValueError(f"packets[{index}].byte_range must contain two offsets")
        start, end = byte_range
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end < start
            or end > remote_total_bytes
        ):
            raise ValueError(f"packets[{index}].byte_range is invalid")
        packet_id = packet.get("packet_id")
        observer_frame_id = packet.get("observer_frame_id")
        if type(packet_id) is not int or type(observer_frame_id) is not int:
            raise ValueError(f"packets[{index}] identifiers must be integers")
        packet_modality = packet.get("modality")
        packet_source_uri = packet.get("source_uri")
        etag_sha256 = packet.get("etag_sha256")
        if not all(isinstance(x, str) and x for x in (packet_modality, packet_source_uri, etag_sha256)):
            raise ValueError(f"packets[{index}] modality, source_uri, and etag_sha256 are required")
        if len(etag_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in etag_sha256.lower()):
            raise ValueError(f"packets[{index}].etag_sha256 must be hexadecimal SHA-256")
        payload = packet.get("payload", {})
        if not isinstance(payload, Mapping):
            raise TypeError(f"packets[{index}].payload must be a mapping")
        typed_packets.append(ObservationPacket(
            packet_id=packet_id,
            modality=packet_modality,
            source_uri=packet_source_uri,
            etag_sha256=etag_sha256,
            byte_range=(start, end),
            observer_frame_id=observer_frame_id,
            payload=dict(payload),
        ))
        packet_relations.append({
            "packet_id": packet_id,
            "modality": packet_modality,
            "source_uri": packet_source_uri,
            "etag_sha256": etag_sha256,
            "byte_range": [start, end],
            "observer_frame_id": observer_frame_id,
        })

    trace = ObservationTrace(
        trace_id=trace_id,
        modality=modality,
        target_name=target_name,
        source_uri=source_uri,
        remote_total_bytes=remote_total_bytes,
        probed_bytes=probed_bytes,
        packets=typed_packets,
        metadata=dict(metadata),
    )
    if trace.probe_fraction_ppm() != probe_fraction_ppm:
        raise ValueError("observation trace ratio failed recomputation")
    if trace.provenance_hash() != provenance_hash:
        raise ValueError("observation trace provenance hash mismatch")

    if max_probe_bytes is None:
        max_probe_bytes = min(max(probed_bytes, 1), MAX_PROBE_BYTES)
    if type(max_probe_bytes) is not int or not 1 <= max_probe_bytes <= MAX_PROBE_BYTES:
        raise ValueError("max_probe_bytes must be within the hard byte budget")
    if max_probe_bytes > remote_total_bytes:
        raise ValueError("max_probe_bytes exceeds the remote source size")

    context_payload = {
        "metadata": dict(metadata),
        "packet_relations": packet_relations,
    }
    context_sha256 = hashlib.sha256(
        json.dumps(
            context_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "schema": "vl.contract.v1",
        "system": system,
        "probe_context": {
            "context_sha256": context_sha256,
            "trace_id": trace_id,
            "trace_digest": provenance_hash,
            "modality": modality,
            "target_name": target_name,
            "source_uri": source_uri,
            "remote_total_bytes": remote_total_bytes,
            "probed_bytes": probed_bytes,
            "probe_fraction_ppm": probe_fraction_ppm,
            "packet_count": packet_count,
            "metadata": dict(metadata),
            "packet_relations": packet_relations,
            "raw_payload_forwarded": False,
        },
        "max_probe_bytes": max_probe_bytes,
    }
