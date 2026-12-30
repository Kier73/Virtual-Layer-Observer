import struct

import pytest

from vl_observer.contracts import ObservationPacket, ObservationTrace
from vl_observer.probe_adapter import build_probe_request


def make_trace():
    packet = ObservationPacket(
        packet_id=7,
        modality="binary",
        source_uri="https://example.invalid/protocol.bin",
        etag_sha256="a" * 64,
        byte_range=(0, 64),
        observer_frame_id=3,
        payload={"raw": "discard-this-payload"},
    )
    trace = ObservationTrace(
        trace_id="trace-7",
        modality="binary",
        target_name="unknown-isa",
        source_uri="https://example.invalid/protocol.bin",
        remote_total_bytes=4096,
        probed_bytes=64,
        packets=[packet],
        metadata={"relation": "header-to-response", "epoch": 3},
    )
    return trace.to_dict()


def call(trace, **kwargs):
    return build_probe_request(**trace, **kwargs)


def test_observation_trace_maps_to_interpreter_probe_without_raw_payload():
    trace = make_trace()
    result = call(trace, system="unknown_isa")
    assert result["system"] == "unknown_isa"
    context = result["probe_context"]
    assert context["trace_digest"] == trace["provenance_hash"]
    assert len(context["context_sha256"]) == 64
    assert context["packet_relations"][0]["byte_range"] == [0, 64]
    assert context["packet_relations"][0]["etag_sha256"] == "a" * 64
    assert context["raw_payload_forwarded"] is False
    assert "payload" not in context["packet_relations"][0]
    assert result["max_probe_bytes"] == 64


def test_probe_adapter_rejects_provenance_and_ratio_mismatch():
    trace = make_trace()
    trace["provenance_hash"] = "0" * 64
    with pytest.raises(ValueError, match="provenance"):
        call(trace)
    trace = make_trace()
    trace["probe_fraction_ppm"] += 1
    with pytest.raises(ValueError, match="ratio"):
        call(trace)


def test_probe_adapter_rejects_float_metadata_and_oversized_probe():
    trace = make_trace()
    trace["metadata"] = {"unsafe": struct.unpack(">d", bytes.fromhex("3fe0000000000000"))[0]}
    with pytest.raises(ValueError, match="floating-point"):
        call(trace)
    trace = make_trace()
    with pytest.raises(ValueError, match="hard byte budget"):
        call(trace, max_probe_bytes=1_048_577)


def test_probe_adapter_rejects_unknown_interpreter_system():
    with pytest.raises(ValueError, match="not supported"):
        call(make_trace(), system="unknown-system")


def test_packet_ranges_cannot_exceed_the_remote_source():
    trace = make_trace()
    trace["packets"][0]["byte_range"] = [0, 4097]
    with pytest.raises(ValueError, match="byte_range"):
        call(trace)
