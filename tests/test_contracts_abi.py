"""Zero-float unit tests for VLO <-> The Virtual Layer ABI alignment (#64 findings #3 & #4).

Verifies:
  1. `domain_sha256` matches `SHA256(domain || 0x00 || canonical_bytes)` with `ensure_ascii=False`
     (exact byte parity with `vl.canonical.domain_digest`, including non-ASCII UTF-8).
  2. Epistemic status alignment (`certified_ground`/`hypothesis`/`refused` + `k3_status` + `conflict_h1`),
     including fail-closed refusal when `conflict_h1=True`.
  3. `certify_capsule` fails closed under `conflict_h1=True` and certifies when `conflict_h1=False`.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vl_observer.contracts import (
    DOMAIN_OBSERVATION_TRACE,
    DOMAIN_VIRTUAL_LAYER_CAPSULE,
    K3_FALSE,
    K3_TRUE,
    K3_UNKNOWN,
    MODALITY_SEMANTIC_GENOMIC,
    STATUS_CERTIFIED,
    STATUS_FITTED,
    STATUS_REFUTED,
    TIER_1_STRUCTURED_SPINE,
    VL_STATUS_CERTIFIED_GROUND,
    VL_STATUS_HYPOTHESIS,
    VL_STATUS_REFUSED,
    ObservationTrace,
    VirtualLayerCapsule,
    canonical_bytes,
    canonical_sha256,
    domain_sha256,
    to_vl_epistemic_tag,
)
from vl_observer.phase3_translator.certifier import certify_capsule


class TestContractsABI(unittest.TestCase):
    def test_domain_sha256_utf8_parity(self) -> None:
        payload = {"b": 2, "a": "caf\u00e9-\u03bb", "nested": [1, True, None]}
        expected_body = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        self.assertEqual(canonical_bytes(payload), expected_body)

        domain = "vl.observer.test.v1"
        expected = hashlib.sha256(domain.encode("utf-8") + b"\x00" + expected_body).hexdigest()
        self.assertEqual(domain_sha256(domain, payload), expected)
        self.assertEqual(canonical_sha256(payload, domain=domain), expected)
        self.assertNotEqual(domain_sha256(domain, payload), canonical_sha256(payload))

    def test_domain_sha256_rejects_invalid_domain_and_floats(self) -> None:
        with self.assertRaises(ValueError):
            domain_sha256("", {"x": 1})
        with self.assertRaises(ValueError):
            domain_sha256("bad\x00domain", {"x": 1})
        # Construct a float at runtime via json.loads so this test file stays 0-float AST pure
        float_payload = json.loads('{"bad": 1.5}')
        with self.assertRaises(ValueError):
            canonical_bytes(float_payload)
        with self.assertRaises(ValueError):
            domain_sha256("vl.test.v1", float_payload)

    def test_epistemic_status_alignment_and_h1_fail_closed(self) -> None:
        self.assertEqual(
            to_vl_epistemic_tag(STATUS_CERTIFIED, conflict_h1=False),
            {
                "epistemic_status": VL_STATUS_CERTIFIED_GROUND,
                "k3_status": K3_TRUE,
                "conflict_h1": False,
            },
        )
        # Fail-closed when H^1 conflict is unresolved
        self.assertEqual(
            to_vl_epistemic_tag(STATUS_CERTIFIED, conflict_h1=True),
            {
                "epistemic_status": VL_STATUS_REFUSED,
                "k3_status": K3_UNKNOWN,
                "conflict_h1": True,
            },
        )
        self.assertEqual(
            to_vl_epistemic_tag(STATUS_FITTED, conflict_h1=False),
            {
                "epistemic_status": VL_STATUS_HYPOTHESIS,
                "k3_status": K3_UNKNOWN,
                "conflict_h1": False,
            },
        )
        self.assertEqual(
            to_vl_epistemic_tag(STATUS_REFUTED, conflict_h1=True),
            {
                "epistemic_status": VL_STATUS_REFUSED,
                "k3_status": K3_FALSE,
                "conflict_h1": True,
            },
        )

    def test_capsule_and_trace_domain_digests_and_certifier(self) -> None:
        trace = ObservationTrace(
            trace_id="t1",
            modality=MODALITY_SEMANTIC_GENOMIC,
            target_name="nl_boot",
            source_uri="genomic://semantic/nl_boot",
            remote_total_bytes=64,
            probed_bytes=64,
        )
        expected_trace_hash = domain_sha256(
            DOMAIN_OBSERVATION_TRACE,
            {
                "trace_id": "t1",
                "modality": MODALITY_SEMANTIC_GENOMIC,
                "target_name": "nl_boot",
                "probed_bytes": 64,
                "remote_total_bytes": 64,
                "packet_count": 0,
            },
        )
        self.assertEqual(trace.provenance_hash(), expected_trace_hash)

        cap_ok = VirtualLayerCapsule(
            capsule_id="cap_ok",
            target_name="nl_boot",
            modality=MODALITY_SEMANTIC_GENOMIC,
            tier=TIER_1_STRUCTURED_SPINE,
            artifact_paths={},
            seed_bytes=64,
            remote_total_bytes=64,
            compression_ratio_x1000=1000,
            parity_lsb_drift=0,
            ast_float_violations=0,
            fp_compute_count=0,
            status=STATUS_FITTED,
            conflict_h1=False,
        )
        certify_capsule(cap_ok, ast_violations=0)
        self.assertEqual(cap_ok.status, STATUS_CERTIFIED)
        d_ok = cap_ok.to_dict()
        self.assertEqual(d_ok["vl_epistemic_status"], VL_STATUS_CERTIFIED_GROUND)
        self.assertEqual(d_ok["k3_status"], K3_TRUE)
        self.assertFalse(d_ok["conflict_h1"])
        self.assertEqual(cap_ok.domain_digest(), domain_sha256(DOMAIN_VIRTUAL_LAYER_CAPSULE, d_ok))

        cap_h1 = VirtualLayerCapsule(
            capsule_id="cap_h1",
            target_name="nl_boot",
            modality=MODALITY_SEMANTIC_GENOMIC,
            tier=TIER_1_STRUCTURED_SPINE,
            artifact_paths={},
            seed_bytes=64,
            remote_total_bytes=64,
            compression_ratio_x1000=1000,
            parity_lsb_drift=0,
            ast_float_violations=0,
            fp_compute_count=0,
            status=STATUS_FITTED,
            conflict_h1=True,
        )
        certify_capsule(cap_h1, ast_violations=0)
        self.assertEqual(cap_h1.status, STATUS_REFUTED)
        d_h1 = cap_h1.to_dict()
        self.assertEqual(d_h1["vl_epistemic_status"], VL_STATUS_REFUSED)
        self.assertEqual(d_h1["k3_status"], K3_FALSE)
        self.assertTrue(d_h1["conflict_h1"])


if __name__ == "__main__":
    unittest.main()
