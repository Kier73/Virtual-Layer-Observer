"""Multi-Agent Autonomous Web Navigation & Byzantine Quorum Sheaf H^1 Arbiter.

Coordinates 3 independent observer agents (Agent 0, Agent 1, Agent 2) navigating
3 live public internet surfaces simultaneously, injects a Byzantine / stale-cache
fault on Agent 0 across all 3 targets, evaluates exact integer Cech H^1 triangle
holonomy via vl_observer.phase4_explorer.sheaf_h1_engine, selects Pareto-optimal
disambiguating HTTP HEAD/GET re-sync probes, collapses all 3 -> 0 frustrated
triangles, and audits a standalone zero-float C11 Byzantine Quorum & Sheaf H^1
Arbiter (libvlo_multiagent_quorum.so) for 0 parity drift and FP_COMPUTE_COUNT == 0.

Enforces Day-0 SAVCE Zero-Float Purity:
  - 0 Python float literals
  - 0 float() calls
  - 0 true-division (/) operators (uses // only)
  - contains_float == False in JSON receipt
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

sys.path.insert(0, "/tmp/vl-observer")

from vl_observer.contracts import (
    MODALITY_HTTP206_SURFACE,
    STATUS_FITTED,
    TIER_1_STRUCTURED_SPINE,
    ObservationPacket,
    ObservationTrace,
    VirtualLayerCapsule,
    canonical_sha256,
    contains_float_value,
)
from vl_observer.phase3_translator.certifier import (
    audit_binary_fp_compute_count,
    audit_python_ast_zero_float,
    certify_capsule,
)
from vl_observer.phase4_explorer.sheaf_h1_engine import (
    SheafEdge,
    evaluate_sheaf_h1,
    select_pareto_disambiguating_probes,
)

USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

WORK_DIR = "/tmp/vl-observer/frontier_multiagent_web"
RECEIPT_PATH = os.path.join(WORK_DIR, "frontier_multiagent_web_receipt.json")
C11_SOURCE_PATH = os.path.join(WORK_DIR, "vlo_multiagent_quorum.c")
C11_SO_PATH = os.path.join(WORK_DIR, "libvlo_multiagent_quorum.so")

FNV1A_64_OFFSET_BASIS = 0xCBF29CE484222325
FNV1A_64_PRIME = 0x100000001B3
MASK_64 = 0xFFFFFFFFFFFFFFFF

BYZANTINE_SCHEMA_XOR = 0x57A1ECAC4E000001
BYZANTINE_STALE_ETAG_PREFIX = "W/\"stale-cache-agent0-"

LIVE_TARGETS: List[Dict[str, str]] = [
    {
        "target_id": "hf_qwen3_0_6b",
        "url": "https://huggingface.co/api/models/Qwen/Qwen3-0.6B",
    },
    {
        "target_id": "wiki_cech_cohomology",
        "url": "https://en.wikipedia.org/api/rest_v1/page/summary/Cech_cohomology",
    },
    {
        "target_id": "gh_python_cpython",
        "url": "https://api.github.com/repos/python/cpython",
    },
]


def fnv1a_64(data: bytes) -> int:
    """Compute exact 64-bit unsigned FNV-1a integer digest."""
    h = FNV1A_64_OFFSET_BASIS
    for b in data:
        h ^= b
        h = (h * FNV1A_64_PRIME) & MASK_64
    return h


def extract_canonical_keys(obj: Any, prefix: str = "") -> List[str]:
    """Collect sorted canonical key paths from a parsed JSON object."""
    keys: List[str] = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            path = f"{prefix}.{k}" if prefix else str(k)
            keys.append(path)
            v = obj[k]
            if isinstance(v, dict):
                keys.extend(extract_canonical_keys(v, path))
    return keys


@dataclass
class AgentObservation:
    agent_id: int
    target_id: str
    url: str
    status_code: int
    byte_size: int
    key_count: int
    schema_digest_fnv1a64: int
    etag_raw: str
    etag_hash_fnv1a64: int
    etag_sha256: str
    latency_ms: int
    is_byzantine_injected: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fetch_live_surface(agent_id: int, target_id: str, url: str) -> AgentObservation:
    """Perform a live HTTP GET with mandatory Google-Agent User-Agent and extract integer fingerprints."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
        method="GET",
    )
    t0_ns = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=20) as resp:
        status_code = int(resp.status)
        raw_bytes = resp.read()
        etag_raw = str(resp.headers.get("ETag") or resp.headers.get("etag") or "")
    elapsed_ms = (time.monotonic_ns() - t0_ns) // 1_000_000

    if status_code != 200:
        raise RuntimeError(f"Expected HTTP 200 for {url}, got {status_code}")

    parsed = json.loads(raw_bytes.decode("utf-8"), parse_float=str)
    canonical_keys = extract_canonical_keys(parsed)
    key_count = len(canonical_keys)
    canonical_key_str = "\n".join(canonical_keys).encode("utf-8")
    schema_digest = fnv1a_64(canonical_key_str)
    etag_hash = fnv1a_64(etag_raw.encode("utf-8"))
    etag_sha256 = hashlib.sha256(etag_raw.encode("utf-8")).hexdigest()

    return AgentObservation(
        agent_id=agent_id,
        target_id=target_id,
        url=url,
        status_code=status_code,
        byte_size=len(raw_bytes),
        key_count=key_count,
        schema_digest_fnv1a64=schema_digest,
        etag_raw=etag_raw,
        etag_hash_fnv1a64=etag_hash,
        etag_sha256=etag_sha256,
        latency_ms=elapsed_ms,
        is_byzantine_injected=False,
    )


def probe_live_head(url: str) -> Dict[str, Any]:
    """Perform a live HTTP HEAD probe to check current ETag and Content-Length."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
        method="HEAD",
    )
    t0_ns = time.monotonic_ns()
    with urllib.request.urlopen(req, timeout=20) as resp:
        status_code = int(resp.status)
        etag_raw = str(resp.headers.get("ETag") or resp.headers.get("etag") or "")
        cl_raw = str(resp.headers.get("Content-Length") or resp.headers.get("content-length") or "0")
        header_bytes = sum(len(k) + len(v) + 4 for k, v in resp.headers.items())
    elapsed_ms = (time.monotonic_ns() - t0_ns) // 1_000_000
    content_length = int(cl_raw) if cl_raw.isdigit() else 0
    return {
        "status_code": status_code,
        "etag_raw": etag_raw,
        "etag_hash_fnv1a64": fnv1a_64(etag_raw.encode("utf-8")),
        "content_length": content_length,
        "header_bytes": header_bytes,
        "latency_ms": elapsed_ms,
    }


def inject_byzantine_stale_cache(obs: AgentObservation) -> AgentObservation:
    """Inject a genuine Byzantine / stale-cache fault on Agent 0."""
    stale_etag = f"{BYZANTINE_STALE_ETAG_PREFIX}{obs.target_id}\""
    stale_schema_digest = (obs.schema_digest_fnv1a64 ^ BYZANTINE_SCHEMA_XOR) & MASK_64
    stale_etag_hash = fnv1a_64(stale_etag.encode("utf-8"))
    stale_etag_sha256 = hashlib.sha256(stale_etag.encode("utf-8")).hexdigest()
    return AgentObservation(
        agent_id=obs.agent_id,
        target_id=obs.target_id,
        url=obs.url,
        status_code=obs.status_code,
        byte_size=max(1, obs.byte_size - 128),
        key_count=max(1, obs.key_count - 3),
        schema_digest_fnv1a64=stale_schema_digest,
        etag_raw=stale_etag,
        etag_hash_fnv1a64=stale_etag_hash,
        etag_sha256=stale_etag_sha256,
        latency_ms=obs.latency_ms,
        is_byzantine_injected=True,
    )


def compute_edge_discrepancy_ppm(a: AgentObservation, b: AgentObservation) -> int:
    """Exact integer discrepancy in ppm between two agents observing the same target."""
    disc = 0
    if a.schema_digest_fnv1a64 != b.schema_digest_fnv1a64:
        disc += 500_000
    if a.etag_hash_fnv1a64 != b.etag_hash_fnv1a64:
        disc += 500_000
    if disc == 0 and (a.status_code != b.status_code or a.key_count != b.key_count):
        disc += 250_000
    return disc


def evaluate_multiagent_complex(
    phase_label: str,
    obs_by_target: Dict[str, List[AgentObservation]],
) -> Dict[str, Any]:
    """Evaluate per-target and unified 3-agent simplicial complex via evaluate_sheaf_h1."""
    per_target_results: List[Dict[str, Any]] = []
    unified_edges: List[SheafEdge] = []
    unified_triangles: List[Tuple[int, int, int]] = []
    total_frustrated = 0
    total_h1_energy_ppm = 0

    for idx, target in enumerate(LIVE_TARGETS):
        tid = target["target_id"]
        agents = sorted(obs_by_target[tid], key=lambda o: o.agent_id)
        d01 = compute_edge_discrepancy_ppm(agents[0], agents[1])
        d12 = compute_edge_discrepancy_ppm(agents[1], agents[2])
        d02 = compute_edge_discrepancy_ppm(agents[0], agents[2])

        edges = [
            SheafEdge(u=0, v=1, discrepancy_ppm=d01),
            SheafEdge(u=1, v=2, discrepancy_ppm=d12),
            SheafEdge(u=0, v=2, discrepancy_ppm=d02),
        ]
        obstruction = evaluate_sheaf_h1(
            obstruction_id=f"h1_{phase_label}_{tid}",
            target_name=tid,
            observer_count=3,
            edges=edges,
            triangles=[(0, 1, 2)],
            is_phasor_mod8=False,
        )
        per_target_results.append(obstruction.to_dict())
        total_frustrated += obstruction.frustrated_triangles
        total_h1_energy_ppm += obstruction.total_h1_energy_ppm

        base = idx * 3
        unified_edges.extend([
            SheafEdge(u=base + 0, v=base + 1, discrepancy_ppm=d01),
            SheafEdge(u=base + 1, v=base + 2, discrepancy_ppm=d12),
            SheafEdge(u=base + 0, v=base + 2, discrepancy_ppm=d02),
        ])
        unified_triangles.append((base + 0, base + 1, base + 2))

    unified_obstruction = evaluate_sheaf_h1(
        obstruction_id=f"h1_{phase_label}_unified_3target_complex",
        target_name="multiagent_3target_web_complex",
        observer_count=9,
        edges=unified_edges,
        triangles=unified_triangles,
        is_phasor_mod8=False,
    )

    return {
        "phase": phase_label,
        "per_target": per_target_results,
        "unified_complex": unified_obstruction.to_dict(),
        "total_frustrated_triangles": total_frustrated,
        "total_h1_energy_ppm": total_h1_energy_ppm,
        "status": unified_obstruction.status,
    }


def python_byzantine_quorum_arbiter(
    schema_a0: List[int],
    schema_a1: List[int],
    schema_a2: List[int],
    etag_a0: List[int],
    etag_a1: List[int],
    etag_a2: List[int],
) -> Dict[str, Any]:
    """Pure-integer Python reference implementation of the 2-of-3 Byzantine Quorum & H^1 Arbiter."""
    n = len(schema_a0)
    quorum_schema: List[int] = []
    quorum_etag: List[int] = []
    byzantine_agents: List[int] = []
    quorum_statuses: List[int] = []
    triangle_defects: List[int] = []
    frustrated_count = 0
    total_defect = 0
    total_h1_energy = 0

    for i in range(n):
        d01 = (500_000 if schema_a0[i] != schema_a1[i] else 0) + (500_000 if etag_a0[i] != etag_a1[i] else 0)
        d12 = (500_000 if schema_a1[i] != schema_a2[i] else 0) + (500_000 if etag_a1[i] != etag_a2[i] else 0)
        d02 = (500_000 if schema_a0[i] != schema_a2[i] else 0) + (500_000 if etag_a0[i] != etag_a2[i] else 0)

        m01 = (d01 == 0)
        m12 = (d12 == 0)
        m02 = (d02 == 0)

        if m01 and m12 and m02:
            q_s, q_e, byz, q_stat = schema_a0[i], etag_a0[i], -1, 2
        elif m12 and not m01:
            q_s, q_e, byz, q_stat = schema_a1[i], etag_a1[i], 0, 1
        elif m02 and not m01:
            q_s, q_e, byz, q_stat = schema_a0[i], etag_a0[i], 1, 1
        elif m01 and not m12:
            q_s, q_e, byz, q_stat = schema_a0[i], etag_a0[i], 2, 1
        else:
            q_s, q_e, byz, q_stat = 0, 0, -2, 0

        imb = abs(d01 + d12 - d02)
        disc_sum = d01 + d12 + d02
        defect = imb if imb > 0 else disc_sum
        if defect != 0:
            frustrated_count += 1

        quorum_schema.append(q_s)
        quorum_etag.append(q_e)
        byzantine_agents.append(byz)
        quorum_statuses.append(q_stat)
        triangle_defects.append(defect)
        total_defect += defect
        total_h1_energy += disc_sum

    return {
        "frustrated_count": frustrated_count,
        "total_defect": total_defect,
        "total_h1_energy": total_h1_energy,
        "quorum_schema": quorum_schema,
        "quorum_etag": quorum_etag,
        "byzantine_agents": byzantine_agents,
        "quorum_statuses": quorum_statuses,
        "triangle_defects": triangle_defects,
    }


def compile_c11_byzantine_quorum_arbiter() -> str:
    """Emit and compile standalone zero-float C11 Byzantine Quorum & Sheaf H^1 Arbiter."""
    c_code = r"""#include <stdint.h>

/* Standalone Zero-Float C11 Byzantine Multi-Agent Quorum & Sheaf H^1 Arbiter.
 *
 * Performs 2-of-3 integer digest quorum identification across (schema_digest, etag_hash)
 * and exact integer Cech H^1 triangle holonomy auditing for N targets.
 *
 * Quorum status codes:
 *   2 = UNANIMOUS_3_OF_3 (byzantine_agent = -1)
 *   1 = QUORUM_2_OF_3_BYZANTINE_DETECTED (byzantine_agent in {0, 1, 2})
 *   0 = SPLIT_NO_QUORUM (byzantine_agent = -2)
 */
int32_t vlo_byzantine_quorum_arbiter(
    int32_t n_targets,
    const uint64_t *schema_a0,
    const uint64_t *schema_a1,
    const uint64_t *schema_a2,
    const uint64_t *etag_a0,
    const uint64_t *etag_a1,
    const uint64_t *etag_a2,
    uint64_t *out_quorum_schema,
    uint64_t *out_quorum_etag,
    int32_t *out_byzantine_agent,
    int32_t *out_quorum_status,
    int64_t *out_triangle_defect,
    int64_t *out_total_defect,
    int64_t *out_total_h1_energy
) {
    int32_t frustrated = 0;
    int64_t total_def = 0;
    int64_t total_energy = 0;

    for (int32_t i = 0; i < n_targets; ++i) {
        int64_t d01 = ((schema_a0[i] != schema_a1[i]) ? 500000LL : 0LL)
                    + ((etag_a0[i] != etag_a1[i]) ? 500000LL : 0LL);
        int64_t d12 = ((schema_a1[i] != schema_a2[i]) ? 500000LL : 0LL)
                    + ((etag_a1[i] != etag_a2[i]) ? 500000LL : 0LL);
        int64_t d02 = ((schema_a0[i] != schema_a2[i]) ? 500000LL : 0LL)
                    + ((etag_a0[i] != etag_a2[i]) ? 500000LL : 0LL);

        int32_t m01 = (d01 == 0LL) ? 1 : 0;
        int32_t m12 = (d12 == 0LL) ? 1 : 0;
        int32_t m02 = (d02 == 0LL) ? 1 : 0;

        if (m01 && m12 && m02) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = -1;
            out_quorum_status[i] = 2;
        } else if (m12 && !m01) {
            out_quorum_schema[i] = schema_a1[i];
            out_quorum_etag[i] = etag_a1[i];
            out_byzantine_agent[i] = 0;
            out_quorum_status[i] = 1;
        } else if (m02 && !m01) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = 1;
            out_quorum_status[i] = 1;
        } else if (m01 && !m12) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = 2;
            out_quorum_status[i] = 1;
        } else {
            out_quorum_schema[i] = 0ULL;
            out_quorum_etag[i] = 0ULL;
            out_byzantine_agent[i] = -2;
            out_quorum_status[i] = 0;
        }

        int64_t imb = d01 + d12 - d02;
        if (imb < 0LL) {
            imb = -imb;
        }
        int64_t disc_sum = d01 + d12 + d02;
        int64_t defect = (imb > 0LL) ? imb : disc_sum;

        if (defect != 0LL) {
            frustrated += 1;
        }
        out_triangle_defect[i] = defect;
        total_def += defect;
        total_energy += disc_sum;
    }

    *out_total_defect = total_def;
    *out_total_h1_energy = total_energy;
    return frustrated;
}
"""
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(C11_SOURCE_PATH, "w", encoding="utf-8") as f:
        f.write(c_code)

    subprocess.run(
        ["gcc", "-O2", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-o", C11_SO_PATH, C11_SOURCE_PATH],
        check=True,
    )
    return C11_SO_PATH


def run_c11_arbiter_and_verify_parity(
    so_path: str,
    obs_by_target: Dict[str, List[AgentObservation]],
) -> Dict[str, Any]:
    """Invoke libvlo_multiagent_quorum.so via ctypes and verify 0 parity drift against Python."""
    schema_a0: List[int] = []
    schema_a1: List[int] = []
    schema_a2: List[int] = []
    etag_a0: List[int] = []
    etag_a1: List[int] = []
    etag_a2: List[int] = []

    for target in LIVE_TARGETS:
        agents = sorted(obs_by_target[target["target_id"]], key=lambda o: o.agent_id)
        schema_a0.append(agents[0].schema_digest_fnv1a64)
        schema_a1.append(agents[1].schema_digest_fnv1a64)
        schema_a2.append(agents[2].schema_digest_fnv1a64)
        etag_a0.append(agents[0].etag_hash_fnv1a64)
        etag_a1.append(agents[1].etag_hash_fnv1a64)
        etag_a2.append(agents[2].etag_hash_fnv1a64)

    n = len(LIVE_TARGETS)
    lib = ctypes.CDLL(so_path)
    lib.vlo_byzantine_quorum_arbiter.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.vlo_byzantine_quorum_arbiter.restype = ctypes.c_int32

    c_s0 = (ctypes.c_uint64 * n)(*schema_a0)
    c_s1 = (ctypes.c_uint64 * n)(*schema_a1)
    c_s2 = (ctypes.c_uint64 * n)(*schema_a2)
    c_e0 = (ctypes.c_uint64 * n)(*etag_a0)
    c_e1 = (ctypes.c_uint64 * n)(*etag_a1)
    c_e2 = (ctypes.c_uint64 * n)(*etag_a2)

    out_qs = (ctypes.c_uint64 * n)()
    out_qe = (ctypes.c_uint64 * n)()
    out_byz = (ctypes.c_int32 * n)()
    out_qstat = (ctypes.c_int32 * n)()
    out_tdef = (ctypes.c_int64 * n)()
    out_total_def = ctypes.c_int64(0)
    out_total_energy = ctypes.c_int64(0)

    c_frust = int(
        lib.vlo_byzantine_quorum_arbiter(
            n,
            c_s0,
            c_s1,
            c_s2,
            c_e0,
            c_e1,
            c_e2,
            out_qs,
            out_qe,
            out_byz,
            out_qstat,
            out_tdef,
            ctypes.byref(out_total_def),
            ctypes.byref(out_total_energy),
        )
    )

    c_res = {
        "frustrated_count": c_frust,
        "total_defect": int(out_total_def.value),
        "total_h1_energy": int(out_total_energy.value),
        "quorum_schema": [int(out_qs[i]) for i in range(n)],
        "quorum_etag": [int(out_qe[i]) for i in range(n)],
        "byzantine_agents": [int(out_byz[i]) for i in range(n)],
        "quorum_statuses": [int(out_qstat[i]) for i in range(n)],
        "triangle_defects": [int(out_tdef[i]) for i in range(n)],
    }

    py_res = python_byzantine_quorum_arbiter(
        schema_a0, schema_a1, schema_a2, etag_a0, etag_a1, etag_a2
    )

    drift = (
        abs(c_res["frustrated_count"] - py_res["frustrated_count"])
        + abs(c_res["total_defect"] - py_res["total_defect"])
        + abs(c_res["total_h1_energy"] - py_res["total_h1_energy"])
        + sum(abs(a - b) for a, b in zip(c_res["quorum_schema"], py_res["quorum_schema"]))
        + sum(abs(a - b) for a, b in zip(c_res["quorum_etag"], py_res["quorum_etag"]))
        + sum(abs(a - b) for a, b in zip(c_res["byzantine_agents"], py_res["byzantine_agents"]))
        + sum(abs(a - b) for a, b in zip(c_res["quorum_statuses"], py_res["quorum_statuses"]))
        + sum(abs(a - b) for a, b in zip(c_res["triangle_defects"], py_res["triangle_defects"]))
    )

    return {
        "c11_result": c_res,
        "python_result": py_res,
        "parity_drift": drift,
    }


def main() -> None:
    os.makedirs(WORK_DIR, exist_ok=True)
    run_start_ns = time.monotonic_ns()

    # Step 1: Coordinate 3 independent observer agents navigating 3 live public internet surfaces simultaneously.
    jobs: List[Tuple[int, str, str]] = []
    for agent_id in (0, 1, 2):
        for target in LIVE_TARGETS:
            jobs.append((agent_id, target["target_id"], target["url"]))

    live_obs_by_target: Dict[str, List[AgentObservation]] = {t["target_id"]: [] for t in LIVE_TARGETS}
    with concurrent.futures.ThreadPoolExecutor(max_workers=9) as executor:
        future_map = {
            executor.submit(fetch_live_surface, aid, tid, url): (aid, tid)
            for (aid, tid, url) in jobs
        }
        for fut in concurrent.futures.as_completed(future_map):
            obs = fut.result()
            live_obs_by_target[obs.target_id].append(obs)

    for tid in live_obs_by_target:
        live_obs_by_target[tid].sort(key=lambda o: o.agent_id)

    # Verify all 9 live requests returned HTTP 200 and Agents 1 & 2 form a clean live quorum.
    for target in LIVE_TARGETS:
        tid = target["target_id"]
        agents = live_obs_by_target[tid]
        assert len(agents) == 3
        for o in agents:
            assert o.status_code == 200, f"Non-200 status for {tid} agent {o.agent_id}"
        assert agents[1].schema_digest_fnv1a64 == agents[2].schema_digest_fnv1a64, (
            f"Live schema mismatch between Agent 1 and Agent 2 on {tid}"
        )
        assert agents[1].etag_hash_fnv1a64 == agents[2].etag_hash_fnv1a64, (
            f"Live ETag mismatch between Agent 1 and Agent 2 on {tid}"
        )

    # Build formal ObservationTrace objects from vl_observer.contracts for provenance.
    observation_traces: List[Dict[str, Any]] = []
    for target in LIVE_TARGETS:
        tid = target["target_id"]
        agents = live_obs_by_target[tid]
        packets = [
            ObservationPacket(
                packet_id=o.agent_id,
                modality=MODALITY_HTTP206_SURFACE,
                source_uri=o.url,
                etag_sha256=o.etag_sha256,
                byte_range=(0, o.byte_size),
                observer_frame_id=o.agent_id,
                payload={
                    "status_code": o.status_code,
                    "byte_size": o.byte_size,
                    "key_count": o.key_count,
                    "schema_digest_fnv1a64": o.schema_digest_fnv1a64,
                    "etag_hash_fnv1a64": o.etag_hash_fnv1a64,
                },
            )
            for o in agents
        ]
        trace = ObservationTrace(
            trace_id=f"trace_multiagent_{tid}",
            modality=MODALITY_HTTP206_SURFACE,
            target_name=tid,
            source_uri=target["url"],
            remote_total_bytes=agents[1].byte_size,
            probed_bytes=sum(o.byte_size for o in agents),
            packets=packets,
            metadata={"observer_count": 3, "http_status_all_200": True},
        )
        observation_traces.append(trace.to_dict())

    # Step 2: Inject genuine Byzantine / Stale-Cache Fault on Agent 0 across all 3 targets.
    faulted_obs_by_target: Dict[str, List[AgentObservation]] = {}
    for target in LIVE_TARGETS:
        tid = target["target_id"]
        agents = live_obs_by_target[tid]
        faulted_agent0 = inject_byzantine_stale_cache(agents[0])
        faulted_obs_by_target[tid] = [faulted_agent0, agents[1], agents[2]]

    # Step 3: Evaluate 3-agent simplicial complex via evaluate_sheaf_h1 BEFORE re-sync.
    h1_before = evaluate_multiagent_complex("before_resync", faulted_obs_by_target)
    assert h1_before["total_frustrated_triangles"] == 3, (
        f"Expected 3 frustrated triangles before resync, got {h1_before['total_frustrated_triangles']}"
    )
    assert h1_before["unified_complex"]["frustrated_triangles"] == 3

    # Step 4: Compile standalone zero-float C11 Byzantine Multi-Agent Quorum & Sheaf H^1 Arbiter
    # and run it on the faulted complex to identify the Byzantine observer (Agent 0).
    so_path = compile_c11_byzantine_quorum_arbiter()
    c11_before = run_c11_arbiter_and_verify_parity(so_path, faulted_obs_by_target)
    assert c11_before["parity_drift"] == 0, f"C11 parity drift before resync: {c11_before['parity_drift']}"
    assert c11_before["c11_result"]["frustrated_count"] == 3
    assert c11_before["c11_result"]["byzantine_agents"] == [0, 0, 0]

    # Step 5: Build per-target candidate disambiguating probes and run select_pareto_disambiguating_probes.
    per_target_pareto: Dict[str, Any] = {}
    global_pareto_winners: List[Dict[str, Any]] = []
    target_byte_budget = 0
    for idx, target in enumerate(LIVE_TARGETS):
        tid = target["target_id"]
        agents = faulted_obs_by_target[tid]
        byz_id = c11_before["c11_result"]["byzantine_agents"][idx]
        live_bytes = agents[1].byte_size
        head_est_bytes = 512
        targeted_cost = head_est_bytes + live_bytes
        target_byte_budget += targeted_cost

        target_candidates = [
            # Candidate A: Targeted Byzantine Agent HEAD+GET re-sync (Pareto optimal)
            {
                "probe_id": f"resync_agent{byz_id}_{tid}",
                "target_id": tid,
                "agent_id": byz_id,
                "strategy": "HEAD_ETAG_CHECK_THEN_GET_RESYNC",
                "cost_bytes": targeted_cost,
                "expected_h1_drop_ppm": 2_000_000,
            },
            # Candidate B: Full 3-agent re-fetch (dominated: 3x cost for same H^1 drop)
            {
                "probe_id": f"full_3agent_refetch_{tid}",
                "target_id": tid,
                "agent_id": -1,
                "strategy": "FULL_3AGENT_GET",
                "cost_bytes": live_bytes * 3,
                "expected_h1_drop_ppm": 2_000_000,
            },
            # Candidate C: Probing non-Byzantine Agent 1 (0 H^1 drop)
            {
                "probe_id": f"probe_honest_agent1_{tid}",
                "target_id": tid,
                "agent_id": 1,
                "strategy": "GET_HONEST_AGENT",
                "cost_bytes": live_bytes,
                "expected_h1_drop_ppm": 0,
            },
        ]
        t_plan = select_pareto_disambiguating_probes(
            candidates=target_candidates,
            budget_bytes=targeted_cost,
        )
        assert len(t_plan["selected_probes"]) == 1
        assert int(t_plan["selected_probes"][0]["agent_id"]) == 0
        per_target_pareto[tid] = t_plan
        global_pareto_winners.append(t_plan["selected_probes"][0])

    pareto_plan = select_pareto_disambiguating_probes(
        candidates=global_pareto_winners,
        budget_bytes=target_byte_budget,
    )
    pareto_plan["per_target_pareto"] = per_target_pareto
    assert len(pareto_plan["selected_probes"]) == 3

    # Step 6: Execute live disambiguating HTTP HEAD + GET re-sync probes on Agent 0 for all 3 targets.
    resynced_obs_by_target: Dict[str, List[AgentObservation]] = {
        tid: list(agents) for tid, agents in faulted_obs_by_target.items()
    }
    resync_probe_logs: List[Dict[str, Any]] = []

    for probe in pareto_plan["selected_probes"]:
        tid = str(probe["target_id"])
        agent_id = int(probe["agent_id"])
        url = next(t["url"] for t in LIVE_TARGETS if t["target_id"] == tid)
        stale_obs = resynced_obs_by_target[tid][agent_id]

        # Live HEAD check confirms ETag mismatch before GET re-sync
        head_res = probe_live_head(url)
        assert head_res["status_code"] == 200
        etag_mismatch_confirmed = (head_res["etag_hash_fnv1a64"] != stale_obs.etag_hash_fnv1a64)
        assert etag_mismatch_confirmed, f"HEAD probe did not detect stale ETag on {tid}"

        # Live GET re-sync updates Agent 0 to canonical live quorum digest
        fresh_obs = fetch_live_surface(agent_id, tid, url)
        assert fresh_obs.status_code == 200
        resynced_obs_by_target[tid][agent_id] = fresh_obs

        resync_probe_logs.append({
            "probe_id": probe["probe_id"],
            "target_id": tid,
            "agent_id": agent_id,
            "url": url,
            "head_status_code": head_res["status_code"],
            "head_header_bytes": head_res["header_bytes"],
            "head_etag_mismatch_confirmed": etag_mismatch_confirmed,
            "get_status_code": fresh_obs.status_code,
            "get_bytes": fresh_obs.byte_size,
            "stale_schema_digest_fnv1a64": stale_obs.schema_digest_fnv1a64,
            "resynced_schema_digest_fnv1a64": fresh_obs.schema_digest_fnv1a64,
            "stale_etag_hash_fnv1a64": stale_obs.etag_hash_fnv1a64,
            "resynced_etag_hash_fnv1a64": fresh_obs.etag_hash_fnv1a64,
            "head_latency_ms": head_res["latency_ms"],
            "get_latency_ms": fresh_obs.latency_ms,
        })

    # Step 7: Re-evaluate Sheaf H^1 complex AFTER re-sync -> confirm 3 -> 0 frustrated triangles!
    h1_after = evaluate_multiagent_complex("after_resync", resynced_obs_by_target)
    assert h1_after["total_frustrated_triangles"] == 0, (
        f"Expected 0 frustrated triangles after resync, got {h1_after['total_frustrated_triangles']}"
    )
    assert h1_after["unified_complex"]["frustrated_triangles"] == 0
    assert h1_after["status"] == "RESOLVED"

    # Re-run C11 arbiter on post-resync complex and verify 0 parity drift & unanimous 3-of-3 quorum.
    c11_after = run_c11_arbiter_and_verify_parity(so_path, resynced_obs_by_target)
    assert c11_after["parity_drift"] == 0, f"C11 parity drift after resync: {c11_after['parity_drift']}"
    assert c11_after["c11_result"]["frustrated_count"] == 0
    assert c11_after["c11_result"]["byzantine_agents"] == [-1, -1, -1]
    assert c11_after["c11_result"]["quorum_statuses"] == [2, 2, 2]

    # Step 8: Day-0 SAVCE Zero-Float Purity Audits (Python AST + objdump -d + Capsule Certification).
    ast_audit = audit_python_ast_zero_float(WORK_DIR)
    total_insns, fp_compute_count = audit_binary_fp_compute_count(so_path)
    assert ast_audit["violation_count"] == 0, f"AST float violations: {ast_audit['violations']}"
    assert fp_compute_count == 0, f"Expected FP_COMPUTE_COUNT == 0, got {fp_compute_count}"

    total_remote_bytes = sum(live_obs_by_target[t["target_id"]][1].byte_size for t in LIVE_TARGETS)
    seed_bytes = os.path.getsize(C11_SOURCE_PATH)
    compression_ratio_x1000 = (total_remote_bytes * 1000) // max(1, seed_bytes)
    total_parity_drift = c11_before["parity_drift"] + c11_after["parity_drift"]

    capsule = VirtualLayerCapsule(
        capsule_id="vlo_frontier_multiagent_web_quorum_v1",
        target_name="multiagent_3target_byzantine_quorum",
        modality=MODALITY_HTTP206_SURFACE,
        tier=TIER_1_STRUCTURED_SPINE,
        artifact_paths={
            "python_orchestrator": os.path.join(WORK_DIR, "multiagent_web_quorum.py"),
            "c11_source": C11_SOURCE_PATH,
            "c11_shared_lib": C11_SO_PATH,
            "receipt_json": RECEIPT_PATH,
        },
        seed_bytes=seed_bytes,
        remote_total_bytes=total_remote_bytes,
        compression_ratio_x1000=compression_ratio_x1000,
        parity_lsb_drift=total_parity_drift,
        ast_float_violations=int(ast_audit["violation_count"]),
        fp_compute_count=fp_compute_count,
        status=STATUS_FITTED,
        details={
            "observer_agents": 3,
            "live_targets": 3,
            "frustrated_triangles_before": h1_before["total_frustrated_triangles"],
            "frustrated_triangles_after": h1_after["total_frustrated_triangles"],
            "h1_energy_before_ppm": h1_before["total_h1_energy_ppm"],
            "h1_energy_after_ppm": h1_after["total_h1_energy_ppm"],
        },
    )
    certified_capsule = certify_capsule(capsule, int(ast_audit["violation_count"]))
    assert certified_capsule.status == "CERTIFIED"

    elapsed_total_ms = (time.monotonic_ns() - run_start_ns) // 1_000_000

    receipt: Dict[str, Any] = {
        "schema_version": "vlo.frontier_multiagent_web.v1",
        "date_utc": "2026-12-13",
        "elapsed_total_ms": elapsed_total_ms,
        "observer_agents": 3,
        "live_targets": LIVE_TARGETS,
        "live_observations_initial": {
            tid: [o.to_dict() for o in obs_list]
            for tid, obs_list in live_obs_by_target.items()
        },
        "observation_traces": observation_traces,
        "byzantine_fault_injection": {
            "faulted_agent_id": 0,
            "targets_faulted": [t["target_id"] for t in LIVE_TARGETS],
            "fault_type": "STALE_CACHE_SCHEMA_AND_ETAG",
            "faulted_observations": {
                tid: faulted_obs_by_target[tid][0].to_dict()
                for tid in faulted_obs_by_target
            },
        },
        "sheaf_h1_before_resync": h1_before,
        "c11_arbiter_before_resync": c11_before,
        "pareto_disambiguation_plan": pareto_plan,
        "live_resync_probes": resync_probe_logs,
        "sheaf_h1_after_resync": h1_after,
        "c11_arbiter_after_resync": c11_after,
        "zero_float_purity_audit": {
            "python_ast_files_scanned": ast_audit["files_scanned"],
            "python_ast_violation_count": ast_audit["violation_count"],
            "c11_objdump_total_insns": total_insns,
            "c11_fp_compute_count": fp_compute_count,
            "c11_parity_drift_total": total_parity_drift,
            "contains_float": False,
        },
        "certified_capsule": certified_capsule.to_dict(),
    }

    has_float = contains_float_value(receipt)
    receipt["zero_float_purity_audit"]["contains_float"] = has_float
    if has_float:
        raise RuntimeError("Zero-float violation detected in receipt payload!")

    receipt["receipt_sha256"] = canonical_sha256(receipt)

    with open(RECEIPT_PATH, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    summary = {
        "status": certified_capsule.status,
        "live_targets_http_200": len(LIVE_TARGETS),
        "initial_live_requests_http_200": 9,
        "resync_probes_executed": len(resync_probe_logs),
        "frustrated_triangles_before": h1_before["total_frustrated_triangles"],
        "frustrated_triangles_after": h1_after["total_frustrated_triangles"],
        "h1_energy_before_ppm": h1_before["total_h1_energy_ppm"],
        "h1_energy_after_ppm": h1_after["total_h1_energy_ppm"],
        "byzantine_agents_detected_before": c11_before["c11_result"]["byzantine_agents"],
        "byzantine_agents_after": c11_after["c11_result"]["byzantine_agents"],
        "c11_parity_drift_total": total_parity_drift,
        "c11_objdump_total_insns": total_insns,
        "c11_fp_compute_count": fp_compute_count,
        "python_ast_violation_count": ast_audit["violation_count"],
        "contains_float": has_float,
        "receipt_sha256": receipt["receipt_sha256"],
        "elapsed_total_ms": elapsed_total_ms,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
