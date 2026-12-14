"""End-to-End Live Client-Daemon Runner & SAVCE Zero-Float Auditor for VLO <-> GTN v2.2 Bridge.

Executes:
  1. Compile vlo_daemon_ipc.c -> libvlo_daemon_ipc.so & audit via objdump -d (FP_COMPUTE_COUNT = 0)
  2. Start persistent Unix-domain socket daemon (vlo_gtn_daemon.py)
  3. Execute 4 sequential live RPC calls against Qwen/Qwen3-0.6B:
       (1) OBSERVE_AND_COMPILE
       (2) CACHE_HIT_QUERY
       (3) ETAG_412_DRIFT_RECOVERY
       (4) GTN_BRIDGE_INSPECT
     followed by clean SHUTDOWN
  4. Audit /tmp/vl-observer/frontier_daemon_bridge/ for 0 AST float violations
  5. Emit strictly-integer frontier_daemon_bridge_receipt.json (contains_float: false)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict

BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
VLO_ROOT = os.path.dirname(BRIDGE_DIR)
GTN_ROOT = os.environ.get("VLO_GTN_ROOT", "")

for _p in (VLO_ROOT, GTN_ROOT, BRIDGE_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from vl_observer.contracts import contains_float_value
from vl_observer.phase3_translator.certifier import (
    audit_binary_fp_compute_count,
    audit_python_ast_zero_float,
)
from gtn.savce_audit import audit_elf_objdump, audit_python_package
from vlo_gtn_daemon import IPCKernelBridge, call_daemon_rpc


TARGET_REPO = "Qwen/Qwen3-0.6B"


def compile_ipc_library(c_path: str, so_path: str) -> Dict[str, Any]:
    cmd = [
        "gcc",
        "-O2",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        "-o",
        so_path,
        c_path,
    ]
    subprocess.run(cmd, check=True)
    total_insns_vlo, fp_count_vlo = audit_binary_fp_compute_count(so_path)
    gtn_elf_audit = audit_elf_objdump(so_path)
    with open(so_path, "rb") as fh:
        so_bytes = fh.read()
    return {
        "c_source_path": c_path,
        "shared_lib_path": so_path,
        "shared_lib_bytes": len(so_bytes),
        "shared_lib_sha256": hashlib.sha256(so_bytes).hexdigest(),
        "vlo_objdump_total_insns": int(total_insns_vlo),
        "vlo_objdump_fp_compute_count": int(fp_count_vlo),
        "gtn_objdump_total_insns": int(gtn_elf_audit["total_instructions"]),
        "gtn_objdump_fp_compute_count": int(gtn_elf_audit["fp_compute_count"]),
        "fp_compute_count": int(fp_count_vlo) + int(gtn_elf_audit["fp_compute_count"]),
        "zero_float_verified": (int(fp_count_vlo) == 0 and bool(gtn_elf_audit["zero_float_verified"])),
    }


def main() -> int:
    os.makedirs(BRIDGE_DIR, exist_ok=True)
    c_path = os.path.join(BRIDGE_DIR, "vlo_daemon_ipc.c")
    so_path = os.path.join(BRIDGE_DIR, "libvlo_daemon_ipc.so")
    sock_path = os.path.join(BRIDGE_DIR, "vlo_gtn_daemon.sock")
    daemon_script = os.path.join(BRIDGE_DIR, "vlo_gtn_daemon.py")
    registry_path = os.path.join(BRIDGE_DIR, "structural_memory_registry.json")
    receipt_path = os.path.join(BRIDGE_DIR, "frontier_daemon_bridge_receipt.json")

    # Clean stale registry so RPC 1 performs a fresh live observation
    if os.path.exists(registry_path):
        os.unlink(registry_path)

    # 1. Compile & audit C11 IPC library
    c11_audit = compile_ipc_library(c_path, so_path)
    if not c11_audit["zero_float_verified"]:
        raise RuntimeError("C11 IPC library failed zero-float objdump audit")

    ipc = IPCKernelBridge(so_path)

    # 2. Launch persistent Unix-domain socket daemon
    t_start = time.monotonic_ns()
    proc = subprocess.Popen(
        [
            sys.executable,
            daemon_script,
            "--socket",
            sock_path,
            "--ipc-so",
            so_path,
            "--work-dir",
            BRIDGE_DIR,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    daemon_pid = int(proc.pid)
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line.startswith("DAEMON_READY "):
            stderr_out = proc.stderr.read() if proc.stderr is not None else ""
            raise RuntimeError("Daemon failed to start: " + ready_line + " | " + stderr_out)

        # 3. Execute 4 sequential live RPC calls + SHUTDOWN
        rpc1 = call_daemon_rpc(
            sock_path,
            ipc,
            seq_id=1,
            method="OBSERVE_AND_COMPILE",
            params={
                "repo_id": TARGET_REPO,
                "safetensors_filename": "model.safetensors",
                "sample_tensors": 8,
                "sample_bytes_per_tensor": 512,
            },
        )
        rpc2 = call_daemon_rpc(
            sock_path,
            ipc,
            seq_id=2,
            method="CACHE_HIT_QUERY",
            params={
                "repo_id": TARGET_REPO,
                "expected_etag_sha256": rpc1["etag_sha256"],
            },
        )
        rpc3 = call_daemon_rpc(
            sock_path,
            ipc,
            seq_id=3,
            method="ETAG_412_DRIFT_RECOVERY",
            params={
                "repo_id": TARGET_REPO,
                "simulated_stale_etag": "stale_412_drift0",
            },
        )
        rpc4 = call_daemon_rpc(
            sock_path,
            ipc,
            seq_id=4,
            method="GTN_BRIDGE_INSPECT",
            params={
                "repo_id": TARGET_REPO,
            },
        )
        rpc_shutdown = call_daemon_rpc(
            sock_path,
            ipc,
            seq_id=5,
            method="SHUTDOWN",
            params={},
        )
        daemon_rc = int(proc.wait(timeout=15))
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
        raise

    total_elapsed_us = (time.monotonic_ns() - t_start) // 1000

    # 4. SAVCE Python AST zero-float audit on frontier_daemon_bridge/
    vlo_ast = audit_python_ast_zero_float(BRIDGE_DIR)
    gtn_ast = audit_python_package(BRIDGE_DIR)
    ast_total_violations = int(vlo_ast["violation_count"]) + int(gtn_ast["total_ast_violations"])

    all_passed = (
        bool(c11_audit["zero_float_verified"])
        and ast_total_violations == 0
        and daemon_rc == 0
        and not os.path.exists(sock_path)
        and bool(rpc1["ok"])
        and int(rpc1["parity_lsb_drift"]) == 0
        and bool(rpc2["ok"])
        and bool(rpc2["cache_hit"])
        and bool(rpc2["etag_match"])
        and int(rpc2["additional_remote_bytes_fetched"]) == 0
        and bool(rpc3["ok"])
        and int(rpc3["h1_pre_frustrated"]) == 1
        and int(rpc3["h1_post_frustrated"]) == 0
        and rpc3["status"] == "CERTIFIED"
        and bool(rpc4["ok"])
        and rpc4["header_magic"] == "GTNS"
        and rpc4["version_string"] == "2.2"
        and bool(rpc_shutdown["ok"])
    )

    receipt: Dict[str, Any] = {
        "schema": "VLO_GTN_V22_FRONTIER_DAEMON_BRIDGE_RECEIPT_V1",
        "date_utc": "2026-12-13",
        "target_repo": TARGET_REPO,
        "all_checks_passed": all_passed,
        "daemon_transport": "AF_UNIX_STREAM",
        "daemon_socket_path": sock_path,
        "daemon_pid": daemon_pid,
        "daemon_exit_code": daemon_rc,
        "daemon_socket_cleaned": not os.path.exists(sock_path),
        "total_e2e_elapsed_us": total_elapsed_us,
        "c11_ipc_audit": c11_audit,
        "savce_python_ast_audit": {
            "directory": BRIDGE_DIR,
            "vlo_files_scanned": int(vlo_ast["files_scanned"]),
            "vlo_ast_violations": int(vlo_ast["violation_count"]),
            "gtn_files_audited": int(gtn_ast["files_audited"]),
            "gtn_ast_violations": int(gtn_ast["total_ast_violations"]),
            "total_ast_violations": ast_total_violations,
            "pass": ast_total_violations == 0,
        },
        "rpc_sequence": {
            "rpc1_observe_and_compile": rpc1,
            "rpc2_cache_hit_query": rpc2,
            "rpc3_etag_412_drift_recovery": rpc3,
            "rpc4_gtn_bridge_inspect": rpc4,
            "rpc5_shutdown": rpc_shutdown,
        },
        "artifacts": {
            "c11_source": c_path,
            "c11_shared_lib": so_path,
            "daemon_script": daemon_script,
            "e2e_runner_script": os.path.join(BRIDGE_DIR, "run_daemon_bridge_e2e.py"),
            "registry_json": registry_path,
            "vlo_gtns_seed": rpc1["gtns_binary_path"],
            "vlo_gtns_manifest": rpc1["gtns_manifest_path"],
            "bridged_gtn_v22_seed": rpc4["bridged_gtn_v22_seed_path"],
            "receipt_json": receipt_path,
        },
        "contains_float": False,
    }

    if contains_float_value(receipt):
        raise RuntimeError("SAVCE violation: float detected in receipt payload")

    with open(receipt_path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2, sort_keys=True)
        fh.write("\n")

    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
