"""Living CI Audit Suite for Virtual Layer Observer (v0.5.0, cross-platform Windows & Linux).

Verifies across the entire repository (Phases 1-4 + all 7 frontier suites):
  1. Day-0 SAVCE Python AST Zero-Float Audit (0 float constants, 0 float(), 0 '/' division).
  2. C11 Source Zero-Float Audit across every emitted .c file, plus Binary Disassembly Audit
     (objdump -d / llvm-objdump -d) on every compiled C11 .so/.dll when present.
  3. Strict Integer JSON Purity (contains_float == False) across every verification receipt.
  4. Exact file inventory and deterministic SHA-256 ledger output.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vl_observer.contracts import (
    DOMAIN_CI_LEDGER,
    contains_float_value,
    domain_sha256,
)
from vl_observer.phase3_translator.certifier import (
    audit_binary_fp_compute_count,
    audit_c11_source_zero_float,
    audit_python_ast_zero_float,
    locate_objdump,
)


EXPECTED_RECEIPTS = [
    os.path.join("build", "vlo_phases_1_to_3_receipt.json"),
    os.path.join("build", "vlo_phase4_explorer_receipt.json"),
    os.path.join("frontier_moe", "frontier_moe_receipt.json"),
    os.path.join("frontier_multimodal", "frontier_multimodal_receipt.json"),
    os.path.join("frontier_webapi", "frontier_webapi_receipt.json"),
    os.path.join("frontier_daemon_bridge", "frontier_daemon_bridge_receipt.json"),
    os.path.join("frontier_rf_sdr", "frontier_rf_sdr_receipt.json"),
    os.path.join("frontier_binary_wasm", "frontier_binary_wasm_receipt.json"),
    os.path.join("frontier_multiagent_web", "frontier_multiagent_web_receipt.json"),
]

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "dist", ".pytest_cache", "artifacts"}
_BINARY_EXTS = (".so", ".dll", ".dylib")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _posix_rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace("\\", "/")


def main() -> int:
    # 1. Full Python AST zero-float audit across entire repo
    ast_res = audit_python_ast_zero_float(ROOT)
    ast_ok = int(ast_res["violation_count"]) == 0

    # 2. Discover & audit every C11 source (.c) and compiled shared library (.so/.dll/.dylib)
    disasm = locate_objdump()
    binary_audits: List[Dict[str, Any]] = []
    c11_source_audits: List[Dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_DIRS]
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = _posix_rel(full)
            if fn.endswith(".c"):
                code_lines, fp_viol = audit_c11_source_zero_float(full)
                c11_source_audits.append({
                    "source": rel,
                    "bytes": os.path.getsize(full),
                    "code_lines": code_lines,
                    "fp_violation_count": fp_viol,
                    "sha256": _sha256_file(full),
                })
            elif fn.endswith(_BINARY_EXTS) and disasm is not None:
                insns, fp_cnt = audit_binary_fp_compute_count(full)
                binary_audits.append({
                    "binary": rel,
                    "bytes": os.path.getsize(full),
                    "objdump_total_insns": insns,
                    "fp_compute_count": fp_cnt,
                    "sha256": _sha256_file(full),
                })

    c11_sources_ok = len(c11_source_audits) >= 10 and all(
        c["fp_violation_count"] == 0 for c in c11_source_audits
    )
    if len(binary_audits) > 0:
        binaries_ok = all(b["fp_compute_count"] == 0 for b in binary_audits) and c11_sources_ok
        audit_mode = "objdump_and_c11_source"
    else:
        binaries_ok = c11_sources_ok
        audit_mode = "c11_source_zero_float"

    # 3. Audit all 9 verification receipts for existence and strict integer purity
    receipt_audits: List[Dict[str, Any]] = []
    for rel_os in EXPECTED_RECEIPTS:
        full = os.path.join(ROOT, rel_os)
        rel_posix = rel_os.replace("\\", "/")
        exists = os.path.exists(full)
        has_float = True
        size_b = 0
        file_sha = ""
        if exists:
            size_b = os.path.getsize(full)
            file_sha = _sha256_file(full)
            with open(full, "r", encoding="utf-8") as f:
                data = json.load(f)
            has_float = contains_float_value(data)
        receipt_audits.append({
            "receipt": rel_posix,
            "exists": exists,
            "bytes": size_b,
            "contains_float": has_float,
            "file_sha256": file_sha,
        })
    receipts_ok = all(r["exists"] and (not r["contains_float"]) for r in receipt_audits)

    all_ci_passed = ast_ok and binaries_ok and receipts_ok
    total_c11_insns = sum(int(b["objdump_total_insns"]) for b in binary_audits)
    total_fp_insns = sum(int(b["fp_compute_count"]) for b in binary_audits)
    total_c11_source_lines = sum(int(c["code_lines"]) for c in c11_source_audits)
    total_c11_source_fp = sum(int(c["fp_violation_count"]) for c in c11_source_audits)

    ledger = {
        "schema": "VLO_V0_5_CI_LEDGER_V1",
        "version": "0.5.0",
        "platform": sys.platform,
        "c11_audit_mode": audit_mode,
        "all_ci_passed": all_ci_passed,
        "python_ast_audit": ast_res,
        "c11_source_count": len(c11_source_audits),
        "c11_source_lines_audited": total_c11_source_lines,
        "c11_source_fp_violations": total_c11_source_fp,
        "c11_sources": c11_source_audits,
        "c11_binary_count": len(binary_audits),
        "c11_total_insns_audited": total_c11_insns,
        "c11_total_fp_compute_count": total_fp_insns,
        "c11_binaries": binary_audits,
        "receipt_count": len(receipt_audits),
        "receipts": receipt_audits,
        "contains_float": False,
    }
    ledger["contains_float"] = contains_float_value(ledger)
    ledger["ledger_sha256"] = domain_sha256(DOMAIN_CI_LEDGER, ledger)

    out_path = os.path.join(ROOT, "build", "vlo_v0_5_ci_ledger.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2, sort_keys=True)

    print(json.dumps({
        "all_ci_passed": ledger["all_ci_passed"],
        "platform": ledger["platform"],
        "c11_audit_mode": ledger["c11_audit_mode"],
        "contains_float": ledger["contains_float"],
        "python_files_scanned": ast_res["files_scanned"],
        "ast_violations": ast_res["violation_count"],
        "c11_source_count": ledger["c11_source_count"],
        "c11_source_lines_audited": total_c11_source_lines,
        "c11_source_fp_violations": total_c11_source_fp,
        "c11_binary_count": ledger["c11_binary_count"],
        "c11_total_insns_audited": total_c11_insns,
        "c11_total_fp_compute_count": total_fp_insns,
        "receipts_verified": sum(1 for r in receipt_audits if r["exists"] and not r["contains_float"]),
        "receipt_count": len(receipt_audits),
        "ledger_sha256": ledger["ledger_sha256"],
    }, indent=2))
    return 0 if (all_ci_passed and not ledger["contains_float"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
