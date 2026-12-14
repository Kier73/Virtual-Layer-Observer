"""Turnkey CLI for Virtual Layer Observer (`vl-obs` v0.5.0)."""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(prog="vl-obs", description="Virtual Layer Observer (v0.5.0)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run-e2e", help="Execute live Phases 1-3 E2E multi-modal observation, lifting, compilation & certification")
    sub.add_parser("run-phase4", help="Execute live Phase 4 Active Sheaf H^1 Explorer & Autonomous Internet Navigator")
    sub.add_parser("run-ci", help="Run full living CI audit across all Python ASTs, compiled C11 binaries, and integer receipts")
    sub.add_parser("audit-ast", help="Run Day-0 SAVCE zero-float AST audit across the entire repository")
    args = parser.parse_args()

    if args.cmd == "audit-ast":
        import json
        from vl_observer.phase3_translator.certifier import audit_python_ast_zero_float
        res = audit_python_ast_zero_float(ROOT)
        print(json.dumps(res, indent=2))
        return 0 if res["violation_count"] == 0 else 1

    if args.cmd == "run-e2e":
        from tests.run_phases_1_to_3_e2e import main as run_e2e_main
        return run_e2e_main()

    if args.cmd == "run-phase4":
        from tests.run_phase4_explorer_e2e import main as run_p4_main
        return run_p4_main()

    if args.cmd == "run-ci":
        from tests.run_ci_suite import main as run_ci_main
        return run_ci_main()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
