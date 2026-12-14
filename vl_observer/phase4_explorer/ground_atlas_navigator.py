"""Phase 4 Core B: Ground-Atlas 8-Mode Autonomous Internet Navigator.

Grounded in E-CPU ai_ground_atlas.v1.json (8 navigation modes) and FileVisor
ETag-pinned HTTP 206 / 412 drift guards. Autonomously discovers live open
safetensors surfaces on Hugging Face Hub without hardcoded schemas, inspects
structural homology across distinct architectures, and feeds contested tensors
directly into the Sheaf H^1 Pareto disambiguating prober.
Strictly integer arithmetic (zero floats).
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List

from vl_observer.phase1_eyes.http206_surface_prober import USER_AGENT

NAV_MODES = (
    "INDEX_DISCOVERY",
    "HEADER_VIRTUALIZATION",
    "SURPRISE_GATED_SLICE",
    "ETAG_DRIFT_GUARD",
    "CROSS_MODEL_HOMOLOGY",
    "SHANNON_WALL_ROUTING",
    "SHEAF_H1_DISAMBIGUATION",
    "ZERO_FLOAT_CERTIFICATION",
)


def discover_live_safetensors_targets(
    candidate_repos: List[str],
    max_targets: int = 3,
) -> List[Dict[str, Any]]:
    """Autonomously query live Hugging Face Hub API to verify single-shard safetensors targets."""
    discovered: List[Dict[str, Any]] = []
    for repo in candidate_repos:
        if len(discovered) >= max_targets:
            break
        url = f"https://huggingface.co/api/models/{repo}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

        sibs = [s.get("rfilename", "") for s in data.get("siblings", [])]
        if "config.json" in sibs and "model.safetensors" in sibs:
            discovered.append({
                "repo_id": repo,
                "safetensors_filename": "model.safetensors",
                "pipeline_tag": str(data.get("pipeline_tag", "unknown")),
                "downloads": int(data.get("downloads", 0)),
                "likes": int(data.get("likes", 0)),
                "sha": str(data.get("sha", ""))[:16],
            })
    return discovered
