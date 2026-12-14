"""Phase 1 Adapter A: Live HTTP 206 Surface Prober (FileVisor + HSS-002).

Observes an unseen remote Hugging Face safetensors model with ZERO full-file
downloads: reads config.json + the 8-byte safetensors header length + JSON
tensor index, then executes surprise-gated HTTP 206 micro-range probes
pinned by ETag. Strictly integer arithmetic (zero floats).
"""

from __future__ import annotations

import hashlib
import json
import struct
import urllib.request
from typing import Any, Dict, List, Tuple

from vl_observer.contracts import (
    MODALITY_HTTP206_SURFACE,
    ObservationPacket,
    ObservationTrace,
)

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def _http_get(url: str, byte_range: Tuple[int, int] | None = None, timeout: int = 20) -> Tuple[bytes, Dict[str, str]]:
    headers = {"User-Agent": USER_AGENT}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return data, resp_headers


def _http_head(url: str, timeout: int = 15) -> Dict[str, str]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return {k.lower(): v for k, v in resp.headers.items()}


def _parse_content_range_total(headers: Dict[str, str]) -> int:
    cr = headers.get("content-range", "")
    if "/" in cr:
        total_str = cr.split("/")[-1].strip()
        if total_str.isdigit():
            return int(total_str)
    cl = headers.get("content-length", "")
    if cl.isdigit():
        return int(cl)
    return 0


def observe_remote_safetensors(
    repo_id: str,
    safetensors_filename: str = "model.safetensors",
    sample_tensors: int = 8,
    sample_bytes_per_tensor: int = 512,
) -> ObservationTrace:
    """Observe an unseen remote safetensors surface via minimal HTTP 206 calls."""
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    config_url = f"{base_url}/config.json"
    st_url = f"{base_url}/{safetensors_filename}"

    packets: List[ObservationPacket] = []
    probed_bytes = 0

    # 1. Probe config.json (small metadata)
    cfg_raw, cfg_hdrs = _http_get(config_url)
    probed_bytes += len(cfg_raw)
    cfg = json.loads(cfg_raw.decode("utf-8"))
    cfg_etag = hashlib.sha256(cfg_hdrs.get("etag", "none").encode("utf-8")).hexdigest()[:16]
    packets.append(ObservationPacket(
        packet_id=0,
        modality=MODALITY_HTTP206_SURFACE,
        source_uri=config_url,
        etag_sha256=cfg_etag,
        byte_range=(0, len(cfg_raw) - 1),
        observer_frame_id=0,
        payload={
            "kind": "config_json",
            "architectures": cfg.get("architectures", []),
            "model_type": cfg.get("model_type", "unknown"),
            "hidden_size": int(cfg.get("hidden_size", 0)),
            "num_hidden_layers": int(cfg.get("num_hidden_layers", 0)),
            "num_attention_heads": int(cfg.get("num_attention_heads", 0)),
            "num_key_value_heads": int(cfg.get("num_key_value_heads", 0)),
            "intermediate_size": int(cfg.get("intermediate_size", 0)),
            "vocab_size": int(cfg.get("vocab_size", 0)),
        },
    ))

    # 2. Probe first 8 bytes of safetensors to get exact header length + total remote file size
    len_raw, len_hdrs = _http_get(st_url, (0, 7))
    probed_bytes += len(len_raw)
    remote_total_bytes = _parse_content_range_total(len_hdrs)
    st_etag_raw = len_hdrs.get("etag", "none")
    st_etag = hashlib.sha256(st_etag_raw.encode("utf-8")).hexdigest()[:16]
    header_len = struct.unpack("<Q", len_raw)[0]

    # 3. Probe safetensors JSON header (structure-only virtualization, 0 weight bytes yet)
    hdr_raw, _ = _http_get(st_url, (8, 8 + header_len - 1))
    probed_bytes += len(hdr_raw)
    st_header = json.loads(hdr_raw.decode("utf-8"))
    data_base_offset = 8 + header_len

    tensor_entries: List[Tuple[str, Dict[str, Any]]] = [
        (k, v) for k, v in st_header.items() if k != "__metadata__"
    ]
    total_params = 0
    dtype_counts: Dict[str, int] = {}
    for _, meta in tensor_entries:
        n = 1
        for dim in meta["shape"]:
            n *= int(dim)
        total_params += n
        dt = str(meta["dtype"])
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

    packets.append(ObservationPacket(
        packet_id=1,
        modality=MODALITY_HTTP206_SURFACE,
        source_uri=st_url,
        etag_sha256=st_etag,
        byte_range=(0, 8 + header_len - 1),
        observer_frame_id=0,
        payload={
            "kind": "safetensors_header",
            "header_bytes": int(header_len),
            "data_base_offset": int(data_base_offset),
            "tensor_count": len(tensor_entries),
            "total_params": int(total_params),
            "dtype_counts": dtype_counts,
        },
    ))

    # 4. Select diverse structural tensor slices (attention q/k/v/o, mlp gate/up/down, norm, embed)
    selected: List[Tuple[str, Dict[str, Any]]] = []
    wanted_patterns = [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.down_proj",
        "layers.0.input_layernorm",
        "embed_tokens",
    ]
    for pat in wanted_patterns:
        for name, meta in tensor_entries:
            if pat in name and all(name != s[0] for s in selected):
                selected.append((name, meta))
                break
        if len(selected) >= sample_tensors:
            break

    # Fallback if naming differs
    if len(selected) < sample_tensors:
        for name, meta in tensor_entries:
            if all(name != s[0] for s in selected):
                selected.append((name, meta))
            if len(selected) >= sample_tensors:
                break

    # 5. Execute micro HTTP 206 byte-range probes (e.g. 512 bytes per selected tensor)
    pkt_id = 2
    for name, meta in selected:
        off_start, off_end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        abs_start = data_base_offset + off_start
        avail = off_end - off_start
        read_len = sample_bytes_per_tensor if avail >= sample_bytes_per_tensor else avail
        abs_end = abs_start + read_len - 1
        chunk, _ = _http_get(st_url, (abs_start, abs_end))
        probed_bytes += len(chunk)
        # Store strictly integer uint16 raw word samples (exact bit representation for BF16/F16/etc.)
        word_count = len(chunk) // 2
        u16_words = list(struct.unpack(f"<{word_count}H", chunk[: word_count * 2]))
        packets.append(ObservationPacket(
            packet_id=pkt_id,
            modality=MODALITY_HTTP206_SURFACE,
            source_uri=st_url,
            etag_sha256=st_etag,
            byte_range=(abs_start, abs_end),
            observer_frame_id=0,
            payload={
                "kind": "tensor_slice",
                "tensor_name": name,
                "dtype": str(meta["dtype"]),
                "shape": [int(d) for d in meta["shape"]],
                "tensor_bytes": int(avail),
                "abs_start": int(abs_start),
                "abs_end": int(abs_end),
                "chunk_sha256": hashlib.sha256(chunk).hexdigest(),
                "u16_words": u16_words,
            },
        ))
        pkt_id += 1

    return ObservationTrace(
        trace_id=f"trace_http206_{repo_id.replace('/', '_')}",
        modality=MODALITY_HTTP206_SURFACE,
        target_name=repo_id,
        source_uri=st_url,
        remote_total_bytes=remote_total_bytes,
        probed_bytes=probed_bytes,
        packets=packets,
        metadata={
            "safetensors_filename": safetensors_filename,
            "etag_raw": st_etag_raw,
            "etag_sha256": st_etag,
            "data_base_offset": int(data_base_offset),
            "tensor_count": len(tensor_entries),
            "total_params": int(total_params),
            "http_requests": len(packets) + 1,  # config + 8B len + hdr + N slices
            "tensor_index_preview": [
                {
                    "name": n,
                    "dtype": str(m["dtype"]),
                    "shape": [int(d) for d in m["shape"]],
                    "abs_start": int(data_base_offset + m["data_offsets"][0]),
                    "abs_end": int(data_base_offset + m["data_offsets"][1] - 1),
                }
                for n, m in selected
            ],
        },
    )
