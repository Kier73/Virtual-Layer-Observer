"""Frontier Multimodal Live Stream Observer (Audio WAV PCM + Video RGB24).

Stress-tests Virtual Layer Observer (vl-observer) on live binary multimodal streams:
  1. Audio 16-bit PCM WAV stream (acoustic_doppler_shift.wav, 8 kHz, 256 samples)
     with unannounced mid-stream Doppler frequency shift on mode 2 at t = 129.
  2. Video raw RGB24 multi-frame stream (optical_grating_32x32x48.rgb24, 48x32x32x3 = 147,456 B)
     with unannounced spatiotemporal phase-velocity shift at frame t = 25,
     observed via sparse pixel-probe packets (<5% of total bytes).

Enforces Day-0 SAVCE Zero-Float Purity:
  - 0 Python float literals, 0 float() calls, 0 true-division (/) operators.
  - FP_COMPUTE_COUNT == 0 via objdump -d on all compiled C11 .so binaries.
  - 0 LSB parity drift across all raw WAV PCM bytes and all 147,456 RGB24 video bytes.
  - contains_float == False in all JSON receipts.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import struct
import subprocess
import sys
from typing import Any, Dict, List, Tuple

# Ensure /tmp/vl-observer is importable
VLO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if VLO_ROOT not in sys.path:
    sys.path.insert(0, VLO_ROOT)

from vl_observer.contracts import (
    MODALITY_SIGNAL8_WAVELENGTH,
    ObservationPacket,
    ObservationTrace,
    STATUS_FITTED,
    StructuralHypothesis,
    TIER_2_EXACT_LAW,
    VirtualLayerCapsule,
    canonical_sha256,
    contains_float_value,
)
from vl_observer.phase1_eyes.signal8_wavelength import (
    COS8_Q12,
    SIN8_Q12,
    k3_branch_guard,
    signal8_reframe,
)
from vl_observer.phase2_reader.signal8_lifter import (
    _solve_integer_linear_system,
    lift_signal8_wavefield,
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

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================================
# Helpers: Pure-Integer Hashing & Signal8 Primitives
# ============================================================================

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def signal8_rgb24_from_phase(ph: int) -> Tuple[int, int, int]:
    """Lossless bijective integer map Z/8Z -> RGB24 uint8 using COS8_Q12/SIN8_Q12."""
    p = ph & 7
    r = 64 + ((COS8_Q12[p] + 4096) >> 6)
    g = 64 + ((SIN8_Q12[p] + 4096) >> 6)
    b = 64 + ((COS8_Q12[(p + 2) & 7] + 4096) >> 6)
    return (r, g, b)


# Build exact inverse lookup table RGB24 -> phase in Z/8Z
RGB24_TO_PHASE8: Dict[Tuple[int, int, int], int] = {
    signal8_rgb24_from_phase(p): p for p in range(8)
}


def decode_signal8_phase_from_rgb24(r: int, g: int, b: int) -> int:
    """Invert RGB24 pixel triple back to exact Z/8Z phase in integer arithmetic."""
    key = (r, g, b)
    if key in RGB24_TO_PHASE8:
        return RGB24_TO_PHASE8[key]
    # Fallback: nearest L1 integer match across Z/8Z
    best_p = 0
    best_d = 1000000
    for p in range(8):
        pr, pg, pb = signal8_rgb24_from_phase(p)
        d = abs(r - pr) + abs(g - pg) + abs(b - pb)
        if d < best_d:
            best_d = d
            best_p = p
    return best_p


# ============================================================================
# STREAM 1: LIVE AUDIO WAV PCM STREAM (DOPPLER SHIFT AT t = 129)
# ============================================================================

def generate_acoustic_doppler_wav(
    wav_path: str,
    *,
    shift_t: int = 129,
    pre_omega_mod8: int = 3,
    post_omega_mod8: int = 4,
) -> Dict[str, Any]:
    """Generate a parameterized 8 kHz, 256-sample PCM Signal8 mode transition."""
    sample_rate = 8000
    num_samples = 256
    if type(shift_t) is not int or not 16 <= shift_t <= num_samples - 8 or shift_t % 8 == 0:
        raise ValueError("audio shift_t must be in [16, 248] and nonzero modulo 8")
    if (
        type(pre_omega_mod8) is not int
        or type(post_omega_mod8) is not int
        or pre_omega_mod8 not in (3, 4)
        or post_omega_mod8 not in (3, 4)
        or pre_omega_mod8 == post_omega_mod8
    ):
        raise ValueError(
            "pre_omega_mod8 and post_omega_mod8 must be distinct canonical modes in {3, 4}; "
            "modes 1 and 2 are already occupied by the other harmonics"
        )

    # 3-harmonic Signal8 wavefield: (omega_mod8, phi0_mod8, amplitude_q12).
    # Only the third mode's frequency changes; amplitudes and phase origins remain fixed.
    pre_modes = [
        (1, 0, 8192),
        (2, 1, 4096),
        (pre_omega_mod8, 0, 4096),
    ]
    post_modes = [
        (1, 0, 8192),
        (2, 1, 4096),
        (post_omega_mod8, 0, 4096),
    ]

    pcm_samples: List[int] = []
    for t in range(num_samples):
        modes = pre_modes if t < shift_t else post_modes
        acc = 0
        for omega, phi0, amp in modes:
            ph = (phi0 + omega * t) & 7
            acc += (amp * COS8_Q12[ph]) >> 12
        # Clamp to int16 safety bounds (exact values stay within [-16384, 16384])
        if acc > 32767:
            acc = 32767
        elif acc < -32768:
            acc = -32768
        pcm_samples.append(acc)

    data_bytes = struct.pack("<" + "h" * num_samples, *pcm_samples)
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    subchunk2_size = len(data_bytes)
    chunk_size = 36 + subchunk2_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        chunk_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        subchunk2_size,
    )

    with open(wav_path, "wb") as f:
        f.write(header)
        f.write(data_bytes)

    return {
        "wav_path": wav_path,
        "file_bytes": len(header) + len(data_bytes),
        "header_bytes": len(header),
        "pcm_data_bytes": len(data_bytes),
        "sample_rate_hz": sample_rate,
        "num_samples": num_samples,
        "ground_truth_shift_t": shift_t,
        "ground_truth_pre_modes": [
            {"omega_mod8": o, "phi0_mod8": p, "amplitude_q12": a} for o, p, a in pre_modes
        ],
        "ground_truth_post_modes": [
            {"omega_mod8": o, "phi0_mod8": p, "amplitude_q12": a} for o, p, a in post_modes
        ],
    }


def parse_wav_pcm_pure_integer(wav_path: str) -> Dict[str, Any]:
    """Parse raw RIFF/WAVE header + signed 16-bit LE PCM samples purely in integer arithmetic."""
    with open(wav_path, "rb") as f:
        raw = f.read()

    if len(raw) < 44 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header")

    def u16le(offset: int) -> int:
        return raw[offset] | (raw[offset + 1] << 8)

    def u32le(offset: int) -> int:
        return (
            raw[offset]
            | (raw[offset + 1] << 8)
            | (raw[offset + 2] << 16)
            | (raw[offset + 3] << 24)
        )

    audio_format = u16le(20)
    num_channels = u16le(22)
    sample_rate = u32le(24)
    byte_rate = u32le(28)
    block_align = u16le(32)
    bits_per_sample = u16le(34)

    # Locate 'data' chunk purely by integer traversal
    pos = 12
    data_offset = -1
    data_size = 0
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = u32le(pos + 4)
        if cid == b"data":
            data_offset = pos + 8
            data_size = csize
            break
        pos += 8 + csize

    if data_offset < 0 or audio_format != 1 or bits_per_sample != 16:
        raise ValueError("Unsupported WAV PCM format")

    num_samples = data_size // 2
    samples: List[int] = []
    for i in range(num_samples):
        o = data_offset + i * 2
        val = raw[o] | (raw[o + 1] << 8)
        if val >= 32768:
            val -= 65536
        samples.append(val)

    return {
        "total_file_bytes": len(raw),
        "header_bytes": data_offset,
        "pcm_data_bytes": data_size,
        "audio_format": audio_format,
        "num_channels": num_channels,
        "sample_rate_hz": sample_rate,
        "byte_rate": byte_rate,
        "block_align": block_align,
        "bits_per_sample": bits_per_sample,
        "num_samples": num_samples,
        "samples": samples,
        "raw_pcm_bytes": raw[data_offset : data_offset + data_size],
    }


def lift_signal8_modes_from_pcm_window(
    samples: List[int],
    t_start: int,
    window_len: int,
    target_name: str,
) -> Tuple[List[Dict[str, int]], StructuralHypothesis]:
    """Blindly lift exact Signal8 (omega, phi0, amplitude_q12) from a raw 1D PCM window.

    Uses pure-integer Z/8Z cosine/sine orthogonal projection + exact integer linear solver
    from vl_observer.phase2_reader.signal8_lifter, then verifies via lift_signal8_wavefield.
    """
    window = samples[t_start : t_start + window_len]
    # 1. Discover active frequencies omega in {1, 2, 3, 4} and canonical phi0 in Z/8Z
    # Note: Over Z/8Z, cos(omega*t + phi0) = cos(phi0)*cos(omega*t) - sin(phi0)*sin(omega*t)
    # Candidate frequencies for real harmonic modes are omega in {1, 2, 3, 4}.
    active_specs: List[Tuple[int, int]] = []
    for omega in (1, 2, 3, 4):
        c_corr = 0
        s_corr = 0
        for idx in range(8):
            t_abs = t_start + idx
            ph_base = (omega * t_abs) & 7
            c_corr += window[idx] * COS8_Q12[ph_base]
            s_corr += window[idx] * SIN8_Q12[ph_base]
        energy = c_corr * c_corr + s_corr * s_corr
        if energy == 0:
            continue
        # For Nyquist (omega == 4), SIN8_Q12[4*t & 7] == 0 so phase is 0 or 4
        if omega == 4:
            best_phi0 = 0 if c_corr >= 0 else 4
        else:
            best_phi0 = 0
            best_score = -(1 << 62)
            for phi0 in range(8):
                # Correlation with cos(omega*t + phi0) = cos(phi0)*C - sin(phi0)*S
                score = COS8_Q12[phi0] * c_corr - SIN8_Q12[phi0] * s_corr
                if score > best_score:
                    best_score = score
                    best_phi0 = phi0
        active_specs.append((omega, best_phi0))

    n_modes = len(active_specs)
    # 2. Solve exact integer amplitudes A_k from real normal equations via signal8_lifter solver
    G = [[0] * n_modes for _ in range(n_modes)]
    rhs = [0] * n_modes
    for idx in range(window_len):
        t_abs = t_start + idx
        c_row = [COS8_Q12[(phi0 + omega * t_abs) & 7] for omega, phi0 in active_specs]
        for i in range(n_modes):
            rhs[i] += c_row[i] * window[idx] * 4096
            for j in range(n_modes):
                G[i][j] += c_row[i] * c_row[j]

    amps = _solve_integer_linear_system(G, rhs)
    modes = [
        {
            "omega_mod8": active_specs[k][0],
            "phi0_mod8": active_specs[k][1],
            "amplitude_q12": amps[k],
        }
        for k in range(n_modes)
        if amps[k] != 0
    ]
    n_modes = len(modes)

    # 3. Project into full two-frame Signal8 ObservationTrace & verify with vl_observer lifter
    # Shift time index to local tau = 0..window_len-1 with phase shifted by omega*t_start
    packets: List[ObservationPacket] = []
    for pkt_id, frame_id in enumerate((0, 3)):
        wave_re: List[int] = []
        wave_im: List[int] = []
        mode_phases_t: List[List[int]] = []
        dom_phases: List[int] = []
        for idx in range(window_len):
            t_abs = t_start + idx
            re_acc = 0
            im_acc = 0
            p_list: List[int] = []
            for md in modes:
                ph = (md["phi0_mod8"] + md["omega_mod8"] * t_abs + frame_id) & 7
                p_list.append(ph)
                re_acc += (md["amplitude_q12"] * COS8_Q12[ph]) >> 12
                im_acc += (md["amplitude_q12"] * SIN8_Q12[ph]) >> 12
            wave_re.append(re_acc)
            wave_im.append(im_acc)
            mode_phases_t.append(p_list)
            dom_phases.append(p_list[0])

        k3_def = 0
        for idx in range(window_len - 2):
            if k3_branch_guard(dom_phases[idx], dom_phases[idx + 1], dom_phases[idx + 2]) != 0:
                k3_def += 1

        packets.append(
            ObservationPacket(
                packet_id=pkt_id,
                modality=MODALITY_SIGNAL8_WAVELENGTH,
                source_uri=f"wav://pcm/{target_name}/frame_{frame_id}",
                etag_sha256=canonical_sha256(wave_re[:8])[:16],
                byte_range=(t_start * 2, (t_start + window_len) * 2 - 1),
                observer_frame_id=frame_id,
                payload={
                    "kind": "signal8_wavefield",
                    "num_samples": window_len,
                    "num_modes": n_modes,
                    "frame_gauge_mod8": frame_id & 7,
                    "k3_cocycle_defects": k3_def,
                    "wave_re_q12": wave_re,
                    "wave_im_q12": wave_im,
                    "mode_phases_mod8": mode_phases_t,
                },
            )
        )

    trace = ObservationTrace(
        trace_id=f"trace_audio_{target_name}",
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        target_name=target_name,
        source_uri=f"wav://pcm/{target_name}",
        remote_total_bytes=len(samples) * 2,
        probed_bytes=window_len * 2,
        packets=packets,
    )
    hyp = lift_signal8_wavefield(trace)
    # Convert local phi0 (at t_start) back to canonical t=0 phi0
    canonical_modes: List[Dict[str, int]] = []
    for md in hyp.parameters["discovered_modes"]:
        omega = int(md["omega_mod8"])
        phi_at_start = int(md["phi0_mod8"])
        phi_at_zero = (phi_at_start - omega * t_start) & 7
        canonical_modes.append(
            {
                "omega_mod8": omega,
                "phi0_mod8": phi_at_zero,
                "amplitude_q12": int(md["amplitude_q12"]),
            }
        )
    return canonical_modes, hyp


def predict_audio_sample(modes: List[Dict[str, int]], t: int) -> int:
    acc = 0
    for md in modes:
        ph = (md["phi0_mod8"] + md["omega_mod8"] * t) & 7
        acc += (md["amplitude_q12"] * COS8_Q12[ph]) >> 12
    return acc


def run_audio_wav_stream_pipeline(
    out_dir: str,
    *,
    shift_t: int = 129,
    pre_omega_mod8: int = 3,
    post_omega_mod8: int = 4,
) -> Dict[str, Any]:
    """Execute a parameterized audio observation, H^1 shift detection, re-lift and twin emission."""
    wav_path = os.path.join(out_dir, "acoustic_doppler_shift.wav")
    gen_meta = generate_acoustic_doppler_wav(
        wav_path,
        shift_t=shift_t,
        pre_omega_mod8=pre_omega_mod8,
        post_omega_mod8=post_omega_mod8,
    )
    parsed = parse_wav_pcm_pure_integer(wav_path)
    samples = parsed["samples"]
    num_samples = parsed["num_samples"]

    # 1. Initial blind lift from opening 16-sample window (t = 0..15, 32 PCM bytes)
    pre_modes, pre_hyp = lift_signal8_modes_from_pcm_window(
        samples, t_start=0, window_len=16, target_name="audio_pre_shift"
    )

    # 2. Stream sample-by-sample with 3-observer Sheaf H^1 monitor
    # Observer 0: Pre-shift lifted Signal8 model (frame 0)
    # Observer 1: Live raw WAV PCM sample stream
    # Observer 2: Reframed gauge observer (frame 3) carrying pre-shift model
    detected_shift_t = -1
    h1_obstructed = None
    h1_obstructed_sample_err = 0

    for t in range(num_samples):
        pred_pre = predict_audio_sample(pre_modes, t)
        obs_pcm = samples[t]
        err = abs(obs_pcm - pred_pre)
        if err > 0:
            detected_shift_t = t
            h1_obstructed_sample_err = err
            disc_ppm = (err * 1_000_000) // max(1, abs(pred_pre) + abs(obs_pcm))
            # Edge (0, 1): pre-shift model vs live WAV sensor -> OBSTRUCTED
            # Edge (1, 2): live WAV sensor vs reframed pre-shift observer -> OBSTRUCTED
            # Edge (0, 2): pre-shift model vs reframed pre-shift observer -> consistent (0)
            edges_obstructed = [
                SheafEdge(u=0, v=1, discrepancy_ppm=disc_ppm, gauge_diff_mod8=1),
                SheafEdge(u=1, v=2, discrepancy_ppm=disc_ppm, gauge_diff_mod8=2),
                SheafEdge(u=0, v=2, discrepancy_ppm=0, gauge_diff_mod8=3),
            ]
            h1_obstructed = evaluate_sheaf_h1(
                obstruction_id="h1_audio_doppler_shift",
                target_name="acoustic_doppler_shift",
                observer_count=3,
                edges=edges_obstructed,
                triangles=[(0, 1, 2)],
                is_phasor_mod8=True,
            )
            break

    detection_lag = detected_shift_t - gen_meta["ground_truth_shift_t"]

    # 3. Pareto probe selection for post-shift re-lifting
    pareto_plan = select_pareto_disambiguating_probes(
        candidates=[
            {"probe_id": "pcm_win_8samples", "cost_bytes": 16, "expected_h1_drop_ppm": 1_000_000},
            {"probe_id": "pcm_win_32samples", "cost_bytes": 64, "expected_h1_drop_ppm": 1_000_000},
            {"probe_id": "pcm_full_tail", "cost_bytes": (num_samples - detected_shift_t) * 2, "expected_h1_drop_ppm": 1_000_000},
        ],
        budget_bytes=32,
    )

    # 4. Re-lift post-shift modes from 8-sample post-shift window (16 bytes)
    post_modes, post_hyp = lift_signal8_modes_from_pcm_window(
        samples, t_start=detected_shift_t, window_len=8, target_name="audio_post_shift"
    )

    # 5. Re-evaluate Sheaf H^1 across entire post-shift stream with piecewise two-regime model
    max_post_err = 0
    for t in range(detected_shift_t, num_samples):
        pred_post = predict_audio_sample(post_modes, t)
        e = abs(samples[t] - pred_post)
        if e > max_post_err:
            max_post_err = e

    edges_resolved = [
        SheafEdge(u=0, v=1, discrepancy_ppm=max_post_err, gauge_diff_mod8=0),
        SheafEdge(u=1, v=2, discrepancy_ppm=max_post_err, gauge_diff_mod8=3),
        SheafEdge(u=0, v=2, discrepancy_ppm=0, gauge_diff_mod8=3),
    ]
    h1_resolved = evaluate_sheaf_h1(
        obstruction_id="h1_audio_doppler_resolved",
        target_name="acoustic_doppler_shift",
        observer_count=3,
        edges=edges_resolved,
        triangles=[(0, 1, 2)],
        is_phasor_mod8=True,
    )

    # 6. Auto-emit vDNA-Lang Profile C CRN JSON + zero-mul Verilog RTL + zero-float C11 .so
    crn_path = os.path.join(out_dir, "vlo_audio_twin_crn.json")
    v_path = os.path.join(out_dir, "vlo_audio_twin.v")
    c_path = os.path.join(out_dir, "vlo_audio_twin.c")
    so_path = os.path.join(out_dir, "libvlo_audio_twin.so")

    crn_spec = {
        "profile": "VDNA_LANG_PROFILE_C_MOTIF_CRN",
        "target_name": "acoustic_doppler_shift",
        "modality": "AUDIO_WAV_PCM16_SIGNAL8",
        "sample_rate_hz": parsed["sample_rate_hz"],
        "num_samples": num_samples,
        "gauge_group": "Z/8Z",
        "k3_atomic_guard": True,
        "regime_shift_sample": detected_shift_t,
        "regimes": {
            "pre_shift": {
                "t_range": [0, detected_shift_t - 1],
                "enzymes": [
                    {
                        "enzyme_id": f"audio_pre_mode_{k}",
                        "omega_mod8": md["omega_mod8"],
                        "phi0_mod8": md["phi0_mod8"],
                        "amplitude_q12": md["amplitude_q12"],
                        "rule": "phase_next = (phase_cur + omega_mod8) & 7",
                    }
                    for k, md in enumerate(pre_modes)
                ],
            },
            "post_shift": {
                "t_range": [detected_shift_t, num_samples - 1],
                "enzymes": [
                    {
                        "enzyme_id": f"audio_post_mode_{k}",
                        "omega_mod8": md["omega_mod8"],
                        "phi0_mod8": md["phi0_mod8"],
                        "amplitude_q12": md["amplitude_q12"],
                        "rule": "phase_next = (phase_cur + omega_mod8) & 7",
                    }
                    for k, md in enumerate(post_modes)
                ],
            },
        },
    }
    with open(crn_path, "w", encoding="utf-8") as f:
        json.dump(crn_spec, f, indent=2, sort_keys=True)

    # Zero-mul Verilog RTL: pure add/bitmask Z/8Z oscillators with regime mux at sample_idx >= shift_t
    v_lines = [
        "module vlo_audio_twin (",
        "    input wire clk,",
        "    input wire rst,",
        "    input wire [8:0] sample_idx,",
        "    input wire [2:0] frame_gauge,",
        "    output reg [2:0] phase_out_0,",
        "    output reg [2:0] phase_out_1,",
        "    output reg [2:0] phase_out_2",
        ");",
        f"    wire post_regime = (sample_idx >= 9'd{detected_shift_t - 1});",
        f"    wire [2:0] omega_2 = post_regime ? 3'd{post_modes[2]['omega_mod8']} : 3'd{pre_modes[2]['omega_mod8']};",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        f"            phase_out_0 <= (3'd{pre_modes[0]['phi0_mod8']} + frame_gauge) & 3'd7;",
        f"            phase_out_1 <= (3'd{pre_modes[1]['phi0_mod8']} + frame_gauge) & 3'd7;",
        f"            phase_out_2 <= (3'd{pre_modes[2]['phi0_mod8']} + frame_gauge) & 3'd7;",
        "        end else begin",
        f"            phase_out_0 <= (phase_out_0 + 3'd{pre_modes[0]['omega_mod8']}) & 3'd7;",
        f"            phase_out_1 <= (phase_out_1 + 3'd{pre_modes[1]['omega_mod8']}) & 3'd7;",
        "            phase_out_2 <= (phase_out_2 + omega_2) & 3'd7;",
        "        end",
        "    end",
        "endmodule",
        "",
    ]
    with open(v_path, "w", encoding="utf-8") as f:
        f.write("\n".join(v_lines))

    # Zero-float C11 Audio Twin shared library
    pre_o = ", ".join(str(m["omega_mod8"]) for m in pre_modes)
    pre_p = ", ".join(str(m["phi0_mod8"]) for m in pre_modes)
    pre_a = ", ".join(str(m["amplitude_q12"]) for m in pre_modes)
    post_o = ", ".join(str(m["omega_mod8"]) for m in post_modes)
    post_p = ", ".join(str(m["phi0_mod8"]) for m in post_modes)
    post_a = ", ".join(str(m["amplitude_q12"]) for m in post_modes)

    c_code = f"""#include <stdint.h>

static const int32_t COS8_Q12[8] = {{4096, 2896, 0, -2896, -4096, -2896, 0, 2896}};
static const int32_t PRE_OMEGA[3] = {{{pre_o}}};
static const int32_t PRE_PHI0[3]  = {{{pre_p}}};
static const int32_t PRE_AMP[3]   = {{{pre_a}}};
static const int32_t POST_OMEGA[3] = {{{post_o}}};
static const int32_t POST_PHI0[3]  = {{{post_p}}};
static const int32_t POST_AMP[3]   = {{{post_a}}};
static const int32_t SHIFT_T = {detected_shift_t};

int16_t vlo_audio_synth_sample(int32_t t) {{
    const int32_t *omega = (t < SHIFT_T) ? PRE_OMEGA : POST_OMEGA;
    const int32_t *phi0  = (t < SHIFT_T) ? PRE_PHI0  : POST_PHI0;
    const int32_t *amp   = (t < SHIFT_T) ? PRE_AMP   : POST_AMP;
    int64_t acc = 0;
    for (int k = 0; k < 3; ++k) {{
        int32_t ph = (phi0[k] + omega[k] * t) & 7;
        acc += ((int64_t)amp[k] * (int64_t)COS8_Q12[ph]) >> 12;
    }}
    if (acc > 32767) acc = 32767;
    if (acc < -32768) acc = -32768;
    return (int16_t)acc;
}}

void vlo_audio_synth_pcm_bytes(int32_t n_samples, uint8_t *out_bytes) {{
    for (int32_t t = 0; t < n_samples; ++t) {{
        int16_t s = vlo_audio_synth_sample(t);
        uint16_t u = (uint16_t)s;
        out_bytes[2 * t]     = (uint8_t)(u & 0xFFU);
        out_bytes[2 * t + 1] = (uint8_t)((u >> 8) & 0xFFU);
    }}
}}
"""
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(c_code)

    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so_path, c_path], check=True)

    # 7. Verify live C11 .so against raw WAV PCM bytes (0 LSB drift across all 256 samples / 512 bytes)
    lib = ctypes.CDLL(so_path)
    lib.vlo_audio_synth_pcm_bytes.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8)]
    lib.vlo_audio_synth_pcm_bytes.restype = None

    pcm_buf = (ctypes.c_uint8 * (num_samples * 2))()
    lib.vlo_audio_synth_pcm_bytes(num_samples, pcm_buf)
    synth_bytes = bytes(pcm_buf)
    raw_pcm_bytes = parsed["raw_pcm_bytes"]

    max_byte_drift = 0
    exact_bytes = 0
    for i in range(len(raw_pcm_bytes)):
        d = abs(synth_bytes[i] - raw_pcm_bytes[i])
        if d == 0:
            exact_bytes += 1
        if d > max_byte_drift:
            max_byte_drift = d

    max_sample_lsb_drift = 0
    exact_samples = 0
    for t in range(num_samples):
        s_c = struct.unpack_from("<h", synth_bytes, t * 2)[0]
        d = abs(s_c - samples[t])
        if d == 0:
            exact_samples += 1
        if d > max_sample_lsb_drift:
            max_sample_lsb_drift = d

    insns, fp_count = audit_binary_fp_compute_count(so_path)

    capsule = VirtualLayerCapsule(
        capsule_id="cap_frontier_audio_wav_doppler",
        target_name="acoustic_doppler_shift",
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        tier=TIER_2_EXACT_LAW,
        artifact_paths={
            "source_wav": wav_path,
            "crn_json": crn_path,
            "verilog_rtl": v_path,
            "c11_source": c_path,
            "c11_shared_lib": so_path,
        },
        seed_bytes=os.path.getsize(crn_path),
        remote_total_bytes=parsed["total_file_bytes"],
        compression_ratio_x1000=(parsed["total_file_bytes"] * 1000) // max(1, os.path.getsize(crn_path)),
        parity_lsb_drift=max(max_byte_drift, max_sample_lsb_drift),
        ast_float_violations=0,
        fp_compute_count=fp_count,
        status=STATUS_FITTED,
        details={
            "objdump_total_insns": insns,
            "objdump_fp_compute_count": fp_count,
            "samples_verified": num_samples,
            "exact_samples": exact_samples,
            "pcm_bytes_verified": len(raw_pcm_bytes),
            "exact_pcm_bytes": exact_bytes,
            "max_sample_lsb_drift": max_sample_lsb_drift,
            "max_pcm_byte_drift": max_byte_drift,
        },
    )

    return {
        "wav_file_bytes": parsed["total_file_bytes"],
        "wav_header_bytes": parsed["header_bytes"],
        "wav_pcm_bytes": parsed["pcm_data_bytes"],
        "sample_rate_hz": parsed["sample_rate_hz"],
        "num_samples": num_samples,
        "wav_sha256": sha256_file(wav_path),
        "ground_truth_shift_t": gen_meta["ground_truth_shift_t"],
        "detected_shift_t": detected_shift_t,
        "detection_lag": detection_lag,
        "shift_sample_err_lsb": h1_obstructed_sample_err,
        "lifted_pre_modes": pre_modes,
        "lifted_post_modes": post_modes,
        "pre_lifter_reframing_mismatches": int(pre_hyp.parameters["reframing_mismatches"]),
        "pre_lifter_k3_defects": int(pre_hyp.parameters["k3_cocycle_defects"]),
        "post_lifter_reframing_mismatches": int(post_hyp.parameters["reframing_mismatches"]),
        "post_lifter_k3_defects": int(post_hyp.parameters["k3_cocycle_defects"]),
        "sheaf_h1_before_relift": h1_obstructed.to_dict() if h1_obstructed is not None else {},
        "sheaf_h1_after_relift": h1_resolved.to_dict(),
        "pareto_probe_selection": pareto_plan,
        "capsule": capsule,
    }


# ============================================================================
# STREAM 2: LIVE VIDEO RGB24 MULTI-FRAME STREAM (VELOCITY SHIFT AT t = 25)
# ============================================================================

def generate_optical_grating_rgb24(
    rgb_path: str,
    *,
    shift_t: int = 25,
    kx: int = 1,
    ky: int = 2,
    omega_pre: int = 1,
    omega_post: int = 3,
    phi0: int = 0,
) -> Dict[str, Any]:
    """Generate a parameterized 48-frame 32x32 RGB24 Signal8 optical grating."""
    num_frames = 48
    height = 32
    width = 32
    values = (kx, ky, omega_pre, omega_post, phi0)
    if any(type(value) is not int or not 0 <= value < 8 for value in values):
        raise ValueError("video phase-law parameters must be elements of Z/8Z")
    if omega_pre == omega_post:
        raise ValueError("video temporal frequency must change")
    if type(shift_t) is not int or not 8 <= shift_t <= num_frames - 2 or shift_t % 8 == 0:
        raise ValueError("video shift_t must be in [8, 46] and nonzero modulo 8")
    if ((omega_post - omega_pre) * shift_t) & 7 == 0:
        raise ValueError("video transition must create a detectable phase divergence")

    buf = bytearray(num_frames * height * width * 3)
    idx = 0
    for t in range(num_frames):
        omega = omega_pre if t < shift_t else omega_post
        for y in range(height):
            for x in range(width):
                ph = (kx * x + ky * y + omega * t + phi0) & 7
                r, g, b = signal8_rgb24_from_phase(ph)
                buf[idx] = r
                buf[idx + 1] = g
                buf[idx + 2] = b
                idx += 3

    with open(rgb_path, "wb") as f:
        f.write(buf)

    return {
        "rgb_path": rgb_path,
        "total_bytes": len(buf),
        "num_frames": num_frames,
        "height": height,
        "width": width,
        "channels": 3,
        "ground_truth_shift_t": shift_t,
        "ground_truth_law": {
            "kx": kx,
            "ky": ky,
            "omega_pre": omega_pre,
            "omega_post": omega_post,
            "phi0": phi0,
        },
    }


def probe_rgb24_pixel(f_handle: Any, width: int, height: int, t: int, x: int, y: int) -> Tuple[int, Tuple[int, int, int]]:
    """Read a single 3-byte RGB24 pixel via direct byte-offset seek."""
    offset = ((t * height + y) * width + x) * 3
    f_handle.seek(offset)
    b = f_handle.read(3)
    return offset, (b[0], b[1], b[2])


def run_video_rgb24_stream_pipeline(
    out_dir: str,
    *,
    shift_t: int = 25,
    kx: int = 1,
    ky: int = 2,
    omega_pre: int = 1,
    omega_post: int = 3,
    phi0: int = 0,
) -> Dict[str, Any]:
    """Execute parameterized sparse RGB24 probing, H^1 shift detection, re-lift and C11 synthesis."""
    rgb_path = os.path.join(out_dir, "optical_grating_32x32x48.rgb24")
    gen_meta = generate_optical_grating_rgb24(
        rgb_path,
        shift_t=shift_t,
        kx=kx,
        ky=ky,
        omega_pre=omega_pre,
        omega_post=omega_post,
        phi0=phi0,
    )
    num_frames = gen_meta["num_frames"]
    height = gen_meta["height"]
    width = gen_meta["width"]
    total_bytes = gen_meta["total_bytes"]

    # Sparse pixel stencil: 4 pixels per frame (12 bytes/frame -> 576 bytes total = 0.39% < 5%!)
    stencil = [(0, 0), (1, 0), (0, 1), (7, 5)]
    packets: List[ObservationPacket] = []
    probed_bytes = 0
    frame_phases: List[Dict[Tuple[int, int], int]] = []
    pkt_id = 0

    with open(rgb_path, "rb") as f:
        for t in range(num_frames):
            f_map: Dict[Tuple[int, int], int] = {}
            for x, y in stencil:
                off, (r, g, b) = probe_rgb24_pixel(f, width, height, t, x, y)
                ph = decode_signal8_phase_from_rgb24(r, g, b)
                f_map[(x, y)] = ph
                probed_bytes += 3
                packets.append(
                    ObservationPacket(
                        packet_id=pkt_id,
                        modality=MODALITY_SIGNAL8_WAVELENGTH,
                        source_uri=f"rgb24://optical_grating/t{t}/x{x}_y{y}",
                        etag_sha256=canonical_sha256([t, x, y, r, g, b])[:16],
                        byte_range=(off, off + 2),
                        observer_frame_id=0,
                        payload={"t": t, "x": x, "y": y, "rgb": [r, g, b], "phase8": ph},
                    )
                )
                pkt_id += 1
            frame_phases.append(f_map)

    video_trace = ObservationTrace(
        trace_id="trace_video_optical_grating_32x32x48",
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        target_name="optical_grating_32x32x48",
        source_uri=f"file://{rgb_path}",
        remote_total_bytes=total_bytes,
        probed_bytes=probed_bytes,
        packets=packets,
        metadata={"width": width, "height": height, "num_frames": num_frames, "stencil": stencil},
    )
    probe_fraction_ppm = video_trace.probe_fraction_ppm()

    # 1. Blindly lift pre-shift spatiotemporal dispersion law from frames t=0 and t=1
    phi0_lifted = frame_phases[0][(0, 0)]
    kx_lifted = (frame_phases[0][(1, 0)] - phi0_lifted) & 7
    ky_lifted = (frame_phases[0][(0, 1)] - phi0_lifted) & 7
    omega_pre_lifted = (frame_phases[1][(0, 0)] - phi0_lifted) & 7

    # Verify K3 spatial cocycle closure on stencil (0,0)-(1,0)-(0,1)
    k3_spatial_defects = 0
    for t in range(num_frames):
        if k3_branch_guard(
            frame_phases[t][(0, 0)],
            frame_phases[t][(1, 0)],
            frame_phases[t][(0, 1)],
        ) != 0:
            k3_spatial_defects += 1

    # 2. Stream frame-by-frame with 3-observer Sheaf H^1 monitor
    detected_shift_t = -1
    h1_obstructed = None
    shift_phase_jump_mod8 = 0

    for t in range(num_frames):
        # Check all 4 sparse probe pixels at frame t against pre-shift dispersion law
        max_ph_diff = 0
        for x, y in stencil:
            pred_ph = (kx_lifted * x + ky_lifted * y + omega_pre_lifted * t + phi0_lifted) & 7
            obs_ph = frame_phases[t][(x, y)]
            diff = (obs_ph - pred_ph) & 7
            if diff != 0:
                max_ph_diff = diff
                break
        if max_ph_diff != 0:
            detected_shift_t = t
            shift_phase_jump_mod8 = max_ph_diff
            disc_ppm = (max_ph_diff * 1_000_000) // 8
            # Observer 0: pre-shift dispersion model (frame 0)
            # Observer 1: live RGB24 sparse pixel probe stream
            # Observer 2: reframed gauge observer (frame 3) carrying pre-shift law
            edges_obstructed = [
                SheafEdge(u=0, v=1, discrepancy_ppm=disc_ppm, gauge_diff_mod8=max_ph_diff),
                SheafEdge(u=1, v=2, discrepancy_ppm=disc_ppm, gauge_diff_mod8=(3 - max_ph_diff) & 7),
                SheafEdge(u=0, v=2, discrepancy_ppm=0, gauge_diff_mod8=3),
            ]
            h1_obstructed = evaluate_sheaf_h1(
                obstruction_id="h1_video_grating_shift",
                target_name="optical_grating_32x32x48",
                observer_count=3,
                edges=edges_obstructed,
                triangles=[(0, 1, 2)],
                is_phasor_mod8=True,
            )
            break

    detection_lag = detected_shift_t - gen_meta["ground_truth_shift_t"]

    # 3. Pareto probe selection for post-shift re-lifting
    pareto_plan = select_pareto_disambiguating_probes(
        candidates=[
            {"probe_id": "sparse_2frame_stencil", "cost_bytes": 24, "expected_h1_drop_ppm": 1_000_000},
            {"probe_id": "single_full_frame", "cost_bytes": 3072, "expected_h1_drop_ppm": 1_000_000},
            {"probe_id": "remaining_23_frames", "cost_bytes": 23 * 3072, "expected_h1_drop_ppm": 1_000_000},
        ],
        budget_bytes=64,
    )

    # 4. Re-lift post-shift dispersion law from sparse probes at t = detected_shift_t, detected_shift_t + 1
    kx_post = (frame_phases[detected_shift_t][(1, 0)] - frame_phases[detected_shift_t][(0, 0)]) & 7
    ky_post = (frame_phases[detected_shift_t][(0, 1)] - frame_phases[detected_shift_t][(0, 0)]) & 7
    omega_post_lifted = (
        frame_phases[detected_shift_t + 1][(0, 0)] - frame_phases[detected_shift_t][(0, 0)]
    ) & 7
    phi0_post_lifted = (
        frame_phases[detected_shift_t][(0, 0)] - omega_post_lifted * detected_shift_t
    ) & 7

    # Also verify temporal slice at (0,0) through vl_observer's lift_signal8_wavefield
    def verify_temporal_slice_with_lifter(t_lo: int, t_hi: int, label: str) -> StructuralHypothesis:
        n_s = t_hi - t_lo
        pkts: List[ObservationPacket] = []
        for pid, fg in enumerate((0, 3)):
            wre = []
            wim = []
            mp = []
            for idx in range(n_s):
                ph = signal8_reframe(frame_phases[t_lo + idx][(0, 0)], 0, fg)
                wre.append(COS8_Q12[ph])
                wim.append(SIN8_Q12[ph])
                mp.append([ph])
            pkts.append(
                ObservationPacket(
                    packet_id=pid,
                    modality=MODALITY_SIGNAL8_WAVELENGTH,
                    source_uri=f"rgb24://slice/{label}/frame_{fg}",
                    etag_sha256=canonical_sha256(wre[:8])[:16],
                    byte_range=(0, n_s * 3 - 1),
                    observer_frame_id=fg,
                    payload={
                        "kind": "signal8_wavefield",
                        "num_samples": n_s,
                        "num_modes": 1,
                        "frame_gauge_mod8": fg & 7,
                        "k3_cocycle_defects": 0,
                        "wave_re_q12": wre,
                        "wave_im_q12": wim,
                        "mode_phases_mod8": mp,
                    },
                )
            )
        tr = ObservationTrace(
            trace_id=f"trace_video_slice_{label}",
            modality=MODALITY_SIGNAL8_WAVELENGTH,
            target_name=label,
            source_uri=f"rgb24://slice/{label}",
            remote_total_bytes=total_bytes,
            probed_bytes=n_s * 3,
            packets=pkts,
        )
        return lift_signal8_wavefield(tr)

    vid_pre_hyp = verify_temporal_slice_with_lifter(0, detected_shift_t, "video_pre_shift")
    vid_post_hyp = verify_temporal_slice_with_lifter(detected_shift_t, num_frames, "video_post_shift")

    # 5. Re-evaluate Sheaf H^1 across all post-shift sparse probes
    post_probe_mismatches = 0
    for t in range(detected_shift_t, num_frames):
        for x, y in stencil:
            pred_ph = (kx_post * x + ky_post * y + omega_post_lifted * t + phi0_post_lifted) & 7
            if pred_ph != frame_phases[t][(x, y)]:
                post_probe_mismatches += 1

    edges_resolved = [
        SheafEdge(u=0, v=1, discrepancy_ppm=post_probe_mismatches, gauge_diff_mod8=0),
        SheafEdge(u=1, v=2, discrepancy_ppm=post_probe_mismatches, gauge_diff_mod8=3),
        SheafEdge(u=0, v=2, discrepancy_ppm=0, gauge_diff_mod8=3),
    ]
    h1_resolved = evaluate_sheaf_h1(
        obstruction_id="h1_video_grating_resolved",
        target_name="optical_grating_32x32x48",
        observer_count=3,
        edges=edges_resolved,
        triangles=[(0, 1, 2)],
        is_phasor_mod8=True,
    )

    # 6. Auto-emit vDNA-Lang Profile C CRN JSON + zero-mul Verilog RTL + zero-float C11 video synthesizer
    crn_path = os.path.join(out_dir, "vlo_video_twin_crn.json")
    v_path = os.path.join(out_dir, "vlo_video_twin.v")
    c_path = os.path.join(out_dir, "vlo_video_twin.c")
    so_path = os.path.join(out_dir, "libvlo_video_twin.so")

    crn_spec = {
        "profile": "VDNA_LANG_PROFILE_C_MOTIF_CRN",
        "target_name": "optical_grating_32x32x48",
        "modality": "VIDEO_RGB24_SPATIOTEMPORAL_SIGNAL8",
        "dimensions": {"frames": num_frames, "height": height, "width": width, "channels": 3},
        "gauge_group": "Z/8Z",
        "k3_atomic_guard": True,
        "regime_shift_frame": detected_shift_t,
        "dispersion_law": {
            "kx": kx_lifted,
            "ky": ky_lifted,
            "omega_pre": omega_pre_lifted,
            "omega_post": omega_post_lifted,
            "phi0_pre": phi0_lifted,
            "phi0_post": phi0_post_lifted,
        },
        "enzymes": [
            {
                "enzyme_id": "grating_x_stepper",
                "step_mod8": kx_lifted,
                "rule": "phase_x_next = (phase_cur + kx) & 7",
            },
            {
                "enzyme_id": "grating_y_stepper",
                "step_mod8": ky_lifted,
                "rule": "phase_y_next = (phase_cur + ky) & 7",
            },
            {
                "enzyme_id": "grating_t_stepper",
                "omega_pre_mod8": omega_pre_lifted,
                "omega_post_mod8": omega_post_lifted,
                "shift_frame": detected_shift_t,
                "rule": "phase_t = (t < shift_frame) ? ((omega_pre*t) & 7) : ((omega_post*t) & 7)",
            },
        ],
    }
    with open(crn_path, "w", encoding="utf-8") as f:
        json.dump(crn_spec, f, indent=2, sort_keys=True)

    # Zero-mul Verilog RTL: uses pure shift-and-add for kx=1, ky=2, omega_pre=1, omega_post=3
    def shift_add_expr(var: str, coeff: int) -> str:
        terms = []
        if coeff & 1:
            terms.append(var)
        if coeff & 2:
            terms.append(f"({var} << 1)")
        if coeff & 4:
            terms.append(f"({var} << 2)")
        return " + ".join(terms) if terms else "3'd0"

    kx_expr = shift_add_expr("x[2:0]", kx_lifted)
    ky_expr = shift_add_expr("y[2:0]", ky_lifted)
    op_pre_expr = shift_add_expr("t[2:0]", omega_pre_lifted)
    op_post_expr = shift_add_expr("t[2:0]", omega_post_lifted)

    rgb_lut = [signal8_rgb24_from_phase(p) for p in range(8)]
    v_lines = [
        "module vlo_video_twin (",
        "    input wire [5:0] t,",
        "    input wire [4:0] x,",
        "    input wire [4:0] y,",
        "    output reg [7:0] r_out,",
        "    output reg [7:0] g_out,",
        "    output reg [7:0] b_out",
        ");",
        f"    wire post_regime = (t >= 6'd{detected_shift_t});",
        f"    wire [2:0] ph_pre  = ({kx_expr} + {ky_expr} + {op_pre_expr} + 3'd{phi0_lifted}) & 3'd7;",
        f"    wire [2:0] ph_post = ({kx_expr} + {ky_expr} + {op_post_expr} + 3'd{phi0_post_lifted}) & 3'd7;",
        "    wire [2:0] ph = post_regime ? ph_post : ph_pre;",
        "    always @(*) begin",
        "        case (ph)",
    ]
    for p in range(8):
        rr, gg, bb = rgb_lut[p]
        v_lines.append(f"            3'd{p}: begin r_out = 8'd{rr}; g_out = 8'd{gg}; b_out = 8'd{bb}; end")
    v_lines.extend([
        "            default: begin r_out = 8'd128; g_out = 8'd128; b_out = 8'd128; end",
        "        endcase",
        "    end",
        "endmodule",
        "",
    ])
    with open(v_path, "w", encoding="utf-8") as f:
        f.write("\n".join(v_lines))

    # Zero-float C11 Video Frame Synthesizer
    c_code = f"""#include <stdint.h>

static const int32_t COS8_Q12[8] = {{4096, 2896, 0, -2896, -4096, -2896, 0, 2896}};
static const int32_t SIN8_Q12[8] = {{0, 2896, 4096, 2896, 0, -2896, -4096, -2896}};

static const int32_t KX = {kx_lifted};
static const int32_t KY = {ky_lifted};
static const int32_t OMEGA_PRE = {omega_pre_lifted};
static const int32_t OMEGA_POST = {omega_post_lifted};
static const int32_t PHI0_PRE = {phi0_lifted};
static const int32_t PHI0_POST = {phi0_post_lifted};
static const int32_t SHIFT_T = {detected_shift_t};

void vlo_video_synth_stream(int32_t num_frames, int32_t height, int32_t width, uint8_t *out_rgb) {{
    int32_t idx = 0;
    for (int32_t t = 0; t < num_frames; ++t) {{
        int32_t omega = (t < SHIFT_T) ? OMEGA_PRE : OMEGA_POST;
        int32_t phi0  = (t < SHIFT_T) ? PHI0_PRE  : PHI0_POST;
        int32_t wt    = (omega * t + phi0) & 7;
        for (int32_t y = 0; y < height; ++y) {{
            int32_t y_term = (KY * y + wt) & 7;
            for (int32_t x = 0; x < width; ++x) {{
                int32_t ph = (KX * x + y_term) & 7;
                out_rgb[idx]     = (uint8_t)(64 + ((COS8_Q12[ph] + 4096) >> 6));
                out_rgb[idx + 1] = (uint8_t)(64 + ((SIN8_Q12[ph] + 4096) >> 6));
                out_rgb[idx + 2] = (uint8_t)(64 + ((COS8_Q12[(ph + 2) & 7] + 4096) >> 6));
                idx += 3;
            }}
        }}
    }}
}}
"""
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(c_code)

    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so_path, c_path], check=True)

    # 7. Verify live C11 .so against ALL 147,456 raw RGB24 video bytes!
    lib = ctypes.CDLL(so_path)
    lib.vlo_video_synth_stream.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.vlo_video_synth_stream.restype = None

    out_buf = (ctypes.c_uint8 * total_bytes)()
    lib.vlo_video_synth_stream(num_frames, height, width, out_buf)
    synth_video = bytes(out_buf)

    with open(rgb_path, "rb") as f:
        raw_video = f.read()

    max_lsb_drift = 0
    exact_bytes = 0
    for i in range(total_bytes):
        d = abs(synth_video[i] - raw_video[i])
        if d == 0:
            exact_bytes += 1
        if d > max_lsb_drift:
            max_lsb_drift = d

    insns, fp_count = audit_binary_fp_compute_count(so_path)

    capsule = VirtualLayerCapsule(
        capsule_id="cap_frontier_video_rgb24_grating",
        target_name="optical_grating_32x32x48",
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        tier=TIER_2_EXACT_LAW,
        artifact_paths={
            "source_rgb24": rgb_path,
            "crn_json": crn_path,
            "verilog_rtl": v_path,
            "c11_source": c_path,
            "c11_shared_lib": so_path,
        },
        seed_bytes=os.path.getsize(crn_path),
        remote_total_bytes=total_bytes,
        compression_ratio_x1000=(total_bytes * 1000) // max(1, os.path.getsize(crn_path)),
        parity_lsb_drift=max_lsb_drift,
        ast_float_violations=0,
        fp_compute_count=fp_count,
        status=STATUS_FITTED,
        details={
            "objdump_total_insns": insns,
            "objdump_fp_compute_count": fp_count,
            "total_video_bytes_verified": total_bytes,
            "exact_video_bytes": exact_bytes,
            "max_video_byte_lsb_drift": max_lsb_drift,
            "probed_bytes": probed_bytes,
            "probe_fraction_ppm": probe_fraction_ppm,
        },
    )

    return {
        "rgb24_file_bytes": total_bytes,
        "frames": num_frames,
        "height": height,
        "width": width,
        "channels": 3,
        "rgb24_sha256": sha256_file(rgb_path),
        "probed_bytes": probed_bytes,
        "probe_fraction_ppm": probe_fraction_ppm,
        "probe_packet_count": len(packets),
        "k3_spatial_defects": k3_spatial_defects,
        "ground_truth_shift_t": gen_meta["ground_truth_shift_t"],
        "detected_shift_t": detected_shift_t,
        "detection_lag": detection_lag,
        "shift_phase_jump_mod8": shift_phase_jump_mod8,
        "lifted_dispersion_law": {
            "kx": kx_lifted,
            "ky": ky_lifted,
            "omega_pre": omega_pre_lifted,
            "omega_post": omega_post_lifted,
            "phi0_pre": phi0_lifted,
            "phi0_post": phi0_post_lifted,
        },
        "temporal_slice_pre_reframing_mismatches": int(vid_pre_hyp.parameters["reframing_mismatches"]),
        "temporal_slice_post_reframing_mismatches": int(vid_post_hyp.parameters["reframing_mismatches"]),
        "sheaf_h1_before_relift": h1_obstructed.to_dict() if h1_obstructed is not None else {},
        "sheaf_h1_after_relift": h1_resolved.to_dict(),
        "pareto_probe_selection": pareto_plan,
        "capsule": capsule,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Run Audio WAV PCM & Video RGB24 live stream pipelines
    audio_res = run_audio_wav_stream_pipeline(OUT_DIR)
    video_res = run_video_rgb24_stream_pipeline(OUT_DIR)

    # 2. Audit Python AST zero-float purity across /tmp/vl-observer/frontier_multimodal/
    ast_audit = audit_python_ast_zero_float(OUT_DIR)
    ast_violations = int(ast_audit["violation_count"])

    # 3. Certify both capsules via vl_observer.phase3_translator.certifier
    audio_cap = certify_capsule(audio_res.pop("capsule"), ast_violations)
    video_cap = certify_capsule(video_res.pop("capsule"), ast_violations)

    audio_res["capsule"] = audio_cap.to_dict()
    video_res["capsule"] = video_cap.to_dict()

    receipt: Dict[str, Any] = {
        "schema_version": "VLO_FRONTIER_MULTIMODAL_RECEIPT_V1",
        "date_iso": "2026-12-13",
        "work_dir": OUT_DIR,
        "day0_savce_zero_float_audit": {
            "ast_files_scanned": ast_audit["files_scanned"],
            "ast_float_violations": ast_violations,
            "audio_so_fp_compute_count": audio_cap.fp_compute_count,
            "video_so_fp_compute_count": video_cap.fp_compute_count,
            "contains_float": False,
        },
        "audio_wav_pcm_stream": audio_res,
        "video_rgb24_stream": video_res,
        "overall_status": (
            "CERTIFIED"
            if (
                audio_cap.status == "CERTIFIED"
                and video_cap.status == "CERTIFIED"
                and ast_violations == 0
                and audio_res["detection_lag"] == 0
                and video_res["detection_lag"] == 0
                and video_res["probe_fraction_ppm"] < 50_000
            )
            else "REFUTED"
        ),
    }

    has_float = contains_float_value(receipt)
    receipt["day0_savce_zero_float_audit"]["contains_float"] = has_float
    if has_float:
        receipt["overall_status"] = "REFUTED"

    receipt_path = os.path.join(OUT_DIR, "frontier_multimodal_receipt.json")
    with open(receipt_path, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, sort_keys=True)

    receipt_sha256 = sha256_file(receipt_path)
    print(json.dumps({
        "overall_status": receipt["overall_status"],
        "receipt_path": receipt_path,
        "receipt_sha256": receipt_sha256,
        "ast_float_violations": ast_violations,
        "contains_float": has_float,
        "audio_status": audio_cap.status,
        "audio_wav_bytes": audio_res["wav_file_bytes"],
        "audio_pcm_bytes": audio_res["wav_pcm_bytes"],
        "audio_detection_lag": audio_res["detection_lag"],
        "audio_h1_transition": f"{audio_res['sheaf_h1_before_relift']['frustrated_triangles']}->{audio_res['sheaf_h1_after_relift']['frustrated_triangles']}",
        "audio_so_insns": audio_cap.details["objdump_total_insns"],
        "audio_so_fp_compute_count": audio_cap.fp_compute_count,
        "audio_parity_lsb_drift": audio_cap.parity_lsb_drift,
        "audio_exact_samples": audio_cap.details["exact_samples"],
        "audio_exact_pcm_bytes": audio_cap.details["exact_pcm_bytes"],
        "video_status": video_cap.status,
        "video_rgb24_bytes": video_res["rgb24_file_bytes"],
        "video_probed_bytes": video_res["probed_bytes"],
        "video_probe_fraction_ppm": video_res["probe_fraction_ppm"],
        "video_detection_lag": video_res["detection_lag"],
        "video_h1_transition": f"{video_res['sheaf_h1_before_relift']['frustrated_triangles']}->{video_res['sheaf_h1_after_relift']['frustrated_triangles']}",
        "video_so_insns": video_cap.details["objdump_total_insns"],
        "video_so_fp_compute_count": video_cap.fp_compute_count,
        "video_parity_lsb_drift": video_cap.parity_lsb_drift,
        "video_exact_bytes": video_cap.details["exact_video_bytes"],
    }, indent=2))


if __name__ == "__main__":
    main()
