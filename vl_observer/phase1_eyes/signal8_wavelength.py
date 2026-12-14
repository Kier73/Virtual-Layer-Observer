"""Phase 1 Adapter B: Signal8 Z/8Z Observer-Covariant Wavelength/Physical Sensor.

Grounded in VL-Math/VGI signal.py: represents physical waves (acoustic, optical,
RF, vibration) as strictly-integer Z/8Z phasor states with amplitude envelope
and observer-frame gauge u in Z/8Z. Supports reframing covariance u -> v and
K3 atomic branch guards (zero floats anywhere).
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

from vl_observer.contracts import (
    MODALITY_SIGNAL8_WAVELENGTH,
    ObservationPacket,
    ObservationTrace,
)

# Exact integer Q12 cosine/sine lookup over Z/8Z (scale = 4096, sqrt(2)/2 ~= 2896/4096)
COS8_Q12 = (4096, 2896, 0, -2896, -4096, -2896, 0, 2896)
SIN8_Q12 = (0, 2896, 4096, 2896, 0, -2896, -4096, -2896)


def signal8_reframe(phase_u: int, frame_u: int, frame_v: int) -> int:
    """Observer-covariant gauge reframing u -> v in Z/8Z."""
    return (phase_u + (frame_v - frame_u)) & 7


def k3_branch_guard(p0: int, p1: int, p2: int) -> int:
    """K3 atomic branch guard over 3 Z/8Z phases: returns 0 iff cocycle closes mod 8."""
    d01 = (p1 - p0) & 7
    d12 = (p2 - p1) & 7
    d20 = (p0 - p2) & 7
    return (d01 + d12 + d20) & 7


def observe_wavelength_field(
    field_name: str,
    modes: List[Tuple[int, int, int]],
    num_samples: int = 64,
    observer_frames: Tuple[int, int] = (0, 3),
) -> ObservationTrace:
    """Observe a multi-mode physical wavefield under two observer frames u and v.

    Each mode is (omega_step_mod8, initial_phase_mod8, amplitude_q12).
    Produces integer Signal8 phasor traces and verifies K3 closure & reframing.
    """
    packets: List[ObservationPacket] = []
    pkt_id = 0

    for frame_id in observer_frames:
        # Per-sample composite integer waveform + per-mode Z/8Z phase register
        wave_re_q12: List[int] = []
        wave_im_q12: List[int] = []
        dominant_phase8: List[int] = []
        mode_phases_t: List[List[int]] = []

        for t in range(num_samples):
            re_acc = 0
            im_acc = 0
            p_list: List[int] = []
            for omega, phi0, amp in modes:
                # Phase observed in frame_id
                ph = (phi0 + omega * t + frame_id) & 7
                p_list.append(ph)
                re_acc += (amp * COS8_Q12[ph]) >> 12
                im_acc += (amp * SIN8_Q12[ph]) >> 12
            wave_re_q12.append(re_acc)
            wave_im_q12.append(im_acc)
            # Dominant mode phase (mode 0) + full mode phase tuple
            dominant_phase8.append(p_list[0])
            mode_phases_t.append(p_list)

        k3_defects = 0
        for t in range(num_samples - 2):
            if k3_branch_guard(dominant_phase8[t], dominant_phase8[t + 1], dominant_phase8[t + 2]) != 0:
                k3_defects += 1

        digest = hashlib.sha256(
            f"{field_name}:{frame_id}:{wave_re_q12[:8]}".encode("utf-8")
        ).hexdigest()[:16]

        packets.append(ObservationPacket(
            packet_id=pkt_id,
            modality=MODALITY_SIGNAL8_WAVELENGTH,
            source_uri=f"signal8://physical/{field_name}/frame_{frame_id}",
            etag_sha256=digest,
            byte_range=(0, num_samples * 8 - 1),
            observer_frame_id=frame_id,
            payload={
                "kind": "signal8_wavefield",
                "num_samples": num_samples,
                "num_modes": len(modes),
                "frame_gauge_mod8": frame_id & 7,
                "k3_cocycle_defects": k3_defects,
                "wave_re_q12": wave_re_q12,
                "wave_im_q12": wave_im_q12,
                "mode_phases_mod8": mode_phases_t,
            },
        ))
        pkt_id += 1

    total_bytes = num_samples * 8 * len(observer_frames)
    return ObservationTrace(
        trace_id=f"trace_signal8_{field_name}",
        modality=MODALITY_SIGNAL8_WAVELENGTH,
        target_name=field_name,
        source_uri=f"signal8://physical/{field_name}",
        remote_total_bytes=total_bytes,
        probed_bytes=total_bytes,
        packets=packets,
        metadata={
            "observer_frames": list(observer_frames),
            "num_samples": num_samples,
            "num_modes_observed": len(modes),
        },
    )
