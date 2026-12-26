from __future__ import annotations

import tempfile
import unittest

from frontier_multimodal.multimodal_stream_observer import (
    generate_acoustic_doppler_wav,
    generate_optical_grating_rgb24,
    run_audio_wav_stream_pipeline,
    run_video_rgb24_stream_pipeline,
)


class ParameterizedMultimodalObserverTests(unittest.TestCase):
    def test_audio_observer_detects_nondefault_shift_and_alternate_frequency_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_audio_wav_stream_pipeline(
                directory,
                shift_t=65,
                pre_omega_mod8=4,
                post_omega_mod8=3,
            )
        self.assertEqual(result["ground_truth_shift_t"], 65)
        self.assertEqual(result["detected_shift_t"], 65)
        self.assertEqual(result["detection_lag"], 0)
        self.assertEqual(result["lifted_pre_modes"][2]["omega_mod8"], 4)
        self.assertEqual(result["lifted_post_modes"][2]["omega_mod8"], 3)
        self.assertEqual(result["capsule"].parity_lsb_drift, 0)
        self.assertEqual(result["sheaf_h1_after_relift"]["status"], "RESOLVED")

    def test_video_observer_detects_nondefault_spatiotemporal_law(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_video_rgb24_stream_pipeline(
                directory,
                shift_t=17,
                kx=2,
                ky=3,
                omega_pre=1,
                omega_post=5,
                phi0=2,
            )
        self.assertEqual(result["ground_truth_shift_t"], 17)
        self.assertEqual(result["detected_shift_t"], 17)
        self.assertEqual(result["detection_lag"], 0)
        self.assertEqual(result["lifted_dispersion_law"]["kx"], 2)
        self.assertEqual(result["lifted_dispersion_law"]["ky"], 3)
        self.assertEqual(result["lifted_dispersion_law"]["omega_pre"], 1)
        self.assertEqual(result["lifted_dispersion_law"]["omega_post"], 5)
        self.assertEqual(result["capsule"].parity_lsb_drift, 0)
        self.assertEqual(result["probe_fraction_ppm"], 3906)
        self.assertEqual(result["sheaf_h1_after_relift"]["status"], "RESOLVED")

    def test_audio_generator_rejects_transition_without_pre_and_post_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_acoustic_doppler_wav(
                    f"{directory}/bad.wav",
                    shift_t=128,
                    post_omega_mod8=4,
                )

    def test_audio_generator_rejects_aliased_or_noncanonical_frequency_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            for pre, post in ((3, 3), (3, 6), (4, 4), (1, 4)):
                with self.subTest(pre=pre, post=post):
                    with self.assertRaises(ValueError):
                        generate_acoustic_doppler_wav(
                            f"{directory}/invalid-{pre}-{post}.wav",
                            pre_omega_mod8=pre,
                            post_omega_mod8=post,
                        )

    def test_video_generator_rejects_unobservable_phase_transition(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                generate_optical_grating_rgb24(
                    f"{directory}/bad.rgb24",
                    shift_t=24,
                    omega_pre=1,
                    omega_post=3,
                )


if __name__ == "__main__":
    unittest.main()
