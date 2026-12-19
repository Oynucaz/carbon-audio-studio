"""Optional local ONNX integration tests, using a generated signal.

Set CARBON_TEST_MODEL_DIR to a directory with DPDFNet and Silero ONNX
models. The tests do not download models or write to the model directory.
"""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from backend.engine import cleaner


MODEL_DIR = os.environ.get("CARBON_TEST_MODEL_DIR")


@unittest.skipUnless(MODEL_DIR, "Set CARBON_TEST_MODEL_DIR to test local ONNX models")
class LocalModelTests(unittest.TestCase):
    def test_dpdfnet_changes_noisy_synthetic_audio(self):
        directory = Path(MODEL_DIR)
        primary = directory / "dpdfnet8_48khz_hr.onnx"
        alternate = directory / "dpdfnet2_48khz_hr.onnx"
        self.assertTrue(primary.is_file() or alternate.is_file(), "No DPDFNet model found")
        sample_rate = 48000
        t = np.arange(sample_rate * 2, dtype=np.float64) / sample_rate
        envelope = np.clip(np.sin(2 * np.pi * 2 * t), 0.0, 1.0)
        voiced = envelope * (0.12 * np.sin(2 * np.pi * 175 * t)
                             + 0.07 * np.sin(2 * np.pi * 700 * t))
        noise = np.random.default_rng(2026).normal(0, 0.045, len(t))
        audio = (voiced + noise).astype(np.float32)
        with patch.multiple(cleaner, DPDFNET8_HR_PATH=primary, DPDFNET2_HR_PATH=alternate,
                            _dpdf8_pool=[], _POOL_SIZE=1):
            self.assertTrue(cleaner.get_dpdf_pool(), "The ONNX denoiser did not load")
            dry = cleaner.run_bidirectional_dpdfnet_48k(audio, 0)
            wet = cleaner.run_bidirectional_dpdfnet_48k(audio, 100)

        np.testing.assert_array_equal(dry, audio)
        self.assertEqual(wet.shape, audio.shape)
        self.assertTrue(np.isfinite(wet).all())
        self.assertGreater(float(np.sqrt(np.mean((wet - dry) ** 2))), 0.001)
        self.assertGreater(float(np.sqrt(np.mean(wet ** 2))), 1e-5)
        print(f"DPDFNet synthetic input RMS={np.sqrt(np.mean(dry ** 2)):.5f}, "
              f"output RMS={np.sqrt(np.mean(wet ** 2)):.5f}")

    def test_silero_offline_session_processes_audio_frames(self):
        model_path = Path(MODEL_DIR) / "silero_vad.onnx"
        self.assertTrue(model_path.is_file(), "No Silero VAD model found")
        t = np.arange(16000, dtype=np.float64) / 16000
        audio = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        with patch.multiple(cleaner, SILERO_VAD_PATH=model_path, _vad_session=None):
            session = cleaner.get_vad_session()
            self.assertIsNotNone(session)
            self.assertIn("CPUExecutionProvider", session.get_providers())
            frames, seconds = cleaner.compute_vad_probabilities(audio, 16000)
        self.assertEqual(frames.shape, (32,))
        self.assertEqual(seconds, 0.032)
        self.assertTrue(np.isfinite(frames).all())
        self.assertTrue(np.all((0.0 <= frames) & (frames <= 1.0)))


if __name__ == "__main__":
    unittest.main()
