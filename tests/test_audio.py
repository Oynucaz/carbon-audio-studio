"""Offline regression checks using only deterministic, synthetic audio."""

import io
import math
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.engine import analyzer, cleaner, editor, effects, presets


SR = 16000


def tone(frequency, count=SR, amplitude=0.25, sample_rate=SR):
    time = np.arange(count, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def rms(audio):
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def tone_amplitude(audio, frequency, sample_rate=SR):
    time = np.arange(len(audio)) / sample_rate
    return float(2 * abs(np.dot(audio, np.exp(-2j * np.pi * frequency * time))) / len(audio))


class CleaningTests(unittest.TestCase):
    def test_resampling_preserves_channels_duration_and_frequency(self):
        mono = tone(440)
        audio = np.column_stack((mono, -0.5 * mono))
        converted = cleaner.resample_audio(audio, SR, 48000)
        self.assertEqual(converted.shape, (48000, 2))
        self.assertEqual(converted.dtype, np.float32)
        np.testing.assert_allclose(converted[:, 1], -0.5 * converted[:, 0], atol=1e-6)
        self.assertAlmostEqual(tone_amplitude(converted[:, 0], 440, 48000), 0.25, delta=0.002)
        np.testing.assert_allclose(cleaner.resample_audio(mono, SR, SR), mono)

    def test_dc_removal_centers_each_channel(self):
        reference = tone(440)
        audio = np.column_stack((reference + 0.2, reference * 0.5 - 0.1))
        result = cleaner.remove_dc_offset(audio)
        np.testing.assert_allclose(result.mean(axis=0), [0.0, 0.0], atol=3e-6)
        np.testing.assert_allclose(result, np.column_stack((reference, reference * 0.5)), atol=3e-6)
        self.assertEqual(cleaner.remove_dc_offset(audio[:, 0]).ndim, 1)

    def test_dual_mono_detection_rejects_silent_or_distinct_channels(self):
        signal = tone(440)
        self.assertTrue(cleaner.is_dual_mono_voice(np.column_stack((signal, 0.8 * signal))))
        self.assertFalse(cleaner.is_dual_mono_voice(np.column_stack((signal, tone(660)))))
        self.assertFalse(cleaner.is_dual_mono_voice(np.column_stack((signal, np.zeros_like(signal)))))
        self.assertFalse(cleaner.is_dual_mono_voice(np.column_stack((signal[:100], signal[:100]))))

    def test_mains_hum_removes_target_and_retains_unrelated_tone(self):
        count = SR * 4
        reference = tone(1000, count)
        contaminated = reference + tone(50, count, 0.15) + tone(100, count, 0.05)
        corrected = cleaner.remove_mains_hum(contaminated, SR, "50hz")
        # Measure the steady-state region, excluding the filter's edge transients.
        middle = slice(SR, -SR)
        for hz in (50, 100, 1000):
            before = tone_amplitude(contaminated[middle], hz)
            after = tone_amplitude(corrected[middle], hz)
            delta = 20 * np.log10(max(after, 1e-12) / before)
            print(f"Hum filter, {hz} Hz: {before:.6f} -> {after:.6f} ({delta:+.2f} dB)")
        self.assertLess(tone_amplitude(corrected[middle], 50),
                        0.10 * tone_amplitude(contaminated[middle], 50))
        self.assertLess(tone_amplitude(corrected[middle], 100),
                        0.10 * tone_amplitude(contaminated[middle], 100))
        self.assertAlmostEqual(tone_amplitude(corrected[middle], 1000), 0.25, delta=0.005)
        self.assertEqual(corrected.shape, contaminated.shape)
        np.testing.assert_array_equal(cleaner.remove_mains_hum(contaminated, SR, "off"), contaminated)

    def test_vad_energy_fallback_and_gate_do_not_require_models(self):
        speech_like = tone(440, SR * 3)
        speech_like[:SR] = 0.0
        speech_like[-SR:] = 0.0
        with patch.object(cleaner, "get_vad_session", return_value=None):
            probabilities, frame_sec = cleaner.compute_vad_probabilities(speech_like, SR)
        self.assertAlmostEqual(frame_sec, 0.032)
        self.assertTrue(np.all((probabilities >= 0.0) & (probabilities <= 1.0)))
        self.assertGreater(float(np.mean(probabilities[40:50])), 0.9)
        self.assertLess(float(np.mean(probabilities[5:15])), 0.01)

        frames = np.zeros(100, dtype=np.float32)
        frames[30:60] = 0.95
        audio = np.full(51200, 0.1, dtype=np.float32)
        gated = cleaner.apply_neural_vad_gate(audio, SR, 100, precomputed_vad=(frames, frame_sec))
        self.assertEqual(gated.shape, audio.shape)
        self.assertLess(rms(gated[:SR // 2]), 0.001)
        self.assertAlmostEqual(rms(gated[SR * 6 // 5:SR * 17 // 10]), 0.1, delta=0.001)

    def test_neural_denoiser_without_models_is_passthrough(self):
        audio = tone(440, 4800, sample_rate=48000)
        with patch.object(cleaner, "get_dpdf_pool", return_value=[]):
            result = cleaner.run_bidirectional_dpdfnet_48k(audio, 100)
        np.testing.assert_array_equal(result, audio)


class EditingTests(unittest.TestCase):
    def test_trim_clamps_and_fades(self):
        audio = np.ones((SR, 2), dtype=np.float32)
        result = editor.trim_to_selection(audio, SR, 0.5, -1.0)
        self.assertEqual(result.shape, (SR // 2, 2))
        np.testing.assert_array_equal(result[0], [0.0, 0.0])
        np.testing.assert_array_equal(result[-1], [0.0, 0.0])
        np.testing.assert_array_equal(result[len(result) // 2], [1.0, 1.0])
        np.testing.assert_array_equal(audio, np.ones_like(audio))
        np.testing.assert_array_equal(editor.trim_to_selection(audio, SR, 0.1, 0.105), audio)

    def test_delete_edge_and_full_selection(self):
        audio = tone(440)
        np.testing.assert_array_equal(editor.delete_selection(audio, SR, 0, 0.25), audio[SR // 4:])
        np.testing.assert_array_equal(editor.delete_selection(audio, SR, 0, 2), audio)

    def test_silence_and_fades_preserve_samples_outside_selection(self):
        original = np.ones(SR, dtype=np.float32)
        start, end = SR // 4, 3 * SR // 4
        silenced = editor.silence_selection(original, SR, 0.25, 0.75)
        np.testing.assert_array_equal(silenced[:start], original[:start])
        np.testing.assert_array_equal(silenced[end:], original[end:])
        self.assertEqual(silenced[SR // 2], 0.0)
        for mode in ("fade_in", "fade_out"):
            with self.subTest(mode=mode):
                faded = editor.apply_fade(original, SR, mode, 0.25, 0.75)
                np.testing.assert_array_equal(faded[:start], original[:start])
                np.testing.assert_array_equal(faded[end:], original[end:])
                self.assertAlmostEqual(float(faded[start]), 0.0 if mode == "fade_in" else 1.0)
                self.assertAlmostEqual(float(faded[end - 1]), 1.0 if mode == "fade_in" else 0.0)
                delta = np.diff(faded[start:end])
                self.assertTrue(np.all(delta >= -1e-6 if mode == "fade_in" else delta <= 1e-6))
        np.testing.assert_array_equal(original, np.ones_like(original))

    def test_splice_upgrades_mono_to_stereo_and_preserves_boundaries(self):
        original = np.full(SR, 0.2, dtype=np.float32)
        region = np.tile([0.4, -0.4], (SR // 2, 1)).astype(np.float32)
        start = SR // 4
        end = start + len(region)
        result = editor.splice_region_audio(original, region, SR, start, end)
        self.assertEqual(result.shape, (SR, 2))
        np.testing.assert_allclose(result[:start], 0.2, atol=1e-7)
        np.testing.assert_allclose(result[end:], 0.2, atol=1e-7)
        np.testing.assert_allclose(result[start], [0.2, 0.2], atol=1e-7)
        np.testing.assert_allclose(result[end - 1], [0.2, 0.2], atol=1e-7)
        np.testing.assert_allclose(result[SR // 2], [0.4, -0.4], atol=1e-7)

    def test_silence_plan_keeps_original_and_processed_tracks_in_sync(self):
        audio = tone(440, SR * 3)
        probs = np.zeros(150, dtype=np.float32)
        probs[10:30] = 0.95
        probs[110:130] = 0.95
        plan = editor.compute_silence_trim_plan(audio, SR, precomputed_vad=(probs, 0.02))
        self.assertEqual(len(plan), 2)
        self.assertLess(plan[0][1], plan[1][0])
        original_trimmed = editor.apply_silence_trim_plan(audio, SR, plan)
        processed_trimmed = editor.apply_silence_trim_plan(0.5 * audio, SR, plan)
        self.assertLess(len(original_trimmed), len(audio))
        np.testing.assert_allclose(processed_trimmed, 0.5 * original_trimmed, atol=1e-6)
        self.assertEqual(editor.compute_silence_trim_plan(
            audio, SR, precomputed_vad=(np.zeros_like(probs), 0.02)), [[0, len(audio)]])


class AnalysisAndMasteringTests(unittest.TestCase):
    def test_waveform_and_empty_audio(self):
        audio = np.array([-0.5, -0.25, 0.25, 0.5], dtype=np.float32)
        peaks = analyzer.compute_waveform_peaks(audio, num_buckets=2)
        np.testing.assert_allclose(peaks["mins"], [-0.5, 0.25], atol=1e-4)
        np.testing.assert_allclose(peaks["maxs"], [-0.25, 0.5], atol=1e-4)
        np.testing.assert_allclose(peaks["rms"], [math.sqrt(0.15625)] * 2, atol=1e-4)
        self.assertEqual(analyzer.compute_waveform_peaks(np.array([], dtype=np.float32)),
                         {"mins": [], "maxs": [], "rms": []})

    def test_audio_metrics_and_spectrogram(self):
        audio = tone(1000)
        metrics = analyzer.analyze_audio_metrics(audio, SR)
        self.assertEqual(metrics["duration_sec"], 1.0)
        self.assertEqual(metrics["sample_rate"], SR)
        self.assertEqual(metrics["channels"], 1)
        self.assertAlmostEqual(metrics["peak_dbfs"], 20 * math.log10(0.25), delta=0.1)
        self.assertTrue(math.isfinite(metrics["lufs"]))
        with Image.open(io.BytesIO(analyzer.render_spectrogram_png(audio, SR, 120, 80))) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (120, 80))
            self.assertGreater(np.asarray(image).max(), np.asarray(image).min())
        with Image.open(io.BytesIO(analyzer.render_spectrogram_png(audio[:100], SR, 120, 80))) as image:
            self.assertEqual(np.asarray(image).max(), 0)
        self.assertEqual(analyzer.analyze_audio_metrics(audio[:0], SR)["duration_sec"], 0.0)

    def test_limiter_unity_and_peak_ceiling(self):
        below = np.column_stack((tone(440), tone(660, amplitude=0.1)))
        np.testing.assert_array_equal(effects.apply_transparent_lookahead_limiter(below, SR), below)
        hot = 6 * below
        limited = effects.apply_transparent_lookahead_limiter(hot, SR)
        self.assertEqual(limited.shape, hot.shape)
        self.assertLessEqual(float(np.max(np.abs(limited))), 10 ** (-1 / 20) + 1e-7)
        self.assertTrue(np.isfinite(limited).all())

    def test_mastering_targets_loudness_without_a_model(self):
        audio = tone(1000, SR * 2, 0.06)
        config = dict(low_cut_hz=0.0, vad_gate_strength=0.0, breath_reduction=0.0,
                      target_lufs=-16.0, limiter_enabled=True)
        with patch.object(effects, "compute_vad_probabilities") as vad:
            result = effects.apply_effects_and_mastering(audio, SR, config)
            vad.assert_not_called()
        self.assertEqual(result.shape, audio.shape)
        self.assertAlmostEqual(analyzer.analyze_audio_metrics(result, SR)["lufs"], -16.0, delta=0.2)
        self.assertGreater(rms(result), rms(audio))

    def test_stem_cache_key_tracks_cleaning_and_ignores_mastering(self):
        defaults = presets.merge_config(None)
        self.assertEqual(presets.get_neural_stem_key(defaults),
                         presets.get_neural_stem_key(presets.merge_config({"target_lufs": -20.0})))
        self.assertNotEqual(presets.get_neural_stem_key(defaults),
                            presets.get_neural_stem_key(presets.merge_config({"declick_strength": 0.0})))
        merged = presets.merge_config({"unknown": 1, "target_lufs": None})
        self.assertNotIn("unknown", merged)
        self.assertEqual(merged["target_lufs"], defaults["target_lufs"])


if __name__ == "__main__":
    unittest.main()
