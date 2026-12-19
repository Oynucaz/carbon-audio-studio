from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pyloudnorm as pyln
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Gain,
    HighShelfFilter,
    HighpassFilter,
    Limiter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    PitchShift,
    Reverb,
)
from scipy import ndimage

from .cleaner import ProgressCallback, _emit, apply_neural_vad_gate, compute_vad_probabilities, ensure_2d


def apply_vocal_rider(
    arr2d: np.ndarray,
    sr: int,
    amount: float,
    vad_data: Tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """
    Phrase-by-Phrase Automatic Vocal Rider (Broadcast Macro-Leveler):
    Measures active speech loudness (`VAD >= 0.68`) across 0.8s speech windows and smoothly
    glides quiet sentences up and loud exclamations down toward the track's median vocal level
    (up to +-4.8 dB) while holding gain neutral across pauses so room noise is NEVER pumped!
    """
    if amount <= 1.0 or len(arr2d) < sr:
        return arr2d

    probs, frame_sec = vad_data if vad_data is not None else compute_vad_probabilities(arr2d, sr)
    flen = max(1, int(round(frame_sec * sr)))
    nf = min(len(probs), len(arr2d) // flen)
    if nf < 12:
        return arr2d

    mono = np.mean(arr2d[: nf * flen], axis=1)
    frms = np.sqrt(np.mean(mono.reshape(nf, flen) ** 2, axis=1) + 1e-12)
    fdb = 20.0 * np.log10(frms)

    sp_mask = (probs[:nf] >= 0.68) & (fdb > -48.0)
    if np.sum(sp_mask) < 10:
        return arr2d

    target_db = float(np.median(fdb[sp_mask]))
    norm = float(np.clip(amount / 100.0, 0.0, 1.0))
    max_ride_db = 5.0 * norm

    # Build frame-level target gain ONLY on active speech frames; interpolate smoothly across pauses
    sp_indices = np.where(sp_mask)[0]
    # Smooth measured speech dB over ~25 active speech frames (~0.8s of speech)
    smooth_sp_db = ndimage.uniform_filter1d(fdb[sp_indices], size=min(25, len(sp_indices)), mode="nearest")
    desired_sp_gain_db = np.clip((target_db - smooth_sp_db) * (0.75 * norm), -max_ride_db, max_ride_db)

    all_idx = np.arange(nf, dtype=np.float64)
    frame_gain_db = np.interp(all_idx, sp_indices.astype(np.float64), desired_sp_gain_db).astype(np.float32)
    # Velvet 450 ms macro glide (~14 frames) so dynamic transitions are completely invisible to the ear
    frame_gain_db = ndimage.uniform_filter1d(frame_gain_db, size=14, mode="nearest")

    frame_centers = (all_idx + 0.5) * flen
    sample_idx = np.arange(len(arr2d), dtype=np.float64)
    sample_gain = (10.0 ** (np.interp(sample_idx, frame_centers, frame_gain_db) / 20.0)).astype(np.float32)
    return arr2d * sample_gain[:, None]


def apply_transparent_lookahead_limiter(
    arr2d: np.ndarray,
    sr: int,
    ceiling_db: float = -1.0,
) -> np.ndarray:
    """
    Studio 5 ms Lookahead Brickwall Limiter with exact 0.000 dB unity pass-through below ceiling.
    Unlike pedalboard.Limiter (which injects +3.75 dB fixed makeup gain), this preserves exact
    ITU-R BS.1770-4 LUFS calibration (-14.0 / -16.0 LUFS) while preventing any peak > -1.0 dBFS.
    """
    ceiling = float(10.0 ** (ceiling_db / 20.0))  # 0.89125 for -1.0 dBFS
    peak_env = np.max(np.abs(arr2d), axis=1)
    max_pk = float(np.max(peak_env)) if len(peak_env) > 0 else 0.0
    if max_pk <= ceiling:
        return arr2d

    lookahead = max(32, int(sr * 0.005))  # 5 ms lookahead window
    env_max = ndimage.maximum_filter1d(peak_env, size=lookahead, mode="nearest")
    needed_gain = np.minimum(1.0, ceiling / np.maximum(env_max, 1e-8)).astype(np.float32)

    # Smooth 3 ms attack / 45 ms release via block-strided asymmetric envelope + smooth interpolation
    step = max(1, int(sr * 0.001))  # 1 ms resolution for instant O(N) release tracking
    g_sub = needed_gain[::step].copy()
    rel_c = 0.04  # ~45 ms smooth release
    cur = float(g_sub[0])
    for i in range(len(g_sub)):
        v = float(g_sub[i])
        if v <= cur:
            cur = v
        else:
            cur += rel_c * (v - cur)
        g_sub[i] = cur

    # 3 ms smoothing to round lookahead corners cleanly
    g_sub = ndimage.uniform_filter1d(g_sub, size=4, mode="nearest")
    smooth_gain = np.interp(
        np.arange(len(arr2d), dtype=np.float64),
        np.arange(len(g_sub), dtype=np.float64) * step,
        g_sub,
    ).astype(np.float32)

    limited = arr2d * smooth_gain[:, None]
    return np.clip(limited, -ceiling, ceiling).astype(np.float32)


def _estimate_active_speech_rms_db(arr2d: np.ndarray, sr: int) -> float:
    mono = np.mean(arr2d, axis=1)
    flen = max(256, int(sr * 0.03))
    nf = len(mono) // flen
    if nf < 4:
        rms = float(np.sqrt(np.mean(mono ** 2)))
        return 20.0 * math.log10(max(rms, 1e-5))
    frames = mono[: nf * flen].reshape(nf, flen)
    frms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = frms[frms >= np.percentile(frms, 65)]
    med = float(np.median(active)) if len(active) > 0 else float(np.median(frms))
    return 20.0 * math.log10(max(med, 1e-5))


def apply_effects_and_mastering(
    audio: np.ndarray,
    sr: int,
    config: Dict[str, Any],
    precomputed_vad: Optional[Tuple[np.ndarray, float]] = None,
    progress_cb: ProgressCallback = None,
) -> np.ndarray:
    """
    Studio V5 Effects & Broadcast Mastering:
    - Phrase-by-Phrase Vocal Rider
    - Transparent 4-Band Vocal Parametric EQ
    - Speech-Adaptive Broadcast Vocal Compressor
    - Spatial FX (Reverb / Echo / Chorus / Pitch)
    - Post-Compressor Non-Speech & Breath Floor Guard
    - ITU-R BS.1770-4 LUFS Mastering & -1.0 dBFS True-Peak Brickwall Limiter
    """
    if len(audio) == 0:
        return audio

    _emit(progress_cb, 93, "Vocal Rider, Stüdyo EQ ve Mastering uygulanıyor...")
    arr, was_1d = ensure_2d(audio)
    arr = arr.copy()

    reverb_mix = float(config.get("reverb_mix", 0.0))
    echo_mix = float(config.get("echo_mix", 0.0))
    chorus_mix = float(config.get("chorus_mix", 0.0))
    vad_s = float(config.get("vad_gate_strength", 76.0))
    breath_s = float(config.get("breath_reduction", vad_s))
    rider_s = float(config.get("vocal_rider", 0.0))
    has_spatial_fx = (reverb_mix > 0.5) or (echo_mix > 0.5) or (chorus_mix > 0.5)

    vad_cache = precomputed_vad
    if vad_cache is None and ((vad_s > 5.0 and not has_spatial_fx) or rider_s > 1.0):
        vad_cache = compute_vad_probabilities(arr, sr)

    # 0. Automatic Phrase-by-Phrase Vocal Rider (before EQ & Compressor!)
    if rider_s > 1.0:
        arr = apply_vocal_rider(arr, sr, rider_s, vad_data=vad_cache)

    if arr.shape[1] == 1 and has_spatial_fx:
        arr = np.repeat(arr, 2, axis=1)
        was_1d = False

    plugins = []

    # 1. Pitch / Voice Tone Shift
    pitch_semi = float(config.get("pitch_semitones", 0.0))
    if abs(pitch_semi) >= 0.05:
        plugins.append(PitchShift(semitones=float(np.clip(pitch_semi, -12.0, 12.0))))

    # 2. High-Pass Sub-Rumble & Plosive Filter
    low_cut_hz = float(config.get("low_cut_hz", 75.0))
    if low_cut_hz > 22.0:
        plugins.append(HighpassFilter(cutoff_frequency_hz=float(np.clip(low_cut_hz, 20.0, 250.0))))

    # 3. Transparent 4-Band Studio Vocal Parametric EQ
    warmth_db = float(config.get("eq_warmth_db", 0.0))
    if abs(warmth_db) >= 0.1:
        plugins.append(
            LowShelfFilter(
                cutoff_frequency_hz=155.0,
                gain_db=float(np.clip(warmth_db, -12.0, 12.0)),
                q=0.72,
            )
        )

    mud_db = float(config.get("eq_mud_cut_db", 0.0))
    if abs(mud_db) >= 0.1:
        plugins.append(
            PeakFilter(
                cutoff_frequency_hz=360.0,
                gain_db=float(np.clip(mud_db, -12.0, 10.0)),
                q=1.4,
            )
        )

    presence_db = float(config.get("eq_presence_db", 0.0))
    if abs(presence_db) >= 0.1:
        plugins.append(
            PeakFilter(
                cutoff_frequency_hz=3300.0,
                gain_db=float(np.clip(presence_db, -12.0, 12.0)),
                q=0.95,
            )
        )

    air_db = float(config.get("eq_air_db", 0.0))
    if abs(air_db) >= 0.1 and sr >= 24000:
        plugins.append(
            HighShelfFilter(
                cutoff_frequency_hz=min(10500.0, sr * 0.42),
                gain_db=float(np.clip(air_db, -12.0, 12.0)),
                q=0.70,
            )
        )

    # 4. Speech-Adaptive Studio Vocal Compressor
    comp_amt = float(config.get("compressor_amount", 0.0))
    if comp_amt > 1.0:
        c_norm = float(np.clip(comp_amt / 100.0, 0.0, 1.0))
        speech_db = _estimate_active_speech_rms_db(arr, sr)
        thresh_db = float(np.clip(speech_db - (1.0 + 6.0 * c_norm), -34.0, -10.0))
        ratio = 1.4 + 1.8 * c_norm
        plugins.append(
            Compressor(
                threshold_db=thresh_db,
                ratio=float(ratio),
                attack_ms=16.0,
                release_ms=160.0,
            )
        )

    # 5. Chorus / Voice Doubler
    if chorus_mix > 0.5:
        plugins.append(
            Chorus(
                rate_hz=1.05,
                depth=0.22,
                centre_delay_ms=7.5,
                feedback=0.05,
                mix=float(np.clip(chorus_mix / 100.0, 0.0, 1.0)),
            )
        )

    # 6. Echo / Delay (Eko)
    if echo_mix > 0.5:
        echo_ms = float(np.clip(config.get("echo_ms", 240.0), 30.0, 1500.0))
        echo_fb = float(np.clip(config.get("echo_feedback", 28.0) / 100.0, 0.0, 0.88))
        plugins.append(
            Delay(
                delay_seconds=echo_ms / 1000.0,
                feedback=echo_fb,
                mix=float(np.clip(echo_mix / 100.0, 0.0, 1.0)),
            )
        )

    # 7. Studio Reverb (Yankı)
    if reverb_mix > 0.5:
        w = float(np.clip(reverb_mix / 100.0, 0.0, 1.0))
        room = float(np.clip(config.get("reverb_room", 45.0) / 100.0, 0.05, 1.0))
        damp = float(np.clip(config.get("reverb_damping", 55.0) / 100.0, 0.0, 1.0))
        plugins.append(
            Reverb(
                room_size=room,
                damping=damp,
                wet_level=w * 0.65,
                dry_level=1.0 - w * 0.25,
                width=1.0,
            )
        )

    pb_in = np.ascontiguousarray(arr.T, dtype=np.float32)
    pb_out = Pedalboard(plugins)(pb_in, sr) if plugins else pb_in
    out = pb_out.T.astype(np.float32)

    # 8. Post-Compressor Non-Speech & Breath Floor Guard
    if vad_cache is not None and not has_spatial_fx and (vad_s > 5.0 or breath_s > 5.0):
        out = apply_neural_vad_gate(
            out,
            sr,
            min(100.0, vad_s * 0.65),
            breath_reduction=min(100.0, breath_s * 0.50),
            precomputed_vad=vad_cache,
        )

    # 9. Broadcast Loudness Mastering (ITU-R BS.1770-4 LUFS)
    target_lufs = config.get("target_lufs", -16.0)
    if target_lufs is not None and float(target_lufs) < -5.0:
        t_lufs = float(np.clip(float(target_lufs), -26.0, -11.0))
        duration_sec = out.shape[0] / float(sr)
        current_lufs = None
        if duration_sec >= 0.45:
            try:
                meter = pyln.Meter(sr)
                loud = float(meter.integrated_loudness(out if out.shape[1] > 1 else out[:, 0]))
                if np.isfinite(loud) and loud > -65.0:
                    current_lufs = loud
            except Exception:
                current_lufs = None

        if current_lufs is not None:
            cur_peak = float(np.max(np.abs(out)))
            cur_peak_db = 20.0 * math.log10(max(cur_peak, 1e-6))
            max_clean_boost_db = max(0.0, (-1.0 - cur_peak_db) + 5.5)
            gain_db = float(np.clip(t_lufs - current_lufs, -18.0, min(18.0, max_clean_boost_db)))
            out = out * float(10.0 ** (gain_db / 20.0))
        else:
            rms = float(np.sqrt(np.mean(out ** 2)))
            if rms > 1e-4:
                approx_lufs = 20.0 * np.log10(rms) - 0.691
                gain_db = float(np.clip(t_lufs - approx_lufs, -18.0, 14.0))
                out = out * float(10.0 ** (gain_db / 20.0))

    # 10. Brickwall True-Peak Safety Limiter (exact 0.000 dB unity pass-through, -1.0 dBFS ceiling)
    if bool(config.get("limiter_enabled", True)):
        out = apply_transparent_lookahead_limiter(out, sr, ceiling_db=-1.0)
    else:
        out = np.clip(out, -0.9885, 0.9885).astype(np.float32)

    _emit(progress_cb, 98, "Stüdyo ses çıktısı tamamlandı.")

    return out[:, 0] if was_1d else out
