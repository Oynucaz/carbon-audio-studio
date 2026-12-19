from __future__ import annotations

import io
from typing import Dict, Any, List

import numpy as np
import pyloudnorm as pyln
from PIL import Image
from scipy import signal


# Adobe Audition-inspired Magma/Inferno + Teal-Gold 256-entry RGB LUT
def _build_audition_lut() -> np.ndarray:
    stops = [
        (0.00, (8, 9, 15)),        # Pitch black silence (#08090f)
        (0.16, (22, 14, 48)),      # Deep violet noise floor
        (0.34, (75, 18, 98)),      # Rich purple
        (0.52, (152, 32, 108)),    # Magenta-crimson
        (0.70, (218, 78, 58)),     # Audition fiery orange-red
        (0.86, (248, 168, 38)),    # Bright amber-gold harmonics
        (1.00, (255, 246, 196)),   # Incandescent white-gold speech formants
    ]
    lut = np.zeros((256, 3), dtype=np.uint8)
    xs = [s[0] * 255.0 for s in stops]
    for ch in range(3):
        ys = [s[1][ch] for s in stops]
        lut[:, ch] = np.clip(np.interp(np.arange(256), xs, ys), 0, 255).astype(np.uint8)
    return lut


AUDITION_LUT = _build_audition_lut()


def compute_waveform_peaks(audio: np.ndarray, num_buckets: int = 2400) -> Dict[str, Any]:
    """
    Computes min/max/rms waveform envelope buckets for smooth 60 FPS high-DPI canvas rendering.
    """
    if len(audio) == 0:
        return {"mins": [], "maxs": [], "rms": []}

    mono = np.mean(audio, axis=1) if audio.ndim > 1 else audio
    n = len(mono)
    buckets = min(num_buckets, max(64, n))
    edges = np.linspace(0, n, buckets + 1, dtype=np.int64)

    mins = np.empty(buckets, dtype=np.float32)
    maxs = np.empty(buckets, dtype=np.float32)
    rms = np.empty(buckets, dtype=np.float32)

    for i in range(buckets):
        s, e = int(edges[i]), int(edges[i + 1])
        if e <= s:
            e = min(n, s + 1)
        seg = mono[s:e]
        mins[i] = float(np.min(seg))
        maxs[i] = float(np.max(seg))
        rms[i] = float(np.sqrt(np.mean(seg ** 2)))

    return {
        "mins": np.round(mins, 4).tolist(),
        "maxs": np.round(maxs, 4).tolist(),
        "rms": np.round(rms, 4).tolist(),
    }


def render_spectrogram_png(
    audio: np.ndarray,
    sr: int,
    width: int = 1400,
    height: int = 320,
) -> bytes:
    """
    Renders an Adobe Audition-style log-frequency / Mel-warped color spectrogram PNG.
    Makes background hiss, 50Hz hum, clicks, and clean pitch-black noise floors visually obvious!
    """
    if len(audio) < 512:
        img = Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8), mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    mono = (np.mean(audio, axis=1) if audio.ndim > 1 else audio).astype(np.float32)

    # Downsample very long files (> 15 min) slightly for instant spectrogram generation while keeping up to 16 kHz view
    max_samples = sr * 900
    if len(mono) > max_samples:
        step = int(np.ceil(len(mono) / max_samples))
        # Use STFT hop adaptation instead of naive decimation to avoid aliasing
        hop = max(256, int(len(mono) / width))
    else:
        hop = max(128, int(len(mono) / width))

    nperseg = 2048 if len(mono) >= 4096 else 512
    noverlap = max(0, nperseg - hop)
    if noverlap >= nperseg:
        noverlap = nperseg // 2

    freqs, _, Zxx = signal.stft(
        mono,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    mag_db = 20.0 * np.log10(np.abs(Zxx) + 1e-7)

    # Non-linear perceptual frequency axis (60 Hz to min(18000 Hz, sr/2)) like Adobe Audition
    f_max = min(18000.0, sr * 0.49)
    # Mel-like perceptual spacing so vocal fundamentals (80-1000Hz) AND sibilance/hiss (4k-16k) are both clear
    mel_min = 2595.0 * np.log10(1.0 + 40.0 / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    target_mels = np.linspace(mel_max, mel_min, height)  # Top row = high freq, bottom = low freq
    target_freqs = 700.0 * (10.0 ** (target_mels / 2595.0) - 1.0)

    freq_idx = np.clip(
        np.searchsorted(freqs, target_freqs),
        0,
        len(freqs) - 1,
    )
    spec_mel = mag_db[freq_idx, :]

    # Dynamic range window: -92 dB (pitch black) to -8 dB (incandescent gold)
    norm = np.clip((spec_mel - (-92.0)) / 84.0, 0.0, 1.0)

    # Resize horizontally to exact target canvas width
    norm_u8 = (norm * 255.0).astype(np.uint8)
    gray_img = Image.fromarray(norm_u8, mode="L").resize((width, height), resample=Image.Resampling.BILINEAR)
    idx_arr = np.asarray(gray_img, dtype=np.uint8)
    rgb_arr = AUDITION_LUT[idx_arr]

    img = Image.fromarray(rgb_arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def analyze_audio_metrics(audio: np.ndarray, sr: int) -> Dict[str, Any]:
    """
    Computes broadcast studio metrics:
    - duration_sec
    - sample_rate
    - channels
    - peak_dbfs
    - lufs (Integrated Loudness)
    - noise_floor_dbfs (10th percentile quiet-frame RMS in dBFS — directly measures dip ses!)
    """
    n = len(audio)
    channels = 1 if audio.ndim == 1 else audio.shape[1]
    duration = float(n / float(sr)) if sr > 0 else 0.0

    if n == 0:
        return {
            "duration_sec": 0.0,
            "sample_rate": sr,
            "channels": channels,
            "peak_dbfs": -100.0,
            "lufs": -70.0,
            "noise_floor_dbfs": -100.0,
        }

    mono = (np.mean(audio, axis=1) if audio.ndim > 1 else audio).astype(np.float32)
    peak = float(np.max(np.abs(audio)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-6)))

    # Noise floor estimation using 30 ms frame RMS (15th percentile quiet frames excluding digital zeros)
    frame_len = max(64, int(sr * 0.03))
    n_frames = n // frame_len
    if n_frames >= 4:
        frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        # Use 15th percentile of frames to measure background noise floor during natural speech pauses
        quiet_rms = float(np.percentile(frame_rms, 15))
        noise_floor_dbfs = float(20.0 * np.log10(max(quiet_rms, 1e-5)))
    else:
        rms = float(np.sqrt(np.mean(mono ** 2)))
        noise_floor_dbfs = float(20.0 * np.log10(max(rms * 0.25, 1e-5)))

    # Integrated LUFS
    lufs = -24.0
    if duration >= 0.45:
        try:
            meter = pyln.Meter(sr)
            val = float(meter.integrated_loudness(audio if audio.ndim > 1 else mono))
            if np.isfinite(val) and val > -70.0:
                lufs = val
            else:
                lufs = -70.0
        except Exception:
            rms = float(np.sqrt(np.mean(mono ** 2)))
            lufs = float(20.0 * np.log10(max(rms, 1e-5)) - 0.691)
    else:
        rms = float(np.sqrt(np.mean(mono ** 2)))
        lufs = float(20.0 * np.log10(max(rms, 1e-5)) - 0.691)

    return {
        "duration_sec": round(duration, 3),
        "sample_rate": int(sr),
        "channels": int(channels),
        "peak_dbfs": round(peak_dbfs, 1),
        "lufs": round(lufs, 1),
        "noise_floor_dbfs": round(noise_floor_dbfs, 1),
    }
