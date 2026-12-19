from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .cleaner import compute_vad_probabilities, ensure_2d


def _clamp_samples(sr: int, start_sec: float, end_sec: float, n_samples: int) -> Tuple[int, int]:
    s = int(np.clip(round(start_sec * sr), 0, n_samples))
    e = int(np.clip(round(end_sec * sr), 0, n_samples))
    if e < s:
        s, e = e, s
    return s, e


def delete_selection(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    n = arr2d.shape[0]
    s, e = _clamp_samples(sr, start_sec, end_sec, n)
    if e - s <= 0 or (s == 0 and e == n):
        return audio

    xfade = min(int(sr * 0.008), s, n - e)
    if xfade > 4:
        left = arr2d[: s + xfade].copy()
        right = arr2d[e - xfade :].copy()
        t = np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float32)[:, None]
        fade_out = (np.cos(t) ** 2).astype(np.float32)
        fade_in = (np.sin(t) ** 2).astype(np.float32)
        blended = left[-xfade:] * fade_out + right[:xfade] * fade_in
        out = np.vstack([left[:-xfade], blended, right[xfade:]])
    else:
        out = np.vstack([arr2d[:s], arr2d[e:]])

    return out[:, 0] if was_1d else out


def trim_to_selection(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    n = arr2d.shape[0]
    s, e = _clamp_samples(sr, start_sec, end_sec, n)
    if e - s < int(sr * 0.02):
        return audio

    out = arr2d[s:e].copy()
    mf = min(int(sr * 0.005), len(out) // 4)
    if mf > 2:
        ramp = np.linspace(0.0, 1.0, mf, dtype=np.float32)[:, None]
        out[:mf] *= ramp
        out[-mf:] *= ramp[::-1]

    return out[:, 0] if was_1d else out


def silence_selection(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    n = arr2d.shape[0]
    s, e = _clamp_samples(sr, start_sec, end_sec, n)
    if e - s <= 4:
        return audio

    out = arr2d.copy()
    span = e - s
    ramp_len = min(int(sr * 0.010), span // 2)
    env = np.zeros(span, dtype=np.float32)
    if ramp_len > 2:
        t = np.linspace(0.0, np.pi / 2.0, ramp_len, dtype=np.float32)
        env[:ramp_len] = np.cos(t) ** 2
        env[-ramp_len:] = np.sin(t) ** 2
    out[s:e] *= env[:, None]

    return out[:, 0] if was_1d else out


def apply_fade(
    audio: np.ndarray,
    sr: int,
    mode: str,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    n = arr2d.shape[0]
    if n < 16:
        return audio

    if start_sec is not None and end_sec is not None and abs(end_sec - start_sec) >= 0.02:
        s, e = _clamp_samples(sr, start_sec, end_sec, n)
    else:
        default_len = min(int(sr * 1.2), n // 2)
        if mode == "fade_in":
            s, e = 0, default_len
        else:
            s, e = n - default_len, n

    span = e - s
    if span <= 4:
        return audio

    out = arr2d.copy()
    t = np.linspace(0.0, np.pi / 2.0, span, dtype=np.float32)
    curve = (np.sin(t) ** 2) if mode == "fade_in" else (np.cos(t) ** 2)
    out[s:e] *= curve[:, None]

    return out[:, 0] if was_1d else out


def splice_region_audio(
    base_audio: np.ndarray,
    region_audio: np.ndarray,
    sr: int,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """
    Seamlessly splices processed `region_audio` back into `base_audio[start_idx:end_idx]`
    with 22 ms raised-cosine boundary crossfades (handles mono->stereo upgrade cleanly!).
    """
    base2d, base_1d = ensure_2d(base_audio)
    reg2d, _ = ensure_2d(region_audio)

    target_ch = max(base2d.shape[1], reg2d.shape[1])
    if base2d.shape[1] < target_ch:
        base2d = np.repeat(base2d, target_ch, axis=1)
        base_1d = False
    if reg2d.shape[1] < target_ch:
        reg2d = np.repeat(reg2d, target_ch, axis=1)

    span = end_idx - start_idx
    if len(reg2d) > span:
        reg2d = reg2d[:span]
    elif len(reg2d) < span:
        reg2d = np.vstack([reg2d, np.zeros((span - len(reg2d), target_ch), dtype=np.float32)])

    out = base2d.copy()
    xf = min(int(sr * 0.022), span // 3)
    if xf > 4:
        w = np.ones(span, dtype=np.float32)
        t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)
        if start_idx > 0:
            w[:xf] = np.sin(t) ** 2
        if end_idx < len(out):
            w[-xf:] = np.cos(t) ** 2
        w2 = w[:, None]
        out[start_idx:end_idx] = out[start_idx:end_idx] * (1.0 - w2) + reg2d * w2
    else:
        out[start_idx:end_idx] = reg2d

    return out[:, 0] if base_1d else out


def compute_silence_trim_plan(
    ref_audio: np.ndarray,
    sr: int,
    max_pause_sec: float = 0.50,
    keep_pause_sec: float = 0.24,
    precomputed_vad: Optional[Tuple[np.ndarray, float]] = None,
) -> List[List[int]]:
    """
    Computes speech keep-intervals `[[start_sample, end_sample], ...]` ONCE so both
    original and processed tracks can be spliced in < 0.1s with 100% sample lock!
    """
    arr2d, _ = ensure_2d(ref_audio)
    n = arr2d.shape[0]
    if n / float(sr) < 0.8:
        return [[0, n]]

    probs, frame_sec = precomputed_vad if precomputed_vad is not None else compute_vad_probabilities(arr2d, sr)
    is_speech = probs >= 0.42
    if not np.any(is_speech):
        return [[0, n]]

    pre_pad = max(1, int(round(0.08 / frame_sec)))
    post_pad = max(1, int(round(0.14 / frame_sec)))
    n_f = len(is_speech)
    active = np.zeros(n_f, dtype=bool)
    for idx in np.where(is_speech)[0]:
        active[max(0, idx - pre_pad) : min(n_f, idx + post_pad + 1)] = True

    frame_samples = int(round(frame_sec * sr))
    raw_segments: List[List[int]] = []
    in_seg = False
    seg_start = 0
    for i, val in enumerate(active):
        if val and not in_seg:
            in_seg = True
            seg_start = i * frame_samples
        elif not val and in_seg:
            in_seg = False
            raw_segments.append([seg_start, min(n, i * frame_samples)])
    if in_seg:
        raw_segments.append([seg_start, n])

    if not raw_segments:
        return [[0, n]]

    max_gap_samples = int(round(max_pause_sec * sr))
    keep_half_samples = int(round((keep_pause_sec * 0.5) * sr))

    merged: List[List[int]] = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        if seg[0] - prev[1] <= max_gap_samples:
            prev[1] = seg[1]
        else:
            prev[1] = min(n, prev[1] + keep_half_samples)
            seg[0] = max(prev[1], seg[0] - keep_half_samples)
            merged.append(seg)

    merged[0][0] = max(0, merged[0][0] - int(sr * 0.06))
    merged[-1][1] = min(n, merged[-1][1] + int(sr * 0.10))
    return merged


def apply_silence_trim_plan(audio: np.ndarray, sr: int, plan: List[List[int]]) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    n = arr2d.shape[0]
    if len(plan) == 1 and plan[0][0] == 0 and plan[0][1] >= n:
        return audio

    xfade = int(sr * 0.012)
    pieces: List[np.ndarray] = []
    for s, e in plan:
        s_c, e_c = max(0, min(n, s)), max(0, min(n, e))
        chunk = arr2d[s_c:e_c].copy()
        if len(chunk) == 0:
            continue
        if not pieces:
            fi = min(int(sr * 0.006), len(chunk) // 2)
            if fi > 2:
                chunk[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
            pieces.append(chunk)
        else:
            prev_chunk = pieces[-1]
            xf = min(xfade, len(prev_chunk) // 3, len(chunk) // 3)
            if xf > 4:
                t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)[:, None]
                blend = prev_chunk[-xf:] * (np.cos(t) ** 2) + chunk[:xf] * (np.sin(t) ** 2)
                pieces[-1] = prev_chunk[:-xf]
                pieces.append(blend.astype(np.float32))
                pieces.append(chunk[xf:])
            else:
                pieces.append(chunk)

    if not pieces:
        return audio

    last = pieces[-1]
    fo = min(int(sr * 0.010), len(last) // 2)
    if fo > 2:
        last[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    out = np.vstack(pieces).astype(np.float32)
    return out[:, 0] if was_1d else out


def auto_shorten_silences(
    audio: np.ndarray,
    sr: int,
    max_pause_sec: float = 0.50,
    keep_pause_sec: float = 0.24,
) -> Tuple[np.ndarray, float]:
    orig_dur = len(audio) / float(sr)
    plan = compute_silence_trim_plan(audio, sr, max_pause_sec=max_pause_sec, keep_pause_sec=keep_pause_sec)
    out = apply_silence_trim_plan(audio, sr, plan)
    removed_sec = max(0.0, orig_dur - (len(out) / float(sr)))
    return out, round(removed_sec, 2)
