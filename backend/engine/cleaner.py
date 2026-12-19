from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import noisereduce as nr
import numpy as np
import onnxruntime as ort
import sherpa_onnx
from scipy import ndimage, signal

ROOT_DIR = Path(__file__).resolve().parents[2]
SILERO_VAD_PATH = ROOT_DIR / "bin" / "silero_vad.onnx"
DPDFNET8_HR_PATH = ROOT_DIR / "bin" / "dpdfnet8_48khz_hr.onnx"
DPDFNET2_HR_PATH = ROOT_DIR / "bin" / "dpdfnet2_48khz_hr.onnx"

TARGET_SR = 48000
ProgressCallback = Optional[Callable[[int, str], None]]

_vad_session: ort.InferenceSession | None = None
_mossformer_wrapper: Any = None
_dpdf8_pool: List[sherpa_onnx.OfflineSpeechDenoiser] = []
_model_lock = threading.Lock()
_mossformer_infer_lock = threading.Lock()
_POOL_SIZE = 4


def _emit(cb: ProgressCallback, pct: int, msg: str) -> None:
    if cb is not None:
        try:
            cb(int(np.clip(pct, 0, 100)), msg)
        except Exception:
            pass


def get_vad_session() -> ort.InferenceSession | None:
    global _vad_session
    if _vad_session is None and SILERO_VAD_PATH.exists():
        with _model_lock:
            if _vad_session is None:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                _vad_session = ort.InferenceSession(
                    str(SILERO_VAD_PATH),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
    return _vad_session


def get_mossformer2_se_48k() -> Any:
    global _mossformer_wrapper
    weights = ROOT_DIR / "checkpoints" / "MossFormer2_SE_48K"
    if not all((weights / name).is_file() for name in ("last_best_checkpoint", "last_best_checkpoint.pt")):
        return None
    if _mossformer_wrapper is None:
        with _model_lock:
            if _mossformer_wrapper is None:
                prev_cwd = os.getcwd()
                try:
                    import torch
                    torch.set_num_threads(max(4, min(12, (os.cpu_count() or 8) - 2)))
                    os.chdir(str(ROOT_DIR))
                    from clearvoice import ClearVoice

                    cv = ClearVoice(
                        task="speech_enhancement",
                        model_names=["MossFormer2_SE_48K"],
                    )
                    _mossformer_wrapper = cv.models[0]
                except Exception as exc:
                    print("MossFormer2 load fallback:", exc)
                    _mossformer_wrapper = None
                finally:
                    os.chdir(prev_cwd)
    return _mossformer_wrapper


def get_dpdf_pool() -> List[sherpa_onnx.OfflineSpeechDenoiser]:
    global _dpdf8_pool
    model_path = DPDFNET8_HR_PATH if DPDFNET8_HR_PATH.exists() else DPDFNET2_HR_PATH
    if not model_path.exists():
        return []
    with _model_lock:
        if not _dpdf8_pool:
            for _ in range(_POOL_SIZE):
                cfg = sherpa_onnx.OfflineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        dpdfnet=sherpa_onnx.OfflineSpeechDenoiserDpdfNetModelConfig(
                            model=str(model_path)
                        ),
                        num_threads=3,
                    )
                )
                _dpdf8_pool.append(sherpa_onnx.OfflineSpeechDenoiser(cfg))
        return _dpdf8_pool


def ensure_2d(audio: np.ndarray) -> Tuple[np.ndarray, bool]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, None], True
    return arr, False


def is_dual_mono_voice(arr2d: np.ndarray) -> bool:
    if arr2d.ndim != 2 or arr2d.shape[1] != 2 or len(arr2d) < 1024:
        return False
    step = max(1, len(arr2d) // 200000)
    l_ch = arr2d[::step, 0]
    r_ch = arr2d[::step, 1]
    std_l = float(np.std(l_ch))
    std_r = float(np.std(r_ch))
    if std_l < 1e-5 or std_r < 1e-5:
        return False
    corr = float(np.corrcoef(l_ch, r_ch)[0, 1])
    level_diff_db = abs(20.0 * math.log10((std_l + 1e-8) / (std_r + 1e-8)))
    return corr >= 0.965 and level_diff_db <= 4.5


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    arr2d, was_1d = ensure_2d(audio)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    out = signal.resample_poly(arr2d, up, down, axis=0).astype(np.float32)
    return out[:, 0] if was_1d else out


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    arr2d, was_1d = ensure_2d(audio)
    centered = arr2d - np.mean(arr2d, axis=0, keepdims=True)
    return centered[:, 0] if was_1d else centered


def declick_and_mouth_decrackle(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    """
    Two-tier stereo-linked electrical crackle & 18ms wet mouth/lip-smack eliminator.
    """
    if strength <= 1.0 or len(audio) < 1024:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    norm_s = float(np.clip(strength / 100.0, 0.0, 1.0))
    out = arr2d.copy()

    # Tier A: Sub-millisecond electrical pop/crackle interpolation
    det_d3 = np.max(np.abs(np.diff(out, n=3, axis=0, prepend=out[:2], append=out[-1:])), axis=1)
    sustained_d3 = ndimage.uniform_filter1d(det_d3, size=max(256, int(sr * 0.028)), mode="nearest") + 1e-6
    spike_mult = 15.5 - 6.5 * norm_s
    mask_d3 = (det_d3 > (sustained_d3 * spike_mult)) & (det_d3 > 7e-4)
    if np.any(mask_d3):
        mask_d3 = ndimage.binary_dilation(mask_d3, iterations=2)
        max_elec = max(12, int(sr * 0.00085))
        labeled, n_feat = ndimage.label(mask_d3)
        if n_feat > 0:
            sizes = np.bincount(labeled.ravel())
            valid = np.where((sizes > 0) & (sizes <= max_elec))[0]
            valid = valid[valid != 0]
            if len(valid) > 0:
                rep = np.isin(labeled, valid)
                rep[0] = False
                rep[-1] = False
                good = ~rep
                if np.sum(good) > 32:
                    idx_all = np.arange(out.shape[0], dtype=np.float64)
                    for ch in range(out.shape[1]):
                        out[rep, ch] = np.interp(idx_all[rep], idx_all[good], out[good, ch]).astype(np.float32)

    # Tier B: High-Band (> 2,100 Hz) Mouth & Lip-Smack De-Clicker
    if sr >= 16000:
        sos_hp = signal.butter(4, 2100.0, btype="highpass", fs=sr, output="sos")
        hi_band = signal.sosfiltfilt(sos_hp, out, axis=0).astype(np.float32)
        lo_band = out - hi_band

        sos_vo = signal.butter(3, 1200.0, btype="lowpass", fs=sr, output="sos")
        vo_band = signal.sosfiltfilt(sos_vo, out, axis=0).astype(np.float32)
        vo_rms = np.sqrt(
            ndimage.uniform_filter1d(np.max(vo_band ** 2, axis=1), size=int(sr * 0.012), mode="nearest") + 1e-12
        )
        med_active_vo = float(np.percentile(vo_rms[vo_rms > 1e-4], 70)) if np.any(vo_rms > 1e-4) else 0.05

        fast_win = max(16, int(sr * 0.0008))
        hi_sq = np.max(hi_band ** 2, axis=1)
        e_fast = np.sqrt(ndimage.uniform_filter1d(hi_sq, size=fast_win, mode="nearest") + 1e-12)

        stride = max(1, int(sr * 0.001))
        e_sub = e_fast[::stride]
        med_bins = max(11, int(round(0.048 / 0.001)))
        e_base_sub = ndimage.percentile_filter(e_sub, percentile=50, size=med_bins, mode="nearest")
        e_base = np.interp(
            np.arange(len(e_fast), dtype=np.float64),
            np.arange(len(e_base_sub), dtype=np.float64) * stride,
            e_base_sub,
        ).astype(np.float32) + 1e-6

        click_thresh = 5.0 - 2.2 * norm_s
        cand = (e_fast > (e_base * click_thresh)) & (e_fast > 4.5e-4)
        if np.any(cand):
            cand = ndimage.binary_dilation(cand, iterations=max(1, int(sr * 0.0005)))
            max_inside_vowel = int(sr * 0.0055)
            max_unvoiced_smack = int(sr * 0.0180)

            lbl_m, nf_m = ndimage.label(cand)
            if nf_m > 0:
                sz_m = np.bincount(lbl_m.ravel())
                short_ids = np.where((sz_m > 0) & (sz_m <= max_unvoiced_smack))[0]
                short_ids = short_ids[short_ids != 0]
                valid_ids = []
                for lid in short_ids:
                    if sz_m[lid] <= max_inside_vowel:
                        valid_ids.append(lid)
                    else:
                        mask_l = lbl_m == lid
                        if float(np.mean(vo_rms[mask_l])) < med_active_vo * 0.28:
                            valid_ids.append(lid)

                if valid_ids:
                    mouth_mask = np.isin(lbl_m, valid_ids)
                    clamp_gain = np.where(
                        mouth_mask,
                        np.minimum(1.0, (e_base * 1.10) / (e_fast + 1e-8)),
                        1.0,
                    ).astype(np.float32)
                    clamp_gain = ndimage.uniform_filter1d(clamp_gain, size=max(8, int(sr * 0.0008)), mode="nearest")
                    out = lo_band + hi_band * clamp_gain[:, None]

    return out[:, 0] if was_1d else out


def suppress_mic_thumps_and_plosives(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    if strength <= 1.0 or sr < 16000 or len(audio) < 2048:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    norm = float(np.clip(strength / 100.0, 0.0, 1.0))

    sos_lo = signal.butter(3, 165.0, btype="lowpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [320.0, 3200.0], btype="bandpass", fs=sr, output="sos")

    lo_band = signal.sosfiltfilt(sos_lo, arr2d, axis=0).astype(np.float32)
    hi_rest = arr2d - lo_band
    mid_band = signal.sosfiltfilt(sos_mid, arr2d, axis=0).astype(np.float32)

    win = max(256, int(sr * 0.018))
    lo_env = np.sqrt(ndimage.uniform_filter1d(np.max(lo_band ** 2, axis=1), size=win, mode="nearest") + 1e-12)
    mid_env = np.sqrt(ndimage.uniform_filter1d(np.max(mid_band ** 2, axis=1), size=win, mode="nearest") + 1e-12)

    ratio_thresh = 3.2 - 0.8 * norm
    excess_ratio = np.maximum(1.0, (lo_env / (mid_env + 1e-5)) / ratio_thresh)
    atten_db = -np.minimum(18.0 * norm, 20.0 * np.log10(excess_ratio) * 0.85)
    atten_db = np.where(lo_env > 8e-4, atten_db, 0.0).astype(np.float32)
    atten_db = ndimage.uniform_filter1d(atten_db, size=int(sr * 0.024), mode="nearest")

    lo_gain = (10.0 ** (atten_db / 20.0)).astype(np.float32)[:, None]
    out = hi_rest + lo_band * lo_gain
    return out[:, 0] if was_1d else out


def remove_mains_hum(audio: np.ndarray, sr: int, mode: str) -> np.ndarray:
    if mode not in ("50hz", "60hz", "auto") or len(audio) < sr // 2:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    mono = np.mean(arr2d, axis=1)
    nperseg = min(len(mono), sr * 2)
    freqs, psd = signal.welch(mono, fs=sr, nperseg=nperseg)

    candidates = [50.0, 60.0] if mode == "auto" else ([50.0] if mode == "50hz" else [60.0])
    out = arr2d.copy()
    modified = False

    for base_freq in candidates:
        for harmonic in range(1, 4):
            freq = base_freq * harmonic
            if freq >= sr * 0.45:
                break
            target_band = (freqs >= freq - 1.8) & (freqs <= freq + 1.8)
            flank_band = ((freqs >= freq - 14.0) & (freqs < freq - 3.5)) | (
                (freqs > freq + 3.5) & (freqs <= freq + 14.0)
            )
            if not np.any(target_band) or not np.any(flank_band):
                continue
            peak_pwr = float(np.max(psd[target_band]))
            flank_pwr = float(np.median(psd[flank_band])) + 1e-18
            prominence_db = 10.0 * math.log10(peak_pwr / flank_pwr)

            req_db = 9.0 if harmonic == 1 else 13.5
            if prominence_db >= req_db:
                b, a = signal.iirnotch(freq, 50.0, sr)
                out = signal.filtfilt(b, a, out, axis=0).astype(np.float32)
                modified = True

    return (out[:, 0] if was_1d else out) if modified else audio


def run_mossformer2_48k(
    audio_48k: np.ndarray,
    isolation_strength: float,
    progress_cb: ProgressCallback = None,
    pct_range: Tuple[int, int] = (12, 72),
) -> np.ndarray:
    if isolation_strength <= 0.5 or len(audio_48k) < 480:
        return audio_48k

    _emit(progress_cb, pct_range[0], "MossFormer2 48kHz Studio AI modeli hazırlanıyor...")
    mf = get_mossformer2_se_48k()
    if mf is None:
        return run_bidirectional_dpdfnet_48k(audio_48k, isolation_strength, progress_cb=progress_cb, pct_range=pct_range)

    import torch
    from clearvoice.utils.decode import decode_one_audio_mossformer2_se_48k

    arr2d, was_1d = ensure_2d(audio_48k)
    n_samples, n_ch = arr2d.shape

    chunk_len = TARGET_SR * 18
    overlap = int(TARGET_SR * 0.50)
    step = chunk_len - overlap

    starts = list(range(0, n_samples, step))
    segments: List[Tuple[int, int]] = []
    for s in starts:
        e = min(n_samples, s + chunk_len)
        segments.append((s, e))
        if e >= n_samples:
            break

    total_ops = max(1, len(segments) * n_ch)
    done_ops = 0

    def _enhance_1d(sig_1d: np.ndarray) -> np.ndarray:
        nonlocal done_ops
        total = len(sig_1d)
        enh_pieces: List[np.ndarray] = []
        with _mossformer_infer_lock, torch.no_grad():
            for seg_idx, (s, e) in enumerate(segments):
                piece = sig_1d[s:e]
                peak = float(np.max(np.abs(piece)))
                if peak < 1e-5:
                    enh_pieces.append(np.zeros_like(piece))
                else:
                    norm_piece = (piece / peak) * 0.85
                    min_len = int(TARGET_SR * 0.25)
                    orig_piece_len = len(norm_piece)
                    if orig_piece_len < min_len:
                        norm_piece = np.pad(norm_piece, (0, min_len - orig_piece_len))

                    out_chunk = decode_one_audio_mossformer2_se_48k(
                        mf.model,
                        mf.device,
                        norm_piece[None, :],
                        mf.args,
                    )
                    out_chunk = np.asarray(out_chunk, dtype=np.float32)[:orig_piece_len]
                    if len(out_chunk) < orig_piece_len:
                        out_chunk = np.pad(out_chunk, (0, orig_piece_len - len(out_chunk)))
                    enh_pieces.append(out_chunk * (peak / 0.85))

                done_ops += 1
                cur_pct = pct_range[0] + int((pct_range[1] - pct_range[0]) * (done_ops / total_ops))
                _emit(
                    progress_cb,
                    cur_pct,
                    f"MossFormer2 48kHz AI Konuşma İzolasyonu ({done_ops}/{total_ops} blok)...",
                )

        if len(segments) == 1:
            return enh_pieces[0]

        acc = np.zeros(total, dtype=np.float32)
        weight = np.zeros(total, dtype=np.float32)
        fade_in = np.sin(np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)) ** 2
        fade_out = np.cos(np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)) ** 2

        for idx, ((s, e), piece) in enumerate(zip(segments, enh_pieces)):
            w = np.ones(e - s, dtype=np.float32)
            if idx > 0 and len(w) > overlap:
                w[:overlap] = fade_in
            if idx < len(segments) - 1 and len(w) > overlap:
                w[-overlap:] = fade_out
            acc[s:e] += piece * w
            weight[s:e] += w

        return acc / np.maximum(weight, 1e-6)

    enhanced = np.empty_like(arr2d)
    for ch in range(n_ch):
        enhanced[:, ch] = _enhance_1d(arr2d[:, ch])

    norm = float(np.clip(isolation_strength / 100.0, 0.0, 1.0))
    wet = float(norm ** 0.70)
    mixed = wet * enhanced + (1.0 - wet) * arr2d
    return mixed[:, 0] if was_1d else mixed


def run_bidirectional_dpdfnet_48k(
    audio_48k: np.ndarray,
    isolation_strength: float,
    progress_cb: ProgressCallback = None,
    pct_range: Tuple[int, int] = (72, 82),
) -> np.ndarray:
    if isolation_strength <= 0.5 or len(audio_48k) < 960:
        return audio_48k

    pool_instances = get_dpdf_pool()
    if not pool_instances:
        _emit(progress_cb, pct_range[0], "Yerel model bulunamadı. Yapay zekâ ile izolasyon atlanıyor.")
        return audio_48k

    _emit(progress_cb, pct_range[0], "Çift Yönlü DPDFNet8 48kHz ikinci derin izolasyon katmanı çalışıyor...")
    arr2d, was_1d = ensure_2d(audio_48k)
    n_samples, n_ch = arr2d.shape
    chunk_len = TARGET_SR * 20
    overlap = int(TARGET_SR * 0.40)
    step = chunk_len - overlap
    worker_locks = [(inst, threading.Lock()) for inst in pool_instances]

    def _run_1d_pass(sig_1d: np.ndarray) -> np.ndarray:
        total = len(sig_1d)
        starts = list(range(0, total, step))
        segments: List[Tuple[int, int]] = []
        for s in starts:
            e = min(total, s + chunk_len)
            segments.append((s, e))
            if e >= total:
                break

        def _proc_seg(bounds: Tuple[int, int]) -> np.ndarray:
            s, e = bounds
            piece = sig_1d[s:e]
            chosen_inst, chosen_lock = None, None
            while chosen_inst is None:
                for inst, lk in worker_locks:
                    if lk.acquire(blocking=False):
                        chosen_inst, chosen_lock = inst, lk
                        break
                if chosen_inst is None:
                    chosen_inst, chosen_lock = worker_locks[0]
                    chosen_lock.acquire()
            try:
                enh = np.asarray(chosen_inst(piece, TARGET_SR).samples, dtype=np.float32)
            finally:
                chosen_lock.release()
            need = e - s
            return enh[:need] if len(enh) >= need else np.pad(enh, (0, need - len(enh)))

        with ThreadPoolExecutor(max_workers=min(len(pool_instances), len(segments))) as ex:
            pieces = list(ex.map(_proc_seg, segments))

        if len(segments) == 1:
            return pieces[0]

        acc = np.zeros(total, dtype=np.float32)
        weight = np.zeros(total, dtype=np.float32)
        fi = np.sin(np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)) ** 2
        fo = np.cos(np.linspace(0.0, np.pi / 2.0, overlap, dtype=np.float32)) ** 2
        for idx, ((s, e), pc) in enumerate(zip(segments, pieces)):
            w = np.ones(e - s, dtype=np.float32)
            if idx > 0 and len(w) > overlap:
                w[:overlap] = fi
            if idx < len(segments) - 1 and len(w) > overlap:
                w[-overlap:] = fo
            acc[s:e] += pc * w
            weight[s:e] += w
        return acc / np.maximum(weight, 1e-6)

    enhanced = np.empty_like(arr2d)
    for ch in range(n_ch):
        sig = arr2d[:, ch]
        fwd = _run_1d_pass(sig)
        bwd = _run_1d_pass(sig[::-1].copy())[::-1]
        _, _, Z_f = signal.stft(fwd, fs=TARGET_SR, nperseg=1024, noverlap=768)
        _, _, Z_b = signal.stft(bwd, fs=TARGET_SR, nperseg=1024, noverlap=768)
        _, _, Z_o = signal.stft(sig, fs=TARGET_SR, nperseg=1024, noverlap=768)
        mf_abs, mb_abs = np.abs(Z_f), np.abs(Z_b)
        Z_fused = np.where(
            mb_abs > 1.35 * mf_abs,
            np.maximum(mf_abs, 0.92 * mb_abs) * np.exp(1j * np.angle(Z_o)),
            Z_f,
        )
        _, rec = signal.istft(Z_fused, fs=TARGET_SR, nperseg=1024, noverlap=768)
        rec = rec[:n_samples].astype(np.float32)
        if len(rec) < n_samples:
            rec = np.pad(rec, (0, n_samples - len(rec)))
        enhanced[:, ch] = rec

    _emit(progress_cb, pct_range[1], "Çift AI derin izolasyon katmanı tamamlandı.")
    norm = float(np.clip(isolation_strength / 100.0, 0.0, 1.0))
    wet = float(norm ** 0.8)
    mixed = wet * enhanced + (1.0 - wet) * arr2d
    return mixed[:, 0] if was_1d else mixed


def apply_studio_dereverb(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    """
    Spectral Late-Reverberation & Bedroom Boxiness Dryer (200 Hz - 7,500 Hz).
    Tracks late reverberant energy decay in STFT frequency bins using an asymmetric leaky
    integrator (fast rise lag + 160 ms room RT60 tail estimate) and gently suppresses diffuse
    late room reflections while leaving direct vocal formants 100% crisp and phase-intact!
    """
    if strength <= 1.0 or len(audio) < 4096:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    norm = float(np.clip(strength / 100.0, 0.0, 1.0))
    n_samples = arr2d.shape[0]

    nperseg = 1024  # ~21.3 ms @ 48 kHz
    hop = 256       # ~5.33 ms step
    noverlap = nperseg - hop

    freqs, _, _ = signal.stft(arr2d[:min(n_samples, 2048), 0], fs=sr, nperseg=nperseg, noverlap=noverlap)
    # Apply dereverb primarily where room slap/boxiness lives (180 Hz - 7,800 Hz)
    band_weight = np.clip((freqs - 120.0) / 120.0, 0.0, 1.0) * np.clip((9000.0 - freqs) / 2000.0, 0.15, 1.0)
    band_weight = band_weight[:, None].astype(np.float32)

    delay_frames = 7  # ~37 ms early reflection boundary (preserve natural early vocal body, dry late tail!)
    decay_alpha = 0.86  # ~150 ms room tail time constant
    sub_factor = 0.22 + 0.42 * norm
    min_gain = float(10.0 ** ((-11.0 * norm) / 20.0))

    out = np.empty_like(arr2d)
    for ch in range(arr2d.shape[1]):
        _, _, Z = signal.stft(arr2d[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Z).astype(np.float32)
        n_bins, n_f = mag.shape
        if n_f <= delay_frames + 2:
            out[:, ch] = arr2d[:, ch]
            continue

        # Estimate late reverb tail power recursively across frames (vectorized over frequency bins)
        late_est = np.zeros_like(mag)
        cur_tail = np.zeros(n_bins, dtype=np.float32)
        for t_idx in range(delay_frames, n_f):
            src_mag = mag[:, t_idx - delay_frames] * 0.42
            cur_tail = decay_alpha * cur_tail + (1.0 - decay_alpha) * src_mag
            late_est[:, t_idx] = cur_tail

        raw_gain = 1.0 - sub_factor * band_weight * (late_est / (mag + 1e-7))
        gain = np.clip(raw_gain, min_gain, 1.0).astype(np.float32)
        # Smooth mask slightly in time & frequency to prevent musical artifacts
        gain = ndimage.uniform_filter(gain, size=(3, 3), mode="nearest")

        _, rec = signal.istft(Z * gain, fs=sr, nperseg=nperseg, noverlap=noverlap)
        rec = rec[:n_samples].astype(np.float32)
        if len(rec) < n_samples:
            rec = np.pad(rec, (0, n_samples - len(rec)))
        out[:, ch] = rec

    return out[:, 0] if was_1d else out


def _run_vad_1dir(mono_16k: np.ndarray, sess: ort.InferenceSession | None) -> np.ndarray:
    chunk_size = 512
    context_size = 64
    n_frames = max(1, int(math.ceil(len(mono_16k) / chunk_size)))
    padded = np.pad(mono_16k, (0, n_frames * chunk_size - len(mono_16k)))

    if sess is None or len(mono_16k) < chunk_size:
        rms = np.sqrt(np.mean(padded.reshape(n_frames, chunk_size) ** 2, axis=1))
        med = float(np.percentile(rms, 30)) + 1e-5
        return np.clip((rms - med) / (med * 3.0 + 1e-5), 0.0, 1.0).astype(np.float32)

    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_tensor = np.array(16000, dtype=np.int64)
    context = np.zeros(context_size, dtype=np.float32)
    probs = np.empty(n_frames, dtype=np.float32)

    for i in range(n_frames):
        chunk = padded[i * chunk_size : (i + 1) * chunk_size]
        inp = np.concatenate([context, chunk])[None, :].astype(np.float32)
        out, state = sess.run(None, {"input": inp, "state": state, "sr": sr_tensor})
        probs[i] = float(out.squeeze())
        context = chunk[-context_size:]
    return probs


def compute_vad_probabilities(audio: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    """
    Hangover-Free Bidirectional Silero VAD v6 human speech probabilities (32 ms frames).
    """
    sess = get_vad_session()
    arr2d, _ = ensure_2d(audio)
    mono = np.mean(arr2d, axis=1).astype(np.float32)

    peak = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
    if peak <= 1e-4:
        return np.zeros(max(1, len(mono) // max(1, int(sr * 0.032))), dtype=np.float32), 0.032

    mono_vad = np.clip(mono * min(0.85 / peak, 6.0), -1.0, 1.0)
    mono_16k = resample_audio(mono_vad, sr, 16000)

    p_fwd = _run_vad_1dir(mono_16k, sess)
    p_bwd = _run_vad_1dir(mono_16k[::-1].copy(), sess)[::-1]
    n = min(len(p_fwd), len(p_bwd))
    p_fwd, p_bwd = p_fwd[:n], p_bwd[:n]

    chunk_16k = 512
    padded_16k = np.pad(mono_16k, (0, max(0, n * chunk_16k - len(mono_16k))))[: n * chunk_16k]
    sos_vb = signal.butter(2, [130.0, 5500.0], btype="bandpass", fs=16000, output="sos")
    vb_16k = signal.sosfiltfilt(sos_vb, padded_16k).astype(np.float32)
    frame_rms = np.sqrt(np.mean(vb_16k.reshape(n, chunk_16k) ** 2, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)

    core_mask = np.minimum(p_fwd, p_bwd) >= 0.65
    if np.any(core_mask):
        speech_ref_db = float(np.median(frame_db[core_mask]))
    else:
        speech_ref_db = float(np.percentile(frame_db, 80))

    p_core = np.minimum(p_fwd, p_bwd)
    p_union = np.maximum(p_fwd, p_bwd)

    energy_weight = np.clip((frame_db - (speech_ref_db - 31.0)) / 7.0, 0.0, 1.0).astype(np.float32)
    p_clean = p_core + (p_union - p_core) * energy_weight

    silence_kill = np.clip((frame_db - (speech_ref_db - 38.0)) / 5.0, 0.0, 1.0).astype(np.float32)
    p_final = (p_clean * silence_kill).astype(np.float32)

    return p_final, 0.032


def apply_neural_vad_gate(
    audio: np.ndarray,
    sr: int,
    strength: float,
    breath_reduction: float | None = None,
    precomputed_vad: Tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """
    Connected-Core Hangover-Free Non-Speech & Independent Breath Controller (4 ms sub-frame precision):
    - `strength` (0-100%) controls deep non-speech suppression (swallows, clicks, mic drops, pauses -> up to -76 dB).
    - `breath_reduction` (0-100%) independently controls inhale breath attenuation (0% = preserve natural breaths,
      100% = completely erase breaths!).
    """
    b_red = strength if breath_reduction is None else breath_reduction
    if strength <= 1.0 and b_red <= 1.0:
        return audio
    if len(audio) < int(sr * 0.15):
        return audio

    probs, frame_sec = precomputed_vad if precomputed_vad is not None else compute_vad_probabilities(audio, sr)
    if len(probs) < 3:
        return audio

    norm = float(np.clip(strength / 100.0, 0.0, 1.0))
    b_norm = float(np.clip(b_red / 100.0, 0.0, 1.0))
    island_thresh = 0.44 + 0.12 * max(norm, b_norm)

    cand_speech = probs >= island_thresh
    if not np.any(cand_speech):
        return audio

    labeled, n_islands = ndimage.label(cand_speech)
    verified_speech = np.zeros_like(cand_speech, dtype=bool)
    for isl_id in range(1, n_islands + 1):
        isl_mask = labeled == isl_id
        isl_probs = probs[isl_mask]
        if float(np.max(isl_probs)) >= 0.82 and int(np.sum(isl_probs >= 0.65)) >= 2:
            verified_speech[isl_mask] = True

    if not np.any(verified_speech):
        return audio

    arr2d, was_1d = ensure_2d(audio)
    n_samples = arr2d.shape[0]

    sub_samples = max(32, int(sr * 0.004))
    n_sub = int(math.ceil(n_samples / sub_samples))
    sub_times = (np.arange(n_sub, dtype=np.float64) + 0.5) * (sub_samples / float(sr))
    vad_times = (np.arange(len(probs), dtype=np.float64) + 0.5) * frame_sec

    sub_speech = np.interp(sub_times, vad_times, verified_speech.astype(np.float32)) >= 0.72
    sub_probs = np.interp(sub_times, vad_times, probs.astype(np.float32))

    sub_active = np.zeros(n_sub, dtype=bool)
    sp_idx = np.where(sub_speech)[0]
    for idx in sp_idx:
        sub_active[max(0, idx - 2) : min(n_sub, idx + 12)] = True

    deep_floor_db = -76.0 * norm
    deep_floor_gain = float(10.0 ** (deep_floor_db / 20.0))

    # Independent breath reduction floor: 0% -> 0 dB (natural breath kept), 100% -> -64 dB (completely erased)
    breath_floor_db = -64.0 * (b_norm ** 1.15)
    breath_floor_gain = float(10.0 ** (breath_floor_db / 20.0))

    breath_blend = np.clip((sub_probs - 0.14) / max(0.1, island_thresh - 0.14), 0.0, 1.0)
    non_speech_gain = deep_floor_gain + (breath_floor_gain - deep_floor_gain) * breath_blend

    raw_sub_gain = np.where(sub_active, 1.0, non_speech_gain).astype(np.float32)

    smooth_sub = np.empty_like(raw_sub_gain)
    cur = float(raw_sub_gain[0])
    att_c = 0.68
    rel_c = 0.22
    for i, target in enumerate(raw_sub_gain):
        tv = float(target)
        if tv >= cur:
            cur += att_c * (tv - cur)
        else:
            cur += rel_c * (tv - cur)
        smooth_sub[i] = cur

    sample_times = np.arange(n_samples, dtype=np.float64) / float(sr)
    gain_curve = np.interp(sample_times, sub_times, smooth_sub).astype(np.float32)

    gated = arr2d * gain_curve[:, None]
    return gated[:, 0] if was_1d else gated


def apply_spectral_polish(
    audio: np.ndarray,
    sr: int,
    strength: float,
    vad_data: Tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    if strength <= 1.0 or len(audio) < 8192:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    probs, frame_sec = vad_data if vad_data is not None else compute_vad_probabilities(arr2d, sr)
    frame_samples = max(1, int(round(frame_sec * sr)))
    n_f = min(len(probs), len(arr2d) // frame_samples)
    if n_f < 6:
        return audio

    noise_mask = np.repeat(probs[:n_f] < 0.12, frame_samples)
    if np.sum(noise_mask) < int(sr * 0.20):
        return audio

    mono_noise = np.mean(arr2d[: len(noise_mask)][noise_mask], axis=1)
    noise_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(mono_noise ** 2))) + 1e-8)
    if noise_rms_db < -68.0:
        return audio

    prop = float(np.clip(0.20 + 0.55 * (strength / 100.0), 0.15, 0.78))
    out = np.empty_like(arr2d)
    for ch in range(arr2d.shape[1]):
        ch_noise = arr2d[: len(noise_mask), ch][noise_mask]
        out[:, ch] = nr.reduce_noise(
            y=arr2d[:, ch],
            sr=sr,
            y_noise=ch_noise,
            stationary=True,
            prop_decrease=prop,
            n_fft=2048,
            hop_length=512,
            n_std_thresh_stationary=1.6,
        ).astype(np.float32)

    return out[:, 0] if was_1d else out


def apply_dynamic_deesser(audio: np.ndarray, sr: int, strength: float) -> np.ndarray:
    if strength <= 1.0 or sr < 24000 or len(audio) < 2048:
        return audio

    arr2d, was_1d = ensure_2d(audio)
    norm = float(np.clip(strength / 100.0, 0.0, 1.0))

    low_hz = 5200.0
    high_hz = min(11000.0, sr * 0.44)
    if high_hz <= low_hz + 500.0:
        return audio

    sos_bp = signal.butter(2, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    sib_bands = signal.sosfiltfilt(sos_bp, arr2d, axis=0).astype(np.float32)
    non_sib = arr2d - sib_bands

    mono_sq = np.mean(arr2d ** 2, axis=1)
    broad_rms = np.sqrt(ndimage.uniform_filter1d(mono_sq, size=max(256, int(sr * 0.025)), mode="nearest") + 1e-12)
    active_frames = broad_rms[broad_rms > np.percentile(broad_rms, 45)]
    med_speech_rms = float(np.median(active_frames)) if len(active_frames) > 10 else 0.05
    if med_speech_rms < 1e-4:
        return audio

    sib_sq = np.max(sib_bands ** 2, axis=1)
    sib_env = np.sqrt(ndimage.uniform_filter1d(sib_sq, size=int(sr * 0.022), mode="nearest") + 1e-12)

    sib_thresh = med_speech_rms * (0.60 - 0.28 * norm)
    over_db = 20.0 * np.log10(np.maximum(sib_env, sib_thresh) / max(sib_thresh, 1e-6))
    max_cut_db = 7.8 * norm
    atten_db = -np.minimum(over_db * 0.65, max_cut_db)
    atten_db = ndimage.uniform_filter1d(atten_db, size=int(sr * 0.036), mode="nearest")
    sib_gain = (10.0 ** (atten_db / 20.0)).astype(np.float32)[:, None]

    out = non_sib + sib_bands * sib_gain
    return out[:, 0] if was_1d else out


def build_neural_stem(
    audio: np.ndarray,
    sr: int,
    config: Dict[str, Any],
    progress_cb: ProgressCallback = None,
) -> Tuple[np.ndarray, Tuple[np.ndarray, float], bool]:
    """
    Executes the heavy pre-cleaning + Neural Transformer isolation + Hangover-Free VAD analysis.
    Returned tuple `(neural_stem, vad_data, collapse_dual_mono)` can be cached per session so
    subsequent FX/EQ/Reverb/Breath/DeReverb/VocalRider tweaks complete in ~0.25 seconds!
    """
    _emit(progress_cb, 4, "Ses sinyali 48 kHz stüdyo çözünürlüğüne hazırlanıyor...")
    work = resample_audio(audio, sr, TARGET_SR)
    work = remove_dc_offset(work)

    arr2d, was_1d = ensure_2d(work)
    collapse_dual_mono = (not was_1d) and is_dual_mono_voice(arr2d)
    proc_sig = (0.5 * (arr2d[:, 0] + arr2d[:, 1])).astype(np.float32) if collapse_dual_mono else work

    declick_s = float(config.get("declick_strength", 72.0))
    if declick_s > 0:
        _emit(progress_cb, 8, "Ağız şapırtısı, mikrofon darbesi ve cızırtılar temizleniyor...")
        proc_sig = declick_and_mouth_decrackle(proc_sig, TARGET_SR, declick_s)
        proc_sig = suppress_mic_thumps_and_plosives(proc_sig, TARGET_SR, declick_s)

    dehum_mode = str(config.get("dehum_mode", "50hz"))
    if dehum_mode in ("50hz", "60hz", "auto"):
        proc_sig = remove_mains_hum(proc_sig, TARGET_SR, dehum_mode)

    ai_iso = float(config.get("ai_isolation", 95.0))
    ai_pf = bool(config.get("ai_post_filter", False))
    if ai_iso > 0:
        end_pct = 70 if ai_pf else 78
        proc_sig = run_mossformer2_48k(proc_sig, ai_iso, progress_cb=progress_cb, pct_range=(12, end_pct))
        if ai_pf:
            proc_sig = run_bidirectional_dpdfnet_48k(
                proc_sig,
                min(100.0, ai_iso * 0.85),
                progress_cb=progress_cb,
                pct_range=(70, 80),
            )

    _emit(progress_cb, 82, "Sarkmasız çift yönlü konuşma/nefes haritası çıkarılıyor...")
    vad_data = compute_vad_probabilities(proc_sig, TARGET_SR)
    return proc_sig.astype(np.float32), vad_data, collapse_dual_mono


def finish_cleaning_from_stem(
    neural_stem: np.ndarray,
    vad_data: Tuple[np.ndarray, float],
    collapse_dual_mono: bool,
    config: Dict[str, Any],
    progress_cb: ProgressCallback = None,
) -> Tuple[np.ndarray, int]:
    """
    Fast (< 0.25s) post-neural stage: Studio De-Reverb, Spectral Polish, Decoupled Pause Gate &
    Breath Control, and Broadcast De-Esser.
    """
    proc_sig = neural_stem.copy()

    derev_s = float(config.get("dereverb_strength", 0.0))
    if derev_s > 1.0:
        _emit(progress_cb, 85, "Oda yankısı ve kutu akustiği kurutuluyor (De-Reverb)...")
        proc_sig = apply_studio_dereverb(proc_sig, TARGET_SR, derev_s)

    spec_s = float(config.get("spectral_denoise", 0.0))
    if spec_s > 1.0:
        proc_sig = apply_spectral_polish(proc_sig, TARGET_SR, spec_s, vad_data=vad_data)

    vad_s = float(config.get("vad_gate_strength", 76.0))
    breath_s = float(config.get("breath_reduction", vad_s))
    if vad_s > 1.0 or breath_s > 1.0:
        _emit(progress_cb, 88, "Konuşma dışı sesler ve nefes araları pürüzsüzleştiriliyor...")
        proc_sig = apply_neural_vad_gate(
            proc_sig,
            TARGET_SR,
            vad_s,
            breath_reduction=breath_s,
            precomputed_vad=vad_data,
        )

    deess_s = float(config.get("deesser", 40.0))
    if deess_s > 1.0:
        proc_sig = apply_dynamic_deesser(proc_sig, TARGET_SR, deess_s)

    if collapse_dual_mono:
        proc_sig = np.column_stack([proc_sig, proc_sig]).astype(np.float32)

    return proc_sig.astype(np.float32), TARGET_SR


def clean_voice_pipeline(
    audio: np.ndarray,
    sr: int,
    config: Dict[str, Any],
    progress_cb: ProgressCallback = None,
) -> Tuple[np.ndarray, int]:
    stem, vad_data, dual_mono = build_neural_stem(audio, sr, config, progress_cb=progress_cb)
    return finish_cleaning_from_stem(stem, vad_data, dual_mono, config, progress_cb=progress_cb)
