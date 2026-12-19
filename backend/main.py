from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from .engine.analyzer import analyze_audio_metrics, compute_waveform_peaks, render_spectrogram_png
from .engine.cleaner import (
    TARGET_SR,
    build_neural_stem,
    clean_voice_pipeline,
    finish_cleaning_from_stem,
    resample_audio,
)
from .engine.editor import (
    apply_fade,
    apply_silence_trim_plan,
    compute_silence_trim_plan,
    delete_selection,
    silence_selection,
    splice_region_audio,
    trim_to_selection,
)
from .engine.effects import apply_effects_and_mastering
from .engine.presets import DEFAULT_CONFIG, PRESETS, get_neural_stem_key, merge_config
from .engine.video_tools import export_audio_or_video, load_any_media, reserve_batch_path

APP_ROOT = Path(__file__).resolve().parents[1]
USER_DATA_DIR = APP_ROOT / "checkpoints"
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
USER_PRESETS_FILE = USER_DATA_DIR / "user_presets.json"

WORK_ROOT = Path(tempfile.gettempdir()) / "carbon_audio_studio_local_sessions"
WORK_ROOT.mkdir(parents=True, exist_ok=True)

MAX_UNDO_BYTES = 512 * 1024 * 1024  # Cap per-session Undo RAM at 512 MB


def _cleanup_stale_temp_sessions(max_age_hours: float = 18.0) -> None:
    cutoff = time.time() - (max_age_hours * 3600.0)
    try:
        for entry in WORK_ROOT.iterdir():
            if (len(entry.name) == 12 and all(c in "0123456789abcdef" for c in entry.name)
                    and entry.is_dir() and not entry.is_symlink() and not entry.is_junction()
                    and entry.stat().st_mtime < cutoff):
                shutil.rmtree(entry, ignore_errors=True)
    except Exception:
        pass


_cleanup_stale_temp_sessions()

app = FastAPI(title="Carbon Audio Studio Engine", version="1.0.0")
_session_key = os.environ.pop("CARBON_SESSION_KEY", "").encode()


@app.middleware("http")
async def require_desktop_session(request: Request, call_next):
    supplied = request.headers.get("X-Carbon-Session", "").encode()
    if not _session_key or not secrets.compare_digest(supplied, _session_key):
        return JSONResponse({"detail": "Oturum doğrulanamadı."}, status_code=403)
    return await call_next(request)


# Electron loads a bundled file. Preflights never access the file APIs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null", "file://"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Carbon-Session"],
)


def _load_custom_presets() -> List[Dict[str, Any]]:
    if not USER_PRESETS_FILE.exists():
        return []
    try:
        raw = json.loads(USER_PRESETS_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return raw
    except Exception:
        pass
    return []


def _save_custom_presets(items: List[Dict[str, Any]]) -> None:
    USER_PRESETS_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class AudioSnapshot:
    original: np.ndarray
    processed: Optional[np.ndarray]
    sr: int
    label: str
    timeline_modified: bool

    @property
    def nbytes(self) -> int:
        return int(self.original.nbytes + (self.processed.nbytes if self.processed is not None else 0))


@dataclass
class StudioSession:
    session_id: str
    filename: str
    session_dir: Path
    sr: int = TARGET_SR
    has_video: bool = False
    timeline_modified: bool = False
    source_media_path: Optional[Path] = None
    original_audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    processed_audio: Optional[np.ndarray] = None
    last_config: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_CONFIG))
    revision: int = 1
    undo_stack: List[AudioSnapshot] = field(default_factory=list)
    redo_stack: List[AudioSnapshot] = field(default_factory=list)
    orig_wav_cache: Optional[Path] = None
    proc_wav_cache: Optional[Path] = None
    orig_spec_cache: Optional[bytes] = None
    proc_spec_cache: Optional[bytes] = None
    # Reuse the neural stem when only post-processing controls change.
    cached_stem_key: Optional[tuple] = None
    cached_neural_stem: Optional[np.ndarray] = None
    cached_vad_data: Optional[Tuple[np.ndarray, float]] = None
    cached_dual_mono: bool = False

    def clear_stem_cache(self) -> None:
        self.cached_stem_key = None
        self.cached_neural_stem = None
        self.cached_vad_data = None

    def invalidate_caches(self) -> None:
        self.revision += 1
        self.orig_spec_cache = None
        self.proc_spec_cache = None
        orig_path = self.session_dir / f"orig_r{self.revision}.wav"
        sf.write(str(orig_path), self.original_audio, self.sr, format="WAV", subtype="PCM_24")
        if self.orig_wav_cache and self.orig_wav_cache.exists() and self.orig_wav_cache != orig_path:
            try:
                self.orig_wav_cache.unlink()
            except OSError:
                pass
        self.orig_wav_cache = orig_path

        if self.processed_audio is not None:
            proc_path = self.session_dir / f"proc_r{self.revision}.wav"
            sf.write(str(proc_path), self.processed_audio, self.sr, format="WAV", subtype="PCM_24")
            if self.proc_wav_cache and self.proc_wav_cache.exists() and self.proc_wav_cache != proc_path:
                try:
                    self.proc_wav_cache.unlink()
                except OSError:
                    pass
            self.proc_wav_cache = proc_path
        else:
            self.proc_wav_cache = None

    def push_undo(self, label: str) -> None:
        snap = AudioSnapshot(
            original=self.original_audio.copy(),
            processed=self.processed_audio.copy() if self.processed_audio is not None else None,
            sr=self.sr,
            label=label,
            timeline_modified=self.timeline_modified,
        )
        self.undo_stack.append(snap)
        while len(self.undo_stack) > 15 or (
            len(self.undo_stack) > 2 and sum(s.nbytes for s in self.undo_stack) > MAX_UNDO_BYTES
        ):
            self.undo_stack.pop(0)
        self.redo_stack.clear()


SESSIONS: Dict[str, StudioSession] = {}
PROCESS_JOBS: Dict[str, Dict[str, Any]] = {}
BATCH_JOBS: Dict[str, Dict[str, Any]] = {}


def serialize_session(
    sess: StudioSession,
    elapsed_ms: Optional[int] = None,
    note: Optional[str] = None,
    cache_hit: bool = False,
) -> Dict[str, Any]:
    orig_metrics = analyze_audio_metrics(sess.original_audio, sess.sr)
    orig_peaks = compute_waveform_peaks(sess.original_audio, num_buckets=2200)

    proc_metrics = None
    proc_peaks = None
    if sess.processed_audio is not None:
        proc_metrics = analyze_audio_metrics(sess.processed_audio, sess.sr)
        proc_peaks = compute_waveform_peaks(sess.processed_audio, num_buckets=2200)

    return {
        "session_id": sess.session_id,
        "filename": sess.filename,
        "has_video": sess.has_video,
        "can_export_video": bool(sess.has_video and sess.source_media_path and not sess.timeline_modified),
        "timeline_modified": sess.timeline_modified,
        "has_processed": sess.processed_audio is not None,
        "revision": sess.revision,
        "can_undo": len(sess.undo_stack) > 0,
        "can_redo": len(sess.redo_stack) > 0,
        "config": sess.last_config,
        "cache_hit": cache_hit,
        "original": {
            "metrics": orig_metrics,
            "peaks": orig_peaks,
            "audio_url": f"/api/session/{sess.session_id}/audio/original?r={sess.revision}",
            "spectrogram_url": f"/api/session/{sess.session_id}/spectrogram/original?r={sess.revision}",
        },
        "processed": (
            {
                "metrics": proc_metrics,
                "peaks": proc_peaks,
                "audio_url": f"/api/session/{sess.session_id}/audio/processed?r={sess.revision}",
                "spectrogram_url": f"/api/session/{sess.session_id}/spectrogram/processed?r={sess.revision}",
            }
            if sess.processed_audio is not None
            else None
        ),
        "elapsed_ms": elapsed_ms,
        "note": note,
    }


def _create_session_from_file(src_path: Path, display_name: str) -> StudioSession:
    sid = uuid.uuid4().hex[:12]
    sdir = WORK_ROOT / sid
    sdir.mkdir(parents=True, exist_ok=True)

    kept_source = sdir / f"source{src_path.suffix.lower() or '.wav'}"
    shutil.copy2(src_path, kept_source)

    audio, sr, has_video = load_any_media(kept_source, target_sr=TARGET_SR)
    audio_48k = resample_audio(audio, sr, TARGET_SR)

    sess = StudioSession(
        session_id=sid,
        filename=display_name,
        session_dir=sdir,
        sr=TARGET_SR,
        has_video=has_video,
        source_media_path=kept_source,
        original_audio=audio_48k,
    )
    sess.invalidate_caches()
    SESSIONS[sid] = sess
    return sess


def _execute_session_processing(
    sess: StudioSession,
    cfg: Dict[str, Any],
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    progress_cb=None,
) -> Tuple[int, bool, Optional[str]]:
    """
    Runs either full-track processing (with 2-Tier Neural Stem Cache!) or region-specific
    spliced processing (`[start_sec, end_sec]`) with Undo support!
    Returns `(elapsed_ms, cache_hit, note)`.
    """
    t0 = time.perf_counter()
    n_total = len(sess.original_audio)
    is_region = (
        start_sec is not None
        and end_sec is not None
        and abs(end_sec - start_sec) >= 0.08
        and not (start_sec <= 0.02 and end_sec >= (n_total / float(sess.sr)) - 0.02)
    )

    if is_region:
        sess.push_undo("region_fx")
        s_idx = int(np.clip(round(min(start_sec, end_sec) * sess.sr), 0, n_total))
        e_idx = int(np.clip(round(max(start_sec, end_sec) * sess.sr), 0, n_total))
        # Pad region by 250ms context on each side for neural & filter edge stability, then trim back!
        pad = int(sess.sr * 0.25)
        ctx_s = max(0, s_idx - pad)
        ctx_e = min(n_total, e_idx + pad)
        sub_orig = sess.original_audio[ctx_s:ctx_e]

        cleaned_sub, c_sr = clean_voice_pipeline(sub_orig, sess.sr, cfg, progress_cb=progress_cb)
        mastered_sub = apply_effects_and_mastering(cleaned_sub, c_sr, cfg, progress_cb=progress_cb)

        rel_s = s_idx - ctx_s
        rel_e = rel_s + (e_idx - s_idx)
        exact_sub = mastered_sub[rel_s:rel_e]

        base_target = sess.processed_audio if sess.processed_audio is not None else sess.original_audio
        sess.processed_audio = splice_region_audio(base_target, exact_sub, sess.sr, s_idx, e_idx)
        sess.last_config = cfg
        sess.invalidate_caches()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return elapsed_ms, False, f"Seçili bölgeye ({min(start_sec, end_sec):.2f}s – {max(start_sec, end_sec):.2f}s) efekt/AI uygulandı."

    # Full-track processing with 2-Tier Neural Stem Cache!
    stem_key = get_neural_stem_key(cfg)
    cache_hit = False
    if (
        sess.cached_stem_key == stem_key
        and sess.cached_neural_stem is not None
        and sess.cached_vad_data is not None
    ):
        cache_hit = True
        if progress_cb:
            progress_cb(65, "⚡ AI Önbelleği kullanılıyor — Efekt, EQ ve Nefes ayarları anında işleniyor...")
        neural_stem = sess.cached_neural_stem
        vad_data = sess.cached_vad_data
        dual_mono = sess.cached_dual_mono
    else:
        neural_stem, vad_data, dual_mono = build_neural_stem(
            sess.original_audio,
            sess.sr,
            cfg,
            progress_cb=progress_cb,
        )
        sess.cached_stem_key = stem_key
        sess.cached_neural_stem = neural_stem
        sess.cached_vad_data = vad_data
        sess.cached_dual_mono = dual_mono

    cleaned, c_sr = finish_cleaning_from_stem(
        neural_stem,
        vad_data,
        dual_mono,
        cfg,
        progress_cb=progress_cb,
    )
    mastered = apply_effects_and_mastering(
        cleaned,
        c_sr,
        cfg,
        precomputed_vad=vad_data,
        progress_cb=progress_cb,
    )

    sess.processed_audio = mastered
    sess.last_config = cfg
    if progress_cb:
        progress_cb(99, "Dalga formu ve spektrogram güncelleniyor...")
    sess.invalidate_caches()
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    note = (
        f"⚡ AI önbelleğinden anında güncellendi ({elapsed_ms / 1000:.2f} sn)!"
        if cache_hit
        else None
    )
    return elapsed_ms, cache_hit, note


class LoadPathRequest(BaseModel):
    file_path: str


class ProcessRequest(BaseModel):
    config: Dict[str, Any]
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


class CustomPresetRequest(BaseModel):
    name: str
    description: str = "Kullanıcı özel ses temizleme ve stüdyo efekt profili."
    config: Dict[str, Any]


class EditRequest(BaseModel):
    action: str
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    max_pause_sec: float = 0.50
    keep_pause_sec: float = 0.24


class ExportPathRequest(BaseModel):
    dest_path: str
    format: str = "wav"
    use_processed: bool = True


class BatchRequest(BaseModel):
    file_paths: List[str]
    output_dir: str
    output_format: str = "wav"
    config: Dict[str, Any]


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "Carbon Audio Studio 48 kHz",
        "sample_rate": TARGET_SR,
    }


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    custom = _load_custom_presets()
    return {
        "presets": PRESETS + custom,
        "default_config": DEFAULT_CONFIG,
    }


@app.post("/api/presets/custom")
def save_custom_preset(req: CustomPresetRequest) -> Dict[str, Any]:
    clean_name = req.name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Profil adı boş olamaz.")

    custom = _load_custom_presets()
    pid = "custom_" + uuid.uuid4().hex[:8]
    cfg = merge_config(req.config)
    cfg["preset_id"] = pid

    new_item = {
        "id": pid,
        "name": clean_name,
        "badge": "ÖZEL",
        "icon": "sliders",
        "is_custom": True,
        "description": req.description.strip() or "Kayıtlı özel stüdyo profiliniz.",
        "config": cfg,
    }
    custom.append(new_item)
    _save_custom_presets(custom)
    return {"preset": new_item, "presets": PRESETS + custom}


@app.delete("/api/presets/custom/{preset_id}")
def delete_custom_preset(preset_id: str) -> Dict[str, Any]:
    custom = [p for p in _load_custom_presets() if p.get("id") != preset_id]
    _save_custom_presets(custom)
    return {"presets": PRESETS + custom}


@app.post("/api/session/upload")
async def upload_media(file: UploadFile = File(...)) -> Dict[str, Any]:
    suffix = Path(file.filename or "kayit.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)
    try:
        sess = _create_session_from_file(tmp_path, file.filename or "Mikrofon_Kaydi.wav")
        return serialize_session(sess)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


@app.post("/api/session/load-path")
def load_from_local_path(req: LoadPathRequest) -> Dict[str, Any]:
    p = Path(req.file_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {req.file_path}")
    try:
        sess = _create_session_from_file(p, p.name)
        return serialize_session(sess)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/session/demo")
def generate_noisy_demo_session() -> Dict[str, Any]:
    """
    Generates a real spoken voice test recording (using Windows offline SAPI5 SpeechSynthesizer
    with formant-voice fallback) mixed with heavy 50 Hz electrical hum, broadband condenser hiss,
    sharp crackles, and keyboard clacks in pauses.
    """
    sr = TARGET_SR
    voice: Optional[np.ndarray] = None

    with tempfile.TemporaryDirectory(prefix="carbon_demo_") as td:
        tts_wav = Path(td) / "tts.wav"
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$tr = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'tr*' } | Select-Object -First 1; "
            "if ($tr) { $s.SelectVoice($tr.VoiceInfo.Name); "
            "$txt = 'Merhaba. Bu kayıt, Carbon Audio Studio yapay zeka ses temizleme motorunu test etmek için oluşturulmuştur. Dip sesini ve cızırtıyı işlem öncesinde ve sonrasında dinleyin.' } "
            "else { $txt = 'Hello. This recording tests the Carbon Audio Studio local artificial intelligence noise and crackle removal engine.' }; "
            f"$s.SetOutputToWaveFile('{str(tts_wav)}'); $s.Speak($txt); $s.Dispose()"
        )
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                timeout=12,
                creationflags=creationflags,
            )
            if tts_wav.exists() and tts_wav.stat().st_size > 2000:
                raw_v, raw_sr = sf.read(str(tts_wav), dtype="float32")
                if raw_v.ndim > 1:
                    raw_v = np.mean(raw_v, axis=1)
                voice_48 = resample_audio(raw_v, int(raw_sr), sr)
                # Insert a realistic 0.7s pause in the middle for keyboard-click isolation demo
                mid = len(voice_48) // 2
                voice = np.concatenate(
                    [
                        np.zeros(int(sr * 0.45), dtype=np.float32),
                        voice_48[:mid],
                        np.zeros(int(sr * 0.75), dtype=np.float32),
                        voice_48[mid:],
                        np.zeros(int(sr * 0.50), dtype=np.float32),
                    ]
                )
                pk = float(np.max(np.abs(voice)))
                if pk > 1e-4:
                    voice = (voice / pk) * 0.52
        except Exception:
            voice = None

    if voice is None:
        dur = 6.5
        t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        phrases = [(0.55, 2.65, 128.0), (3.45, 5.85, 122.0)]
        voice = np.zeros_like(t)
        for s_t, e_t, f0 in phrases:
            mask = (t >= s_t) & (t <= e_t)
            lt = t[mask] - s_t
            pitch = f0 * (1.0 + 0.06 * np.sin(2 * np.pi * 2.3 * lt))
            phase = np.cumsum(pitch / sr) * 2 * np.pi
            sig = np.zeros_like(lt)
            for h in range(1, 22):
                formant = np.exp(-((h * f0 - 550.0) ** 2) / (2 * 380.0 ** 2)) + 0.45 * np.exp(
                    -((h * f0 - 2200.0) ** 2) / (2 * 600.0 ** 2)
                )
                sig += (0.45 / (h ** 0.75)) * (0.35 + formant) * np.sin(h * phase)
            voice[mask] = sig * (0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * lt) ** 2) * 0.36

    t = np.arange(len(voice), dtype=np.float32) / float(sr)
    rng = np.random.default_rng(42)
    hiss = rng.normal(0, 0.018, size=len(voice)).astype(np.float32)
    hum = (0.020 * np.sin(2 * np.pi * 50.0 * t) + 0.010 * np.sin(2 * np.pi * 100.0 * t)).astype(np.float32)
    noisy = voice + hiss + hum

    # Add 36 sharp electrical crackles
    for idx in rng.choice(max(20, len(noisy) - 10), size=36, replace=False):
        noisy[idx : idx + 2] += rng.choice([-0.40, 0.40])

    # Add mechanical keyboard clacks in leading, middle, and trailing pauses
    dur_s = len(noisy) / float(sr)
    for click_t in (0.18, dur_s * 0.50, dur_s * 0.52, max(0.3, dur_s - 0.28)):
        c_i = int(click_t * sr)
        burst_len = int(0.020 * sr)
        if c_i + burst_len < len(noisy):
            burst = rng.normal(0, 0.18, size=burst_len) * np.exp(-np.linspace(0, 5.5, burst_len))
            noisy[c_i : c_i + burst_len] += burst.astype(np.float32)

    noisy = np.clip(noisy, -0.95, 0.95)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp_path = Path(tmp.name)
    sf.write(str(tmp_path), noisy, sr, subtype="PCM_24")
    try:
        sess = _create_session_from_file(tmp_path, "Ornek_Dip_Sesli_Ve_Cizirtili_Kayit.wav")
        return serialize_session(sess, note="Dip ses, 50 Hz uğultu, klavye tıkırtısı ve cızırtı içeren örnek konuşma yüklendi.")
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/session/{session_id}/process")
def process_session_audio(session_id: str, req: ProcessRequest) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    cfg = merge_config(req.config)
    elapsed_ms, cache_hit, note = _execute_session_processing(
        sess,
        cfg,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
    )
    return serialize_session(sess, elapsed_ms=elapsed_ms, note=note, cache_hit=cache_hit)


@app.post("/api/session/{session_id}/process-async")
def process_session_audio_async(session_id: str, req: ProcessRequest) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    job_id = uuid.uuid4().hex[:10]
    cfg = merge_config(req.config)
    PROCESS_JOBS[job_id] = {
        "job_id": job_id,
        "session_id": session_id,
        "status": "running",
        "progress_pct": 2,
        "stage_text": "Yapay zeka ses işleme hattı başlatılıyor...",
        "cache_hit": False,
        "result": None,
        "error": None,
    }

    def _worker() -> None:
        job = PROCESS_JOBS[job_id]

        def _on_prog(pct: int, text: str) -> None:
            job["progress_pct"] = pct
            job["stage_text"] = text

        try:
            elapsed_ms, cache_hit, note = _execute_session_processing(
                sess,
                cfg,
                start_sec=req.start_sec,
                end_sec=req.end_sec,
                progress_cb=_on_prog,
            )
            job["cache_hit"] = cache_hit
            job["progress_pct"] = 100
            job["stage_text"] = "Tamamlandı!"
            job["result"] = serialize_session(sess, elapsed_ms=elapsed_ms, note=note, cache_hit=cache_hit)
            job["status"] = "done"
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/process-job/{job_id}")
def get_process_job_status(job_id: str) -> Dict[str, Any]:
    job = PROCESS_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="İşlem kaydı bulunamadı.")
    return job


@app.post("/api/session/{session_id}/edit")
def edit_session_audio(session_id: str, req: EditRequest) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    act = req.action.lower()
    note = None

    if act == "undo":
        if not sess.undo_stack:
            return serialize_session(sess, note="Geri alınacak işlem yok.")
        sess.redo_stack.append(
            AudioSnapshot(
                original=sess.original_audio.copy(),
                processed=sess.processed_audio.copy() if sess.processed_audio is not None else None,
                sr=sess.sr,
                label="redo",
                timeline_modified=sess.timeline_modified,
            )
        )
        snap = sess.undo_stack.pop()
        sess.timeline_modified = snap.timeline_modified
        sess.original_audio = snap.original
        sess.processed_audio = snap.processed
        sess.sr = snap.sr
        sess.clear_stem_cache()
        sess.invalidate_caches()
        return serialize_session(sess, note="Son düzenleme geri alındı.")

    if act == "redo":
        if not sess.redo_stack:
            return serialize_session(sess, note="İleri alınacak işlem yok.")
        sess.undo_stack.append(
            AudioSnapshot(
                original=sess.original_audio.copy(),
                processed=sess.processed_audio.copy() if sess.processed_audio is not None else None,
                sr=sess.sr,
                label="undo",
                timeline_modified=sess.timeline_modified,
            )
        )
        snap = sess.redo_stack.pop()
        sess.timeline_modified = snap.timeline_modified
        sess.original_audio = snap.original
        sess.processed_audio = snap.processed
        sess.sr = snap.sr
        sess.clear_stem_cache()
        sess.invalidate_caches()
        return serialize_session(sess, note="Düzenleme yeniden uygulandı.")

    sess.push_undo(act)

    if act == "delete":
        if req.start_sec is None or req.end_sec is None:
            raise HTTPException(status_code=400, detail="Seçili aralık gerekli.")
        sess.original_audio = delete_selection(sess.original_audio, sess.sr, req.start_sec, req.end_sec)
        if sess.processed_audio is not None:
            sess.processed_audio = delete_selection(sess.processed_audio, sess.sr, req.start_sec, req.end_sec)
        sess.timeline_modified = True
        sess.clear_stem_cache()
        note = "Seçili bölüm pürüzsüz geçişle kesildi."

    elif act == "trim":
        if req.start_sec is None or req.end_sec is None:
            raise HTTPException(status_code=400, detail="Seçili aralık gerekli.")
        sess.original_audio = trim_to_selection(sess.original_audio, sess.sr, req.start_sec, req.end_sec)
        if sess.processed_audio is not None:
            sess.processed_audio = trim_to_selection(sess.processed_audio, sess.sr, req.start_sec, req.end_sec)
        sess.timeline_modified = True
        sess.clear_stem_cache()
        note = "Ses yalnızca seçili aralığa kırpıldı."

    elif act == "silence":
        if req.start_sec is None or req.end_sec is None:
            raise HTTPException(status_code=400, detail="Seçili aralık gerekli.")
        sess.original_audio = silence_selection(sess.original_audio, sess.sr, req.start_sec, req.end_sec)
        if sess.processed_audio is not None:
            sess.processed_audio = silence_selection(sess.processed_audio, sess.sr, req.start_sec, req.end_sec)
        sess.clear_stem_cache()
        note = "Seçili aralık tamamen susturuldu."

    elif act in ("fade_in", "fade_out"):
        sess.original_audio = apply_fade(sess.original_audio, sess.sr, act, req.start_sec, req.end_sec)
        if sess.processed_audio is not None:
            sess.processed_audio = apply_fade(sess.processed_audio, sess.sr, act, req.start_sec, req.end_sec)
        sess.clear_stem_cache()
        note = "Fade In uygulandı." if act == "fade_in" else "Fade Out uygulandı."

    elif act == "auto_silence":
        # Compute speech keep-plan ONCE (reusing cached VAD if available!) and splice BOTH tracks in <0.1s!
        orig_dur = len(sess.original_audio) / float(sess.sr)
        ref_track = sess.processed_audio if sess.processed_audio is not None else sess.original_audio
        plan = compute_silence_trim_plan(
            ref_track,
            sess.sr,
            max_pause_sec=req.max_pause_sec,
            keep_pause_sec=req.keep_pause_sec,
            precomputed_vad=sess.cached_vad_data,
        )
        sess.original_audio = apply_silence_trim_plan(sess.original_audio, sess.sr, plan)
        if sess.processed_audio is not None:
            sess.processed_audio = apply_silence_trim_plan(sess.processed_audio, sess.sr, plan)
        removed_sec = max(0.0, orig_dur - (len(sess.original_audio) / float(sess.sr)))
        if removed_sec > 0.01:
            sess.timeline_modified = True
        sess.clear_stem_cache()
        note = f"Uzun sessizlikler anında kısaltıldı ({removed_sec:.2f} sn kazanıldı)."

    else:
        raise HTTPException(status_code=400, detail=f"Bilinmeyen düzenleme işlemi: {act}")

    sess.invalidate_caches()
    return serialize_session(sess, note=note)


@app.get("/api/session/{session_id}/audio/{kind}")
def stream_session_audio(session_id: str, kind: str) -> FileResponse:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")
    if kind == "processed":
        if not sess.proc_wav_cache or not sess.proc_wav_cache.exists():
            raise HTTPException(status_code=404, detail="İşlenmiş ses henüz hazır değil.")
        return FileResponse(str(sess.proc_wav_cache), media_type="audio/wav")
    if not sess.orig_wav_cache or not sess.orig_wav_cache.exists():
        raise HTTPException(status_code=404, detail="Orijinal ses bulunamadı.")
    return FileResponse(str(sess.orig_wav_cache), media_type="audio/wav")


@app.get("/api/session/{session_id}/spectrogram/{kind}")
def get_session_spectrogram(session_id: str, kind: str) -> Response:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    if kind == "processed":
        if sess.processed_audio is None:
            raise HTTPException(status_code=404, detail="İşlenmiş ses yok.")
        if sess.proc_spec_cache is None:
            sess.proc_spec_cache = render_spectrogram_png(sess.processed_audio, sess.sr)
        return Response(content=sess.proc_spec_cache, media_type="image/png")

    if sess.orig_spec_cache is None:
        sess.orig_spec_cache = render_spectrogram_png(sess.original_audio, sess.sr)
    return Response(content=sess.orig_spec_cache, media_type="image/png")


@app.post("/api/session/{session_id}/export-path")
def export_to_local_path(session_id: str, req: ExportPathRequest) -> Dict[str, Any]:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    target_audio = (
        sess.processed_audio
        if (req.use_processed and sess.processed_audio is not None)
        else sess.original_audio
    )
    src_vid = sess.source_media_path if (sess.has_video and not sess.timeline_modified) else None

    try:
        out_path = export_audio_or_video(
            target_audio,
            sess.sr,
            req.dest_path,
            fmt=req.format,
            source_video_path=src_vid,
        )
        return {"status": "ok", "saved_path": str(out_path)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/session/{session_id}/download")
def download_exported_file(
    session_id: str,
    fmt: str = "wav",
    use_processed: bool = True,
) -> FileResponse:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Oturum bulunamadı.")

    target_audio = (
        sess.processed_audio
        if (use_processed and sess.processed_audio is not None)
        else sess.original_audio
    )
    stem = Path(sess.filename).stem
    ext = fmt.lower().strip(".")
    out_file = sess.session_dir / f"{stem}_CarbonClean.{ext}"
    src_vid = sess.source_media_path if (sess.has_video and not sess.timeline_modified) else None

    export_audio_or_video(target_audio, sess.sr, out_file, fmt=ext, source_video_path=src_vid)
    return FileResponse(str(out_file), filename=out_file.name)


def _run_batch_worker(job_id: str, req: BatchRequest) -> None:
    job = BATCH_JOBS[job_id]
    cfg = merge_config(req.config)
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, fpath in enumerate(req.file_paths):
        item = job["items"][idx]
        item["status"] = "processing"
        item["progress_pct"] = 2
        job["current_index"] = idx
        t0 = time.perf_counter()

        def _item_prog(pct: int, _msg: str) -> None:
            item["progress_pct"] = pct

        try:
            src = Path(fpath)
            audio, sr, has_video = load_any_media(src, target_sr=TARGET_SR)
            before_m = analyze_audio_metrics(audio, sr)

            stem, vad_data, dual_mono = build_neural_stem(audio, sr, cfg, progress_cb=_item_prog)
            cleaned, c_sr = finish_cleaning_from_stem(stem, vad_data, dual_mono, cfg, progress_cb=_item_prog)
            mastered = apply_effects_and_mastering(
                cleaned,
                c_sr,
                cfg,
                precomputed_vad=vad_data,
                progress_cb=_item_prog,
            )
            after_m = analyze_audio_metrics(mastered, c_sr)

            req_fmt = req.output_format.lower().strip(".")
            actual_fmt = "wav" if (req_fmt == "mp4" and not has_video) else req_fmt

            with reserve_batch_path(out_dir, src.stem, actual_fmt) as dest:
                export_audio_or_video(
                    mastered,
                    c_sr,
                    dest,
                    fmt=actual_fmt,
                    source_video_path=src if has_video else None,
                )

            item["status"] = "done"
            item["progress_pct"] = 100
            item["output_path"] = str(dest)
            item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
            item["noise_before_db"] = before_m["noise_floor_dbfs"]
            item["noise_after_db"] = after_m["noise_floor_dbfs"]
            item["lufs_after"] = after_m["lufs"]
            job["completed"] += 1
        except Exception as exc:
            item["status"] = "error"
            item["error"] = str(exc)
            job["failed"] += 1

    job["status"] = "finished"


@app.post("/api/batch/start")
def start_batch_processing(req: BatchRequest) -> Dict[str, Any]:
    if not req.file_paths:
        raise HTTPException(status_code=400, detail="En az bir dosya seçilmelidir.")

    job_id = uuid.uuid4().hex[:10]
    items = [
        {
            "file_path": fp,
            "filename": Path(fp).name,
            "status": "pending",
            "progress_pct": 0,
            "output_path": None,
            "elapsed_ms": None,
            "noise_before_db": None,
            "noise_after_db": None,
            "lufs_after": None,
            "error": None,
        }
        for fp in req.file_paths
    ]
    BATCH_JOBS[job_id] = {
        "job_id": job_id,
        "status": "running",
        "total": len(items),
        "completed": 0,
        "failed": 0,
        "current_index": 0,
        "output_dir": req.output_dir,
        "items": items,
    }
    threading.Thread(target=_run_batch_worker, args=(job_id, req), daemon=True).start()
    return BATCH_JOBS[job_id]


@app.get("/api/batch/{job_id}")
def get_batch_status(job_id: str) -> Dict[str, Any]:
    job = BATCH_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Toplu işlem bulunamadı.")
    return job
