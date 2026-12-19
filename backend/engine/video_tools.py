from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from itertools import count
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".wmv", ".flv", ".m4v"}
EXPORT_FORMATS = {"wav", "flac", "mp3", "m4a", "mp4", "mkv", "mov"}


@contextmanager
def reserve_batch_path(directory: Path, stem: str, fmt: str):
    """Claim a new output name even if two batches finish at the same time."""
    if fmt not in EXPORT_FORMATS:
        raise ValueError("Desteklenmeyen çıktı biçimi.")
    for n in count(1):
        suffix = "" if n == 1 else f"_{n}"
        target = directory / f"{stem}_Temiz{suffix}.{fmt}"
        try:
            target.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            yield target
        except Exception:
            target.unlink(missing_ok=True)
            raise
        return


def get_ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    # Fallback common WinGet location
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates = list(Path(local_app).glob("Microsoft/WinGet/Packages/*FFmpeg*/**/bin/ffmpeg.exe"))
        if candidates:
            return str(candidates[0])
    return "ffmpeg"


def get_ffprobe_bin() -> str:
    found = shutil.which("ffprobe")
    if found:
        return found
    ff = Path(get_ffmpeg_bin())
    probe = ff.with_name("ffprobe.exe")
    if probe.exists():
        return str(probe)
    return "ffprobe"


def probe_has_video_stream(file_path: str | Path) -> bool:
    p = Path(file_path)
    if p.suffix.lower() in VIDEO_EXTENSIONS:
        return True
    if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}:
        return False

    # For .webm or ambiguous containers, inspect with ffprobe
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(
            [
                get_ffprobe_bin(),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(p),
            ],
            capture_output=True,
            text=True,
            creationflags=creationflags,
            timeout=15,
        )
        return "video" in res.stdout.lower()
    except Exception:
        return False


def load_any_media(file_path: str | Path, target_sr: int = 48000) -> Tuple[np.ndarray, int, bool]:
    """
    Loads any audio (.wav, .mp3, .m4a, .flac, .ogg, .webm) or video (.mp4, .mkv, .mov, .avi)
    into float32 numpy PCM array + sample_rate + has_video flag.
    """
    p = Path(file_path)
    has_video = probe_has_video_stream(p)

    # Fast native path for standard uncompressed/supported audio containers without video
    if not has_video and p.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=False)
            return data, int(sr), False
        except Exception:
            pass

    # Universal FFmpeg decode to 48kHz 32-bit float WAV
    with tempfile.TemporaryDirectory(prefix="carbon_dec_") as tmpdir:
        out_wav = os.path.join(tmpdir, "decoded.wav")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        cmd = [
            get_ffmpeg_bin(),
            "-y",
            "-v",
            "error",
            "-i",
            str(p),
            "-vn",
            "-acodec",
            "pcm_f32le",
            "-ar",
            str(target_sr),
            out_wav,
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            creationflags=creationflags,
            timeout=300,
        )
        if res.returncode != 0 or not os.path.exists(out_wav):
            raise RuntimeError(f"Medya dosyası çözümlenemedi: {res.stderr.strip() or p.name}")

        data, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        return data, int(sr), has_video


def export_audio_or_video(
    audio: np.ndarray,
    sr: int,
    dest_path: str | Path,
    fmt: str = "wav",
    source_video_path: str | Path | None = None,
) -> Path:
    """
    Exports processed studio audio to:
    - wav (24-bit Studio WAV)
    - mp3 (320 kbps High-Bitrate MP3)
    - flac (Lossless 24-bit FLAC)
    - m4a (256 kbps AAC)
    - mp4 (Losslessly copies video stream from source_video_path and embeds cleaned 256kbps AAC audio!)
    """
    dest = Path(dest_path)
    fmt = fmt.lower().strip(".")
    if fmt not in EXPORT_FORMATS:
        raise ValueError("Desteklenmeyen çıktı biçimi.")
    if fmt in ("mp4", "mkv", "mov") and not (source_video_path and Path(source_video_path).is_file()):
        raise ValueError("Video için süresi değişmemiş bir kaynak video gerekli.")
    dest.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "wav":
        sf.write(str(dest), audio, sr, format="WAV", subtype="PCM_24")
        return dest

    if fmt == "flac":
        sf.write(str(dest), audio, sr, format="FLAC", subtype="PCM_24")
        return dest

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with tempfile.TemporaryDirectory(prefix="carbon_exp_") as tmpdir:
        tmp_wav = os.path.join(tmpdir, "master.wav")
        sf.write(tmp_wav, audio, sr, format="WAV", subtype="PCM_24")

        if fmt in ("mp4", "mkv", "mov"):
            cmd = [
                get_ffmpeg_bin(),
                "-y",
                "-v",
                "error",
                "-i",
                str(source_video_path),
                "-i",
                tmp_wav,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-movflags",
                "+faststart",
                str(dest),
            ]
        elif fmt == "mp3":
            cmd = [
                get_ffmpeg_bin(),
                "-y",
                "-v",
                "error",
                "-i",
                tmp_wav,
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(dest),
            ]
        elif fmt == "m4a":
            cmd = [
                get_ffmpeg_bin(),
                "-y",
                "-v",
                "error",
                "-i",
                tmp_wav,
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                str(dest),
            ]
        else:
            raise ValueError("Desteklenmeyen çıktı biçimi.")

        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            creationflags=creationflags,
            timeout=600,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Dışa aktarma hatası: {res.stderr.strip()}")

    return dest
