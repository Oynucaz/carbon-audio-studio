"""Exercise the local service with a synthetic recording and an isolated temp area."""

import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler, Request

import numpy as np
import soundfile as sf

from backend.engine.video_tools import export_audio_or_video, reserve_batch_path


class ExportTests(unittest.TestCase):
    def test_duplicate_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            original = directory / "take_Temiz.wav"
            original.write_bytes(b"original")
            with reserve_batch_path(directory, "take", "wav") as first:
                with reserve_batch_path(directory, "take", "wav") as second:
                    self.assertEqual(first.name, "take_Temiz_2.wav")
                    self.assertEqual(second.name, "take_Temiz_3.wav")
            self.assertEqual(original.read_bytes(), b"original")

    def test_missing_video_and_unsupported_format_do_not_create_wavs(self):
        with tempfile.TemporaryDirectory() as folder:
            for fmt in ("mp4", "unknown"):
                dest = Path(folder) / ("take." + fmt)
                with self.assertRaises(ValueError):
                    export_audio_or_video(np.zeros(48000), 48000, dest, fmt=fmt)
                self.assertFalse(dest.exists())


class DesktopAPITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="carbon_checks_")
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.key = secrets.token_hex(32)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        cls.base = f"http://127.0.0.1:{port}/api"
        cls.client = build_opener(ProxyHandler({}))
        cls.server = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
             "--port", str(port), "--log-level", "warning"],
            cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, "CARBON_SESSION_KEY": cls.key, "HF_HUB_OFFLINE": "1",
                 "TMPDIR": temp.name, "TEMP": temp.name, "TMP": temp.name},
        )
        cls.addClassCleanup(cls.stop_server)
        for _ in range(300):
            if cls.server.poll() is not None:
                raise RuntimeError("Backend stopped during startup")
            try:
                with cls.client.open(Request(cls.base + "/health", headers={"X-Carbon-Session": cls.key}), timeout=1) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError):
                time.sleep(0.1)
        raise RuntimeError("Backend startup timed out")

    @classmethod
    def stop_server(cls):
        cls.server.terminate()
        cls.server.wait(timeout=10)

    def post(self, endpoint, data):
        req = Request(self.base + endpoint, data=json.dumps(data).encode(),
                      headers={"X-Carbon-Session": self.key, "Origin": "null", "Content-Type": "application/json"})
        with self.client.open(req, timeout=120) as response:
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], "null")
            return json.load(response)

    def test_missing_or_wrong_session_is_denied(self):
        for headers in ({}, {"X-Carbon-Session": "unrelated"}):
            with self.assertRaises(HTTPError) as error:
                self.client.open(Request(self.base + "/presets", headers=headers), timeout=3)
            self.assertEqual(error.exception.code, 403)

    def test_preflight_for_desktop(self):
        req = Request(self.base + "/session/load-path", method="OPTIONS",
                      headers={"Origin": "null", "Access-Control-Request-Method": "POST",
                               "Access-Control-Request-Headers": "content-type, x-carbon-session"})
        with self.client.open(req, timeout=3) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Access-Control-Allow-Origin"], "null")

    def test_edit_history_restores_timeline_state(self):
        src = self.root / "timeline.wav"
        t = np.arange(96000) / 48000
        sf.write(src, 0.1 * np.sin(2 * np.pi * 440 * t), 48000)
        session = self.post("/session/load-path", {"file_path": str(src)})
        route = "/session/" + session["session_id"] + "/edit"
        trimmed = self.post(route, {"action": "trim", "start_sec": 0.2, "end_sec": 1.5})
        self.assertTrue(trimmed["timeline_modified"])
        self.assertFalse(self.post(route, {"action": "undo"})["timeline_modified"])
        self.assertTrue(self.post(route, {"action": "redo"})["timeline_modified"])

    def test_local_wav_round_trip(self):
        src, dest = self.root / "sample.wav", self.root / "clean.wav"
        t = np.arange(96000) / 48000
        samples = 0.15 * np.sin(2 * np.pi * 215 * t) + np.random.default_rng(42).normal(0, 0.02, len(t))
        sf.write(src, samples, 48000)
        session = self.post("/session/load-path", {"file_path": str(src)})
        route = "/session/" + session["session_id"]
        result = self.post(route + "/process", {"config": {"ai_isolation": 0, "dehum_mode": "50hz"}})
        self.assertTrue(result["has_processed"])
        self.post(route + "/export-path", {"dest_path": str(dest), "format": "wav", "use_processed": True})
        clean, rate = sf.read(dest)
        self.assertEqual(rate, 48000)
        self.assertEqual(len(clean), len(samples))
        self.assertTrue(np.isfinite(clean).all())
        self.assertGreater(np.max(np.abs(clean)), 0.001)
        self.assertFalse(np.allclose(samples, clean.reshape(-1)))


if __name__ == "__main__":
    unittest.main()
