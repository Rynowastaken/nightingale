"""GPU-free unit tests for pipeline parallelism, atomic cache manifest, progress aggregation, and server IPC."""

from __future__ import annotations

import base64
import importlib
import io
import json
import os
import queue
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

ANALYZER_DIR = Path(__file__).resolve().parents[1]
if str(ANALYZER_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYZER_DIR))

import key_detect  # noqa: E402
import rmvpe_pitch  # noqa: E402
from models import ModelDownloadCancelledError  # noqa: E402
from progress_tracker import JobProgressContext  # noqa: E402


def _load_pipeline_and_server():
    """Import ``pipeline`` and ``server`` with lightweight stubs when torch is absent."""
    stubs: dict[str, types.ModuleType] = {}

    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            fake_gpu = types.ModuleType("gpu")
            fake_gpu.hard_free_gpu = lambda tag="": None
            fake_gpu.log_vram = lambda tag="": None
            fake_gpu.end_of_song_cleanup = lambda: rmvpe_pitch.evict_session_cache()
            fake_gpu.reset_peak_stats = lambda: None
            fake_gpu.vram_snapshot = lambda: {}
            stubs["gpu"] = fake_gpu

            fake_wc = types.ModuleType("whisper_compat")
            _align_backend = ["mms"]
            _sink = [lambda pct, msg: None]
            fake_wc.get_align_backend = lambda: _align_backend[0]
            fake_wc.set_align_backend = lambda b: _align_backend.__setitem__(0, b)
            fake_wc.detect_device = lambda: "cpu"
            fake_wc.is_oom = lambda s: "out of memory" in str(s).lower()
            fake_wc.set_progress_sink = lambda fn: _sink.__setitem__(0, fn)
            fake_wc.progress = lambda pct, msg: _sink[0](pct, msg)
            stubs["whisper_compat"] = fake_wc

            fake_stems = types.ModuleType("stems")
            fake_stems.separate_stems = lambda audio, work_dir, device: ("", "")
            fake_stems.separate_stems_uvr = lambda audio, work_dir, models_dir: ("", "")
            stubs["stems"] = fake_stems

            fake_transcribe = types.ModuleType("transcribe")
            fake_transcribe.transcribe_vocals = lambda *a, **kw: {"segments": [], "language": "en"}
            stubs["transcribe"] = fake_transcribe

            fake_align = types.ModuleType("align")
            fake_align.align_lyrics = lambda *a, **kw: {"segments": [], "language": "en"}
            stubs["align"] = fake_align

    for name, mod in stubs.items():
        sys.modules.setdefault(name, mod)

    pipeline_mod = importlib.import_module("pipeline")
    server_mod = importlib.import_module("server")
    return pipeline_mod, server_mod


pipeline, server = _load_pipeline_and_server()


class TestAtomicCacheAndManifest(unittest.TestCase):
    def test_atomic_write_json_cleans_tmp_and_replaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "out.json")
            pipeline._atomic_write_json(target, {"ok": True, "n": 1})
            with open(target, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"ok": True, "n": 1})
            leftovers = [n for n in os.listdir(tmp) if n.endswith(".tmp")]
            self.assertEqual(leftovers, [])

            # Non-serializable payload must fail without corrupting existing target or leaving .tmp
            with self.assertRaises(TypeError):
                pipeline._atomic_write_json(target, {"bad": object()})
            with open(target, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"ok": True, "n": 1})
            leftovers = [n for n in os.listdir(tmp) if n.endswith(".tmp")]
            self.assertEqual(leftovers, [])

    def test_cache_manifest_hit_and_parameter_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "song.wav")
            Path(audio).write_bytes(b"RIFF")
            lyrics = os.path.join(tmp, "lyrics.json")
            Path(lyrics).write_text(json.dumps({"lines": ["hello world"]}), encoding="utf-8")

            calls = {"sep": 0, "tx": 0, "key": 0}

            orig_key = pipeline.detect_key
            orig_sep = pipeline.separate_and_cache
            orig_tx = pipeline.transcribe_or_align
            try:
                def fake_key(_p):
                    calls["key"] += 1
                    return "C major"

                def fake_sep(
                    _audio, out_dir, file_hash, separator, _dev, key, tempo, **kw
                ):
                    calls["sep"] += 1
                    resolved_key = kw["key_resolver"]() if kw.get("key_resolver") else key
                    ks = pipeline.sanitize_key(resolved_key)
                    ts = pipeline.format_tempo(tempo)
                    vp = os.path.join(out_dir, f"{file_hash}_vocals_{ks}_{ts}.mp3")
                    ip = os.path.join(out_dir, f"{file_hash}_instrumental_{ks}_{ts}.mp3")
                    Path(vp).write_bytes(b"v")
                    Path(ip).write_bytes(b"i")
                    return vp, {"separator_used": separator, "lead_split_used": False, "key": resolved_key}

                def fake_tx(*_a, **_kw):
                    calls["tx"] += 1
                    return {"language": "en", "segments": [{"text": "hello world", "start": 0.0, "end": 1.0}]}

                pipeline.detect_key = fake_key
                pipeline.separate_and_cache = fake_sep
                pipeline.transcribe_or_align = fake_tx

                # Run 1: cold cache
                pipeline.run_pipeline(
                    audio, tmp, "abc123", "cpu",
                    separator="roformer_2stage",
                    lyrics_path=lyrics,
                    rmvpe_pitch_enabled=False,
                )
                self.assertEqual(calls, {"sep": 1, "tx": 1, "key": 1})
                manifest = pipeline._load_cache_manifest(tmp, "abc123")
                self.assertIsNotNone(manifest)
                self.assertEqual(manifest["separator"], "roformer_2stage")

                # Run 2: identical params -> full cache hit
                pipeline.run_pipeline(
                    audio, tmp, "abc123", "cpu",
                    separator="roformer_2stage",
                    lyrics_path=lyrics,
                    rmvpe_pitch_enabled=False,
                )
                self.assertEqual(calls, {"sep": 1, "tx": 1, "key": 1})

                # Run 3: changed separator -> invalidates cache and re-runs
                pipeline.run_pipeline(
                    audio, tmp, "abc123", "cpu",
                    separator="demucs",
                    lyrics_path=lyrics,
                    rmvpe_pitch_enabled=False,
                )
                self.assertEqual(calls["sep"], 2)
                self.assertEqual(calls["tx"], 2)

                # Run 4: changed lyrics file content -> invalidates transcript cache
                Path(lyrics).write_text(json.dumps({"lines": ["updated lyric"]}), encoding="utf-8")
                pipeline.run_pipeline(
                    audio, tmp, "abc123", "cpu",
                    separator="demucs",
                    lyrics_path=lyrics,
                    rmvpe_pitch_enabled=False,
                )
                self.assertEqual(calls["tx"], 3)
            finally:
                pipeline.detect_key = orig_key
                pipeline.separate_and_cache = orig_sep
                pipeline.transcribe_or_align = orig_tx


class TestParallelStagesAndCancellation(unittest.TestCase):
    def test_key_detect_overlaps_with_separation_and_cancellation_propagates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "song.wav")
            Path(audio).write_bytes(b"RIFF")

            key_started = threading.Event()
            sep_started = threading.Event()
            overlap_observed = {"both_running": False}

            orig_key = pipeline.detect_key
            orig_sep = pipeline.separate_and_cache
            orig_tx = pipeline.transcribe_or_align
            try:
                def fake_key(_p):
                    key_started.set()
                    if sep_started.wait(timeout=1.5):
                        overlap_observed["both_running"] = True
                    return "A minor"

                def fake_sep(_audio, out_dir, file_hash, separator, _dev, key, tempo, **kw):
                    sep_started.set()
                    if key_started.wait(timeout=1.5):
                        overlap_observed["both_running"] = True
                    resolved_key = kw["key_resolver"]()
                    vp = os.path.join(out_dir, f"{file_hash}_vocals_A_minor_1.0.mp3")
                    Path(vp).write_bytes(b"v")
                    return vp, {"separator_used": separator, "lead_split_used": False, "key": resolved_key}

                def fake_tx(*_a, **_kw):
                    return {"language": "en", "segments": []}

                pipeline.detect_key = fake_key
                pipeline.separate_and_cache = fake_sep
                pipeline.transcribe_or_align = fake_tx

                pipeline.run_pipeline(
                    audio, tmp, "par1", "cpu",
                    rmvpe_pitch_enabled=False,
                )
                self.assertTrue(overlap_observed["both_running"])

                # Pre-cancelled event aborts immediately before running separation
                cancel_ev = threading.Event()
                cancel_ev.set()
                with self.assertRaises(ModelDownloadCancelledError):
                    pipeline.run_pipeline(
                        audio, tmp, "par2", "cpu",
                        rmvpe_pitch_enabled=False,
                        cancel_event=cancel_ev,
                    )
            finally:
                pipeline.detect_key = orig_key
                pipeline.separate_and_cache = orig_sep
                pipeline.transcribe_or_align = orig_tx


class TestStageKeyedProgressMonotonicity(unittest.TestCase):
    def test_concurrent_stage_updates_remain_monotonic_and_non_fabricated(self) -> None:
        events: list[dict] = []
        ctx = JobProgressContext(events.append)

        # Indeterminate stage must keep pct=None (never fabricate)
        ev0 = ctx.emit(stage="separation", msg="Loading...", stage_pct=None, indeterminate=True)
        self.assertIsNone(ev0["pct"])
        self.assertTrue(ev0["indeterminate"])

        # Concurrent updates across stages: even if an earlier stage finishes after a later one reports,
        # overall pct must be strictly non-decreasing.
        ev1 = ctx.emit(stage="separation", msg="Sep 50%", stage_pct=50.0, indeterminate=False)
        ev2 = ctx.emit(stage="initializing", msg="Key done", stage_pct=100.0, indeterminate=False)
        ev3 = ctx.emit(stage="separation", msg="Sep 100%", stage_pct=100.0, indeterminate=False)
        ev4 = ctx.emit(stage="pitch", msg="Pitch 50%", stage_pct=50.0, indeterminate=False)
        ev5 = ctx.emit(stage="alignment", msg="Align 100%", stage_pct=100.0, indeterminate=False)

        pcts = [ev["pct"] for ev in (ev1, ev2, ev3, ev4, ev5)]
        self.assertTrue(all(p is not None for p in pcts))
        self.assertEqual(pcts, sorted(pcts))
        self.assertGreaterEqual(ev2["pct"], ev1["pct"])


class TestServerProtocolAndNonBlockingCancel(unittest.TestCase):
    def test_download_model_runs_on_worker_and_cancel_is_not_blocked(self) -> None:
        cmd_q: queue.Queue[str | None] = queue.Queue()
        responses: list[dict] = []
        dl_started = threading.Event()
        resp_event = threading.Event()

        def _iter_lines():
            while True:
                item = cmd_q.get()
                if item is None:
                    break
                yield item

        def _capture(payload: dict) -> None:
            responses.append(payload)
            if payload.get("type") in ("cancelled", "model_downloaded", "voice_chunk_score", "error"):
                resp_event.set()

        orig_ensure = server.ModelManager.ensure_model

        from models import ModelUnavailableError

        def fake_ensure(self, model_id, *, cancel_event=None, stage=None, **_kw):
            if stage != "model":
                raise ModelUnavailableError(model_id, "test_offline")
            dl_started.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    raise ModelDownloadCancelledError(model_id)
                time.sleep(0.01)
            return Path("/tmp/never")

        server.ModelManager.ensure_model = fake_ensure
        try:
            t = threading.Thread(
                target=server.serve_connection,
                args=(_iter_lines(), io.StringIO(), "cpu"),
                kwargs={"send_fn": _capture},
                daemon=True,
            )
            t.start()

            cmd_q.put(json.dumps({"type": "download_model", "model_id": "rmvpe"}))
            self.assertTrue(dl_started.wait(timeout=1.5), "download_model did not start on worker thread")

            # Send cancel while download_model is still running; reader loop must not be blocked.
            cmd_q.put(json.dumps({"type": "cancel", "hash": "rmvpe"}))
            self.assertTrue(resp_event.wait(timeout=1.5), "cancel response was blocked")

            # Also verify score_voice_chunk with non-16kHz sample_rate resamples cleanly
            resp_event.clear()
            sr = 48000
            t_axis = np.arange(sr // 2, dtype=np.float32) / float(sr)
            sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)
            pcm_b64 = base64.b64encode(sine.tobytes()).decode("ascii")
            cmd_q.put(
                json.dumps(
                    {
                        "type": "score_voice_chunk",
                        "pcm_b64": pcm_b64,
                        "sample_rate": sr,
                        "start_time_s": 1.25,
                    }
                )
            )
            self.assertTrue(resp_event.wait(timeout=2.0), "score_voice_chunk did not respond")

            cmd_q.put(json.dumps({"type": "quit"}))
            cmd_q.put(None)
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())

            types_seen = [r.get("type") for r in responses]
            self.assertIn("cancelled", types_seen)
            chunk_resp = next(r for r in responses if r.get("type") == "voice_chunk_score")
            self.assertTrue(chunk_resp["ok"])
            self.assertAlmostEqual(chunk_resp["start_time_s"], 1.25, places=3)
            # 0.5 s at 50 Hz = 25 frames (proves 48 kHz was resampled to 16 kHz, not treated as 1.5 s!)
            self.assertLessEqual(len(chunk_resp["midi"]), 27)
            self.assertGreaterEqual(len(chunk_resp["midi"]), 23)
        finally:
            server.ModelManager.ensure_model = orig_ensure


class TestRmvpeSessionCacheAndVectorizedKeyDetect(unittest.TestCase):
    def test_rmvpe_session_cache_lru_and_eviction(self) -> None:
        cache = rmvpe_pitch.RmvpeSessionCache()
        loads = []

        def fake_loader(path: str, dev: str):
            obj = {"path": path, "dev": dev, "n": len(loads)}
            loads.append(obj)
            return obj

        m1 = cache.get_or_load(Path("/tmp/rmvpe.pt"), "cpu", fake_loader)
        m2 = cache.get_or_load(Path("/tmp/rmvpe.pt"), "cpu", fake_loader)
        self.assertIs(m1, m2)
        self.assertEqual(len(loads), 1)

        cache.evict()
        m3 = cache.get_or_load(Path("/tmp/rmvpe.pt"), "cpu", fake_loader)
        self.assertIsNot(m1, m3)
        self.assertEqual(len(loads), 2)

    def test_vectorized_key_detect_identifies_a_major_triad(self) -> None:
        sr = 11025
        t = np.arange(sr * 2, dtype=np.float32) / float(sr)
        # A4 (440 Hz), C#5 (554.37 Hz), E5 (659.25 Hz)
        signal = (
            np.sin(2.0 * np.pi * 440.0 * t)
            + np.sin(2.0 * np.pi * 554.37 * t)
            + np.sin(2.0 * np.pi * 659.25 * t)
        ).astype(np.float32)
        detected = key_detect.detect_key_from_audio(signal, sr=sr)
        self.assertEqual(detected, "A")


if __name__ == "__main__":
    unittest.main()
