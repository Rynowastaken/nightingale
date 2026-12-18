"""Unit tests for Qwen3-ASR no-lyrics fallback and MMS/wav2vec2/CTC alignment."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ANALYZER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ANALYZER_DIR not in sys.path:
    sys.path.insert(0, ANALYZER_DIR)

import mms_align
import qwen_asr


def _load_pipeline_module():
    """Import pipeline.py without requiring GPU/torch in lightweight unit test envs."""
    import importlib
    import types

    stubs = {}
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            stub_modules = {
                "gpu": {"hard_free_gpu": lambda *_a, **_kw: None, "log_vram": lambda *_a, **_kw: None},
                "whisper_compat": {"get_align_backend": lambda: "mms", "progress": lambda *_a, **_kw: None},
                "align": {
                    "align_lyrics": lambda *_a, **_kw: {"source": "lyrics", "segments": []},
                    "get_align_backend": lambda: "mms",
                    "set_align_backend": lambda *_a, **_kw: None,
                },
                "audio": {
                    "normalize_tempo": lambda t: t,
                    "progress": lambda *_a, **_kw: None,
                    "set_vocal_threshold_pct": lambda *_a, **_kw: None,
                },
                "key_detect": {"detect_key": lambda *_a, **_kw: ("C major", 120.0), "normalize_tempo": lambda t: t},
                "stems": {"separate_stems": lambda *_a, **_kw: ("", ""), "separate_stems_uvr": lambda *_a, **_kw: ("", "")},
                "transcribe": {"transcribe_vocals": lambda *_a, **_kw: {"source": "whisper", "segments": []}},
            }
            for mod_name, attrs in stub_modules.items():
                if mod_name not in sys.modules:
                    m = types.ModuleType(mod_name)
                    for k, v in attrs.items():
                        setattr(m, k, v)
                    sys.modules[mod_name] = m
                    stubs[mod_name] = m
    return importlib.import_module("pipeline")


class TestQwenAsrFallbackAndPipeline(unittest.TestCase):
    def test_split_quiet_chunks_and_transcribe_fallback(self) -> None:
        sr = 16000
        # 50 seconds with a quiet dip around 25s
        t = np.linspace(0, 50, sr * 50, endpoint=False, dtype=np.float32)
        audio = 0.2 * np.sin(2 * np.pi * 220 * t)
        audio[int(24.5 * sr) : int(25.5 * sr)] = 0.0

        chunks = qwen_asr.split_quiet_chunks(audio, sr=sr)
        self.assertEqual(len(chunks), 2)
        self.assertGreaterEqual(chunks[0][1], 24.0)
        self.assertLessEqual(chunks[0][1], 26.0)

        transcript = qwen_asr.transcribe_quiet_chunks(
            audio,
            sr=sr,
            language="en",
            transcribe_fn=lambda _chunk, _sr, _lang: "actual heard lyrics",
        )
        self.assertIsNotNone(transcript)
        assert transcript is not None
        self.assertEqual(transcript["source"], "qwen3_asr")
        self.assertEqual(len(transcript["segments"]), 2)

    def test_unavailable_qwen_model_returns_none(self) -> None:
        audio = np.zeros(16000 * 6, dtype=np.float32)
        res = qwen_asr.transcribe_quiet_chunks(
            audio,
            transcribe_fn=None,
            model_manager=None,
        )
        self.assertIsNone(res)

    def test_lrclib_provider_lyrics_accepted_directly_without_asr(self) -> None:
        import json
        import tempfile
        from unittest import mock
        pipeline = _load_pipeline_module()

        with tempfile.TemporaryDirectory() as tmp:
            vocals_path = os.path.join(tmp, "vocals.wav")
            lyrics_path = os.path.join(tmp, "lyrics.json")
            with open(vocals_path, "wb") as f:
                f.write(b"RIFF")
            with open(lyrics_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "source": "lrclib",
                        "lines": ["hello world", "second line"],
                        "windows": [{"start": 0.5, "end": 2.0}, {"start": 2.5, "end": 4.0}],
                    },
                    f,
                )

            with (
                mock.patch.object(pipeline, "get_align_backend", return_value="mms"),
                mock.patch.object(pipeline, "_load_mono_16k", return_value=np.zeros(16000 * 5, dtype=np.float32)),
                mock.patch.object(
                    pipeline.mms_align,
                    "align_lines_with_fallback",
                    return_value={"segments": [{"text": "hello world", "start": 0.5, "end": 2.0, "words": []}], "backend_used": "mms"},
                ) as mock_align,
                mock.patch.object(pipeline.qwen_asr, "transcribe_quiet_chunks") as mock_qwen,
                mock.patch.object(pipeline, "transcribe_vocals") as mock_whisper,
            ):
                tx = pipeline.transcribe_or_align(
                    vocals_path,
                    vocals_path,
                    "cpu",
                    model_name="large-v3",
                    lyrics_path=lyrics_path,
                    language_override="en",
                )
            self.assertEqual(tx["source"], "lyrics")
            self.assertNotIn("verification", tx)
            mock_align.assert_called_once()
            mock_qwen.assert_not_called()
            mock_whisper.assert_not_called()

    def test_netease_provider_lyrics_accepted_directly_without_asr(self) -> None:
        import json
        import tempfile
        from unittest import mock
        pipeline = _load_pipeline_module()

        with tempfile.TemporaryDirectory() as tmp:
            vocals_path = os.path.join(tmp, "vocals.wav")
            lyrics_path = os.path.join(tmp, "lyrics.json")
            with open(vocals_path, "wb") as f:
                f.write(b"RIFF")
            with open(lyrics_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "source": "netease",
                        "lines": ["夜空中最亮的星"],
                        "windows": [{"start": 1.0, "end": 4.0}],
                    },
                    f,
                )

            with (
                mock.patch.object(pipeline, "get_align_backend", return_value="mms"),
                mock.patch.object(pipeline, "_load_mono_16k", return_value=np.zeros(16000 * 5, dtype=np.float32)),
                mock.patch.object(
                    pipeline.mms_align,
                    "align_lines_with_fallback",
                    return_value={"segments": [{"text": "夜空中最亮的星", "start": 1.0, "end": 4.0, "words": []}], "backend_used": "mms"},
                ) as mock_align,
                mock.patch.object(pipeline.qwen_asr, "transcribe_quiet_chunks") as mock_qwen,
                mock.patch.object(pipeline, "transcribe_vocals") as mock_whisper,
            ):
                tx = pipeline.transcribe_or_align(
                    vocals_path,
                    vocals_path,
                    "cpu",
                    model_name="large-v3",
                    lyrics_path=lyrics_path,
                    language_override="zh",
                )
            self.assertEqual(tx["source"], "lyrics")
            self.assertNotIn("verification", tx)
            mock_align.assert_called_once()
            mock_qwen.assert_not_called()
            mock_whisper.assert_not_called()

    def test_no_provider_lyrics_runs_qwen_asr_fallback(self) -> None:
        import tempfile
        from unittest import mock
        pipeline = _load_pipeline_module()

        with tempfile.TemporaryDirectory() as tmp:
            vocals_path = os.path.join(tmp, "vocals.wav")
            with open(vocals_path, "wb") as f:
                f.write(b"RIFF")

            expected = {
                "language": "en",
                "segments": [{"text": "transcribed line", "start": 0.0, "end": 5.0, "words": []}],
                "source": "qwen3_asr",
                "asr_model": qwen_asr.ASR_DISPLAY_NAME,
            }
            with (
                mock.patch.object(pipeline, "_load_mono_16k", return_value=np.zeros(16000 * 5, dtype=np.float32)),
                mock.patch.object(pipeline.qwen_asr, "transcribe_quiet_chunks", return_value=expected) as mock_qwen,
                mock.patch.object(pipeline, "transcribe_vocals") as mock_whisper,
            ):
                tx = pipeline.transcribe_or_align(
                    vocals_path,
                    vocals_path,
                    "cpu",
                    model_name="large-v3",
                    lyrics_path=None,
                    language_override="en",
                )
            self.assertEqual(tx["source"], "qwen3_asr")
            mock_qwen.assert_called_once()
            mock_whisper.assert_not_called()


class TestMmsAlignmentAndCharPitch(unittest.TestCase):
    def test_ctc_viterbi_exact_decoding(self) -> None:
        # 6 frames, vocab size 4 (0=blank, 1=a, 2=b, 3=c)
        probs = np.full((6, 4), 1e-4, dtype=np.float64)
        probs[0, 0] = 0.99
        probs[1, 1] = 0.99
        probs[2, 1] = 0.99
        probs[3, 2] = 0.99
        probs[4, 0] = 0.99
        probs[5, 3] = 0.99
        log_probs = np.log(probs)

        spans = mms_align.ctc_viterbi_align(log_probs, [1, 2, 3], blank_id=0)
        self.assertEqual(len(spans), 3)
        self.assertEqual((spans[0][0], spans[0][1]), (1, 3))
        self.assertEqual((spans[1][0], spans[1][1]), (3, 4))
        self.assertEqual((spans[2][0], spans[2][1]), (5, 6))
        self.assertGreater(spans[0][2], 0.9)

    def test_best_vocal_offset_recovers_shift(self) -> None:
        sr = 16000
        audio = np.zeros(sr * 20, dtype=np.float32)
        # Vocal activity from 7.0s to 12.0s
        audio[int(7.0 * sr) : int(12.0 * sr)] = 0.25
        # LRC windows mistakenly placed at 5.0s to 10.0s (needs +2.0s shift)
        windows = [{"start": 5.0, "end": 7.5}, {"start": 7.5, "end": 10.0}]
        shift = mms_align.best_vocal_offset(audio, windows, sr=sr)
        self.assertAlmostEqual(shift, 2.0, delta=0.2)

    def test_alignment_fallback_order_mms_wav2vec2_ctc(self) -> None:
        audio = np.zeros(16000 * 6, dtype=np.float32)
        lines = ["Hi!"]
        windows = [{"start": 0.5, "end": 2.5}]

        # 1. MMS fails -> wav2vec2 succeeds
        def fail_mms(*_a, **_kw):
            raise RuntimeError("mms missing")

        def ok_w2v(ls, wins, *_a):
            return [mms_align._proportional_char_align(ls[0], wins[0][0], wins[0][1], score=0.9)]

        res1 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="mms",
            line_windows=windows,
            mms_fn=fail_mms,
            wav2vec2_fn=ok_w2v,
        )
        self.assertEqual(res1["backend_used"], "wav2vec2")
        self.assertEqual(res1["fallback_chain"], ["mms", "wav2vec2"])

        # 2. Both MMS and wav2vec2 fail -> CTC fallback succeeds
        def fail_w2v(*_a, **_kw):
            raise RuntimeError("w2v missing")

        res2 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="mms",
            line_windows=windows,
            mms_fn=fail_mms,
            wav2vec2_fn=fail_w2v,
        )
        self.assertEqual(res2["backend_used"], "ctc")
        self.assertEqual(res2["fallback_chain"], ["mms", "wav2vec2", "ctc"])

        # 3. Direct Apache-2.0 wav2vec2 selection skips MMS
        res3 = mms_align.align_lines_with_fallback(
            lines,
            audio,
            preferred_backend="wav2vec2",
            line_windows=windows,
            wav2vec2_fn=ok_w2v,
        )
        self.assertEqual(res3["backend_used"], "wav2vec2")
        self.assertEqual(res3["fallback_chain"], ["wav2vec2"])

    def test_slice_pitch_by_character_spaces_punct_unvoiced_and_melisma(self) -> None:
        # 50 Hz pitch curve for 2.0 seconds (100 frames)
        pitch: list[float | None] = [None] * 100
        # Char 'a' at [0.0, 0.4] -> voiced around MIDI 60.0 then melisma jump to 64.0 at 0.2s
        for i in range(0, 10):
            pitch[i] = 60.0
        for i in range(10, 20):
            pitch[i] = 64.0
        # Char 'b' at [0.5, 0.9] -> completely unvoiced (must NOT invent pitch)
        # Char 'c' at [1.0, 1.4] -> voiced at MIDI 67.0
        for i in range(50, 70):
            pitch[i] = 67.0

        chars = [
            {"char": "a", "start": 0.0, "end": 0.4, "score": 0.95},
            {"char": " ", "start": 0.4, "end": 0.5, "score": 0.0},
            {"char": "b", "start": 0.5, "end": 0.9, "score": 0.8},
            {"char": "!", "start": 0.9, "end": 1.0, "score": 0.0},
            {"char": "c", "start": 1.0, "end": 1.4, "score": 0.95},
        ]

        annotated, notes = mms_align.slice_pitch_by_character(chars, pitch, hz=50, line_index=0)
        # 'a' voiced + melisma split into 2 notes (60.0 and 64.0)
        self.assertTrue(annotated[0]["voiced"])
        self.assertTrue(annotated[0]["reliable"])
        # ' ' space -> no pitch
        self.assertEqual(annotated[1]["kind"], "space")
        self.assertIsNone(annotated[1]["midi"])
        self.assertFalse(annotated[1]["voiced"])
        # 'b' unvoiced -> no invented pitch
        self.assertEqual(annotated[2]["kind"], "lyric")
        self.assertIsNone(annotated[2]["midi"])
        self.assertFalse(annotated[2]["voiced"])
        self.assertFalse(annotated[2]["reliable"])
        # '!' punct -> no pitch
        self.assertEqual(annotated[3]["kind"], "punct")
        self.assertIsNone(annotated[3]["midi"])
        # 'c' voiced at 67.0
        self.assertEqual(annotated[4]["midi"], 67.0)
        self.assertTrue(annotated[4]["reliable"])

        # 2 melisma notes for 'a' + 1 note for 'c' = 3 notes
        self.assertEqual(len(notes), 3)
        self.assertAlmostEqual(notes[0]["midi"], 60.0)
        self.assertAlmostEqual(notes[1]["midi"], 64.0)
        self.assertAlmostEqual(notes[2]["midi"], 67.0)

    def test_line_sanity_check_rejects_long_and_short_bars(self) -> None:
        bad_long = [{"char": "a", "start": 0.0, "end": 7.0}]
        ok, reasons = mms_align.line_sanity_check(bad_long, line_start=0.0)
        self.assertFalse(ok)
        self.assertIn("bar_too_long", reasons)

        bad_short = [
            {"char": "a", "start": 0.0, "end": 0.02},
            {"char": "b", "start": 0.02, "end": 0.04},
        ]
        ok2, reasons2 = mms_align.line_sanity_check(bad_short, line_start=0.0)
        self.assertFalse(ok2)
        self.assertIn("too_many_short_bars", reasons2)


if __name__ == "__main__":
    unittest.main()


class TestQwenWeightRemapAndLogNoise(unittest.TestCase):
    def test_qwen3_state_dict_key_remapping_thinker_to_model(self) -> None:
        raw_checkpoint = {
            "thinker.audio_tower.conv1.weight": "t_conv1",
            "thinker.audio_tower.proj1.weight": "t_proj1",
            "thinker.model.embed_tokens.weight": "t_embed",
            "thinker.model.layers.0.self_attn.q_proj.weight": "t_qproj",
            "thinker.model.norm.weight": "t_norm",
            "thinker.lm_head.weight": "t_lm_head",
        }
        target_keys = {
            "model.audio_tower.conv1.weight",
            "model.multi_modal_projector.proj1.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.language_model.norm.weight",
            "lm_head.weight",
        }

        remapped, unmapped = qwen_asr.remap_qwen3_asr_state_dict(
            raw_checkpoint, target_keys
        )
        self.assertEqual(unmapped, [])
        self.assertEqual(set(remapped.keys()), target_keys)
        self.assertEqual(remapped["model.audio_tower.conv1.weight"], "t_conv1")
        self.assertEqual(remapped["model.multi_modal_projector.proj1.weight"], "t_proj1")
        self.assertEqual(remapped["model.language_model.embed_tokens.weight"], "t_embed")
        self.assertEqual(remapped["lm_head.weight"], "t_lm_head")

        # Validating zero missing / zero unexpected must pass silently.
        missing = sorted(target_keys - set(remapped.keys()))
        qwen_asr.validate_loaded_state_dict(missing, unmapped)

    def test_qwen3_weight_load_validation_fails_loudly_on_missing_or_unexpected(self) -> None:
        with self.assertRaises(qwen_asr.QwenAsrWeightLoadError) as ctx:
            qwen_asr.validate_loaded_state_dict(
                missing_keys=["model.audio_tower.conv1.weight", "model.language_model.norm.weight"],
                unexpected_keys=["thinker.audio_tower.conv1.weight"],
            )
        self.assertIn("2 missing key(s)", str(ctx.exception))
        self.assertIn("1 unexpected key(s)", str(ctx.exception))
        self.assertEqual(len(ctx.exception.missing_keys), 2)
        self.assertEqual(len(ctx.exception.unexpected_keys), 1)

        # Explicitly allowlisted tied lm_head.weight is permitted when nothing else is missing.
        qwen_asr.validate_loaded_state_dict(
            missing_keys=["lm_head.weight"],
            unexpected_keys=[],
            allowed_missing={"lm_head.weight"},
        )

    def test_transformers_load_report_suppression_and_ansi_stripping(self) -> None:
        import logging
        import hf_logging

        cleaned = hf_logging.strip_ansi("\x1b[33mFetching 9 files:\x1b[0m 100%")
        self.assertEqual(cleaned, "Fetching 9 files: 100%")

        filt = hf_logging._TransformersLoadReportFilter()
        spam = logging.LogRecord(
            "transformers.modeling_utils",
            logging.WARNING,
            "",
            0,
            "Some weights of Qwen3ASR were not initialized from the model checkpoint",
            (),
            None,
        )
        genuine_warn = logging.LogRecord(
            "transformers.modeling_utils",
            logging.WARNING,
            "",
            0,
            "CUDA out of memory fallback triggered",
            (),
            None,
        )
        genuine_err = logging.LogRecord(
            "transformers.modeling_utils",
            logging.ERROR,
            "",
            0,
            "LOAD REPORT fatal weight mismatch",
            (),
            None,
        )
        self.assertFalse(filt.filter(spam))
        self.assertTrue(filt.filter(genuine_warn))
        self.assertTrue(filt.filter(genuine_err))
