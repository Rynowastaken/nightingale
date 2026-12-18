"""Qwen3-ASR-1.7B quiet-chunked transcription fallback.

Used strictly as a transcription fallback when no provider lyrics (LRCLIB,
NetEase, or YouTube captions) are available. Returns None if Qwen3-ASR is
unavailable so the pipeline degrades cleanly to Whisper / Parakeet.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from hf_logging import configure_clean_ml_logging, suppress_transformers_load_report
from models import ModelDownloadCancelledError, ModelManager, ModelUnavailableError
from progress_tracker import compute_percent, emit_model_loading, emit_stage_progress


class QwenAsrWeightLoadError(RuntimeError):
    """Raised when Qwen3-ASR checkpoint weights fail to load cleanly."""

    def __init__(
        self,
        message: str,
        *,
        missing_keys: list[str] | None = None,
        unexpected_keys: list[str] | None = None,
    ) -> None:
        self.missing_keys = list(missing_keys or [])
        self.unexpected_keys = list(unexpected_keys or [])
        super().__init__(message)


def remap_qwen3_asr_state_dict(
    state_dict: Mapping[str, Any],
    target_keys: Iterable[str],
) -> tuple[dict[str, Any], list[str]]:
    """Remap Qwen3-ASR checkpoint keys (e.g. ``thinker.*``) onto a target model's
    ``state_dict`` key layout (e.g. ``model.audio_tower.*``, ``model.language_model.*``,
    ``model.multi_modal_projector.*``, ``lm_head.*``).

    Returns ``(remapped_state_dict, unmapped_unexpected_keys)``.
    """
    target_set = set(target_keys)
    remapped: dict[str, Any] = {}
    unmapped: list[str] = []

    def _candidate_targets(src_key: str) -> list[str]:
        if src_key in target_set:
            return [src_key]

        candidates: list[str] = []
        if src_key.startswith("thinker."):
            tail = src_key[len("thinker.") :]
            if tail.startswith("lm_head."):
                candidates.append(tail)  # lm_head.*
                candidates.append(f"model.{tail}")
            elif tail.startswith("model."):
                inner = tail[len("model.") :]
                candidates.append(f"model.language_model.{inner}")
                candidates.append(f"model.language_model.model.{inner}")
                candidates.append(tail)  # model.*
            elif tail.startswith("audio_tower."):
                inner = tail[len("audio_tower.") :]
                candidates.append(f"model.audio_tower.{inner}")
                if inner.startswith(("proj1.", "proj2.", "proj.", "multi_modal_projector.")):
                    proj_tail = (
                        inner[len("multi_modal_projector.") :]
                        if inner.startswith("multi_modal_projector.")
                        else inner
                    )
                    candidates.append(f"model.multi_modal_projector.{proj_tail}")
            elif tail.startswith("multi_modal_projector."):
                candidates.append(f"model.{tail}")
                candidates.append(tail)
            else:
                candidates.append(f"model.{tail}")
                candidates.append(tail)
        return candidates

    for src_key, tensor in state_dict.items():
        matched_target: str | None = None
        for cand in _candidate_targets(src_key):
            if cand in target_set and cand not in remapped:
                matched_target = cand
                break
        if matched_target is not None:
            remapped[matched_target] = tensor
        else:
            unmapped.append(src_key)

    return remapped, unmapped


def validate_loaded_state_dict(
    missing_keys: Iterable[str],
    unexpected_keys: Iterable[str],
    *,
    allowed_missing: Iterable[str] = (),
    allowed_unexpected: Iterable[str] = (),
    context: str = "Qwen3-ASR",
) -> None:
    """Fail loudly if any unallowlisted missing or unexpected keys remain after load."""
    allow_miss = set(allowed_missing)
    allow_unexp = set(allowed_unexpected)
    bad_missing = sorted(k for k in missing_keys if k not in allow_miss)
    bad_unexpected = sorted(k for k in unexpected_keys if k not in allow_unexp)
    if not bad_missing and not bad_unexpected:
        return

    sample_miss = ", ".join(bad_missing[:6])
    sample_unexp = ", ".join(bad_unexpected[:6])
    msg = (
        f"{context} weight load mismatch: "
        f"{len(bad_missing)} missing key(s) [{sample_miss}], "
        f"{len(bad_unexpected)} unexpected key(s) [{sample_unexp}]. "
        "Aborting verification to avoid running on randomly initialized weights."
    )
    print(f"[nightingale:ERROR] {msg}", file=sys.stderr, flush=True)
    raise QwenAsrWeightLoadError(
        msg,
        missing_keys=bad_missing,
        unexpected_keys=bad_unexpected,
    )


def _load_checkpoint_state_dict(model_dir: Path) -> dict[str, Any]:
    """Load raw checkpoint tensors from safetensors or PyTorch bin shards in ``model_dir``."""
    safetensor_files = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if safetensor_files:
        from safetensors.torch import load_file as safetensors_load  # type: ignore[import-not-found]

        merged: dict[str, Any] = {}
        for shard in safetensor_files:
            merged.update(safetensors_load(shard, device="cpu"))
        return merged

    bin_files = sorted(glob.glob(str(model_dir / "pytorch_model*.bin")))
    if bin_files:
        import torch  # type: ignore[import-not-found]

        merged = {}
        for shard in bin_files:
            part = torch.load(shard, map_location="cpu", weights_only=True)
            if isinstance(part, Mapping):
                merged.update(part)
        return merged

    raise QwenAsrWeightLoadError(f"No safetensors or pytorch_model*.bin weights found in {model_dir}")


def _from_pretrained_with_dtype(cls: Any, model_dir: str, *, dtype: Any, **kwargs: Any) -> Any:
    """Call ``cls.from_pretrained`` using ``dtype=`` (transformers >=5) with fallback."""
    try:
        return cls.from_pretrained(model_dir, dtype=dtype, **kwargs)
    except TypeError as exc:
        if "dtype" in str(exc):
            return cls.from_pretrained(model_dir, torch_dtype=dtype, **kwargs)
        raise


ASR_MODEL_ID = "qwen3_asr"
ASR_DISPLAY_NAME = "qwen3-asr-1.7b"

CHUNK_MIN_S = 20.0
CHUNK_MAX_S = 30.0


def split_quiet_chunks(
    audio_16k: np.ndarray,
    sr: int = 16000,
    min_s: float = CHUNK_MIN_S,
    max_s: float = CHUNK_MAX_S,
) -> list[tuple[float, float]]:
    """Split mono 16 kHz audio into 20-30 s chunks at local RMS energy minima."""
    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    total_samples = samples.shape[0]
    if total_samples == 0 or sr <= 0:
        return []

    duration_s = total_samples / float(sr)
    if duration_s <= max_s:
        return [(0.0, round(duration_s, 3))]

    frame_samples = max(1, int(0.1 * sr))  # 100 ms RMS energy grid
    num_frames = max(1, total_samples // frame_samples)
    trimmed = samples[: num_frames * frame_samples].reshape(num_frames, frame_samples)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)

    chunks: list[tuple[float, float]] = []
    cursor_s = 0.0
    while cursor_s < duration_s:
        remaining = duration_s - cursor_s
        if remaining <= max_s:
            chunks.append((round(cursor_s, 3), round(duration_s, 3)))
            break

        lo_frame = int((cursor_s + min_s) * 10)
        hi_frame = min(num_frames - 1, int((cursor_s + max_s) * 10))
        if hi_frame <= lo_frame:
            split_s = min(duration_s, cursor_s + max_s)
        else:
            best_rel = int(np.argmin(rms[lo_frame : hi_frame + 1]))
            split_s = (lo_frame + best_rel) / 10.0

        split_s = max(cursor_s + 1.0, min(duration_s, split_s))
        chunks.append((round(cursor_s, 3), round(split_s, 3)))
        cursor_s = split_s

    return chunks


def _gpu_model_ctx(name: str):
    try:
        from gpu import gpu_model
        return gpu_model(name)
    except Exception:
        from contextlib import nullcontext
        return nullcontext([])


def _hard_free_gpu(tag: str = "") -> None:
    try:
        from gpu import hard_free_gpu
        hard_free_gpu(tag)
    except Exception:
        _hard_free_gpu("qwen3_asr_pkg_fallback")


def _default_qwen_transcriber(
    device: str,
    model_manager: ModelManager | None,
    *,
    held: list[Any] | None = None,
) -> Callable[[np.ndarray, int, str | None], str] | None:
    """Load Qwen3-ASR-1.7B via ``qwen_asr`` or ``transformers`` with strict weight validation.

    Returns ``None`` if the model or runtime is unavailable, but raises
    :class:`QwenAsrWeightLoadError` loudly if a checkpoint loads with unmapped
    missing or unexpected weights so verification never runs on random weights.
    """
    if model_manager is None:
        return None
    configure_clean_ml_logging()
    try:
        model_dir = model_manager.ensure_model(ASR_MODEL_ID, stage="lyrics")
    except ModelDownloadCancelledError:
        raise
    except (ModelUnavailableError, Exception):
        return None
    spec = model_manager.get_spec(ASR_MODEL_ID)
    emit_model_loading(spec.id, spec.name, stage="lyrics")

    # Attempt qwen_asr package first (matches checkpoint's native thinker.* layout).
    try:
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        dtype = torch.float16 if device == "cuda" else torch.float32
        with suppress_transformers_load_report():
            model = Qwen3ASRModel.from_pretrained(
                str(model_dir),
                dtype=dtype,
                device_map=device if device != "mps" else "cpu",
            )
        if held is not None:
            held.append(model)

        def _run_qwen_asr(chunk: np.ndarray, sr: int, language: str | None) -> str:
            res = model.transcribe(audio=(chunk, sr), language=language)
            if isinstance(res, list) and res:
                item = res[0]
                return str(getattr(item, "text", item) or "")
            return str(getattr(res, "text", res) or "")

        return _run_qwen_asr
    except ImportError:
        pass
    except Exception:
        pass

    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None

    run_device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if run_device == "cuda" else torch.float32
    try:
        processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        with suppress_transformers_load_report():
            loaded = _from_pretrained_with_dtype(
                AutoModelForSpeechSeq2Seq,
                str(model_dir),
                dtype=dtype,
                local_files_only=True,
                output_loading_info=True,
            )
    except Exception:
        return None

    if isinstance(loaded, tuple) and len(loaded) == 2:
        model, loading_info = loaded
    else:
        model, loading_info = loaded, {}

    missing = list(loading_info.get("missing_keys") or [])
    unexpected = list(loading_info.get("unexpected_keys") or [])

    # Allow tied lm_head.weight ONLY when embeddings are tied and loaded.
    allowed_missing: set[str] = set()
    if getattr(getattr(model, "config", None), "tie_word_embeddings", False):
        allowed_missing.add("lm_head.weight")

    if missing or unexpected:
        has_thinker_keys = any(k.startswith("thinker.") for k in unexpected)
        if has_thinker_keys:
            raw_sd = _load_checkpoint_state_dict(Path(model_dir))
            remapped, unmapped_unexpected = remap_qwen3_asr_state_dict(
                raw_sd, model.state_dict().keys()
            )
            load_res = model.load_state_dict(remapped, strict=False)
            missing = list(getattr(load_res, "missing_keys", []))
            unexpected = sorted(set(getattr(load_res, "unexpected_keys", [])) | set(unmapped_unexpected))
            if getattr(getattr(model, "config", None), "tie_word_embeddings", False) and hasattr(
                model, "tie_weights"
            ):
                model.tie_weights()

        validate_loaded_state_dict(
            missing,
            unexpected,
            allowed_missing=allowed_missing,
            context=f"Qwen3-ASR ({model_dir.name})",
        )

    try:
        model = model.to(run_device)
    except RuntimeError:
        if run_device != "cpu":
            _hard_free_gpu("qwen3_asr_oom_fallback")
            run_device = "cpu"
            model = model.to("cpu")
        else:
            raise
    if held is not None:
        held.append(model)
    model.eval()

    def _run_transformers(chunk: np.ndarray, sr: int, language: str | None) -> str:
        inputs = processor(chunk, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.to(run_device) for k, v in inputs.items()}
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=256)
        decoded = processor.batch_decode(generated, skip_special_tokens=True)
        return str(decoded[0]) if decoded else ""

    return _run_transformers



def transcribe_quiet_chunks(
    audio_16k: np.ndarray,
    *,
    sr: int = 16000,
    language: str | None = None,
    device: str = "cpu",
    transcribe_fn: Callable[[np.ndarray, int, str | None], str] | None = None,
    model_manager: ModelManager | None = None,
) -> dict[str, Any] | None:
    """Transcribe audio in 20-30 s quiet-split chunks via Qwen3-ASR-1.7B.

    Returns a Nightingale-compatible transcript dict or None if unavailable so
    the caller can fall back to Whisper / Parakeet.
    """
    if transcribe_fn is not None:
        return _transcribe_quiet_chunks_with_runner(
            audio_16k,
            transcribe_fn,
            sr=sr,
            language=language,
            model_manager=model_manager,
        )
    with _gpu_model_ctx("qwen3_asr") as held:
        runner = _default_qwen_transcriber(device, model_manager, held=held)
        if runner is None:
            return None
        return _transcribe_quiet_chunks_with_runner(
            audio_16k,
            runner,
            sr=sr,
            language=language,
            model_manager=model_manager,
        )


def _transcribe_quiet_chunks_with_runner(
    audio_16k: np.ndarray,
    runner: Callable[[np.ndarray, int, str | None], str],
    *,
    sr: int = 16000,
    language: str | None = None,
    model_manager: ModelManager | None = None,
) -> dict[str, Any] | None:

    samples = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    chunks = split_quiet_chunks(samples, sr=sr)
    if not chunks:
        return None

    segments: list[dict[str, Any]] = []
    total_chunks = len(chunks)
    emit_stage_progress(
        "lyrics",
        f"Transcribing lyrics (0/{total_chunks} chunks)...",
        stage_pct=0.0,
        indeterminate=False,
        items_done=0,
        items_total=total_chunks,
        substage="processing",
    )
    for chunk_idx, (start_s, end_s) in enumerate(chunks):
        if model_manager is not None and model_manager.default_cancel_event is not None and model_manager.default_cancel_event.is_set():
            raise ModelDownloadCancelledError(ASR_MODEL_ID)
        s_idx = max(0, int(round(start_s * sr)))
        e_idx = min(samples.shape[0], int(round(end_s * sr)))
        chunk = samples[s_idx:e_idx]
        if chunk.size == 0:
            continue
        try:
            text = str(runner(chunk, sr, language) or "").strip()
        except ModelDownloadCancelledError:
            raise
        except Exception:
            return None
        emit_stage_progress(
            "lyrics",
            f"Transcribing lyrics ({chunk_idx + 1}/{total_chunks} chunks)...",
            stage_pct=compute_percent(chunk_idx + 1, total_chunks),
            indeterminate=False,
            items_done=chunk_idx + 1,
            items_total=total_chunks,
            substage="processing",
        )
        if not text:
            continue
        segments.append(
            {
                "text": text,
                "start": round(start_s, 3),
                "end": round(end_s, 3),
                "words": [],
            }
        )

    if not segments:
        return None

    return {
        "language": language or "unknown",
        "segments": segments,
        "source": "qwen3_asr",
        "asr_model": ASR_DISPLAY_NAME,
    }
