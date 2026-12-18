"""Shared analysis pipeline used by both server.py and analyze.py."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading

from audio import run_ffmpeg
from gpu import hard_free_gpu, log_vram
from whisper_compat import get_align_backend, progress
from key_detect import detect_key
from models import ModelDownloadCancelledError, ModelManager
from progress_tracker import emit_stage_progress
from stems import separate_stems, separate_stems_uvr
from transcribe import transcribe_vocals
from align import align_lyrics
import mms_align
import qwen_asr
import rmvpe_pitch
import roformer_split

CACHE_MANIFEST_VERSION = 1


def _models_base_dir(output_dir):
    torch_home = os.environ.get("TORCH_HOME", "")
    return os.path.dirname(torch_home) if torch_home else output_dir


def _atomic_write_json(path, data, *, indent=None):
    """Write JSON atomically via a sibling ``.tmp`` file and ``os.replace``."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _atomic_copy_file(src, dest):
    """Copy a file atomically via a sibling ``.tmp`` file and ``os.replace``."""
    parent = os.path.dirname(os.path.abspath(dest))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dest}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dest)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _file_sha256(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _manifest_path(output_dir, file_hash):
    return os.path.join(output_dir, f"{file_hash}_cache_manifest.json")


def _load_cache_manifest(output_dir, file_hash):
    path = _manifest_path(output_dir, file_hash)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("version") == CACHE_MANIFEST_VERSION:
            return data
    except (OSError, ValueError):
        pass
    return None


def _build_cache_manifest(
    *,
    separator,
    backing_vocals_in_karaoke,
    align_backend,
    lyrics_sha256,
    rmvpe_pitch_enabled,
    detected_key=None,
):
    return {
        "version": CACHE_MANIFEST_VERSION,
        "separator": str(separator),
        "backing_vocals_in_karaoke": bool(backing_vocals_in_karaoke),
        "align_backend": str(align_backend),
        "lyrics_sha256": lyrics_sha256,
        "rmvpe_pitch_enabled": bool(rmvpe_pitch_enabled),
        "key": detected_key,
    }


def _manifest_matches_full(existing, expected):
    if not isinstance(existing, dict):
        return False
    for k in (
        "version",
        "separator",
        "backing_vocals_in_karaoke",
        "align_backend",
        "lyrics_sha256",
        "rmvpe_pitch_enabled",
    ):
        if existing.get(k) != expected.get(k):
            return False
    return True


def _manifest_matches_stems(existing, separator, backing_vocals_in_karaoke):
    if not isinstance(existing, dict):
        return True  # No manifest yet (e.g., pre-existing legacy cache)
    return (
        existing.get("version") == CACHE_MANIFEST_VERSION
        and existing.get("separator") == str(separator)
        and bool(existing.get("backing_vocals_in_karaoke")) == bool(backing_vocals_in_karaoke)
    )


def convert_to_mp3(src, dest_mp3):
    parent = os.path.dirname(os.path.abspath(dest_mp3))
    os.makedirs(parent, exist_ok=True)
    tmp_mp3 = f"{dest_mp3}.{os.getpid()}.{threading.get_ident()}.tmp.mp3"
    try:
        run_ffmpeg(["-y", "-i", src, "-c:a", "libmp3lame", "-q:a", "2", tmp_mp3], "MP3 conversion")
        os.replace(tmp_mp3, dest_mp3)
    except BaseException:
        if os.path.exists(tmp_mp3):
            try:
                os.unlink(tmp_mp3)
            except OSError:
                pass
        raise
    if os.path.isfile(dest_mp3) and os.path.abspath(src) != os.path.abspath(dest_mp3):
        try:
            os.remove(src)
        except OSError:
            pass


def normalize_tempo(tempo):
    try:
        t = float(tempo)
    except (TypeError, ValueError):
        return 1.0
    if t <= 0:
        return 1.0
    return round(t + 1e-8, 1)


def format_tempo(tempo):
    return f"{normalize_tempo(tempo):.1f}"


def sanitize_key(key):
    raw = str(key or "").strip()
    out = []
    for ch in raw:
        if ch.isalnum() or ch in ("#", "b"):
            out.append(ch)
        elif ch in (" ", "-", "_"):
            out.append("_")
    cleaned = "".join(out).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned or "Unknown"


def copy_stem(src, dest):
    parent = os.path.dirname(os.path.abspath(dest))
    os.makedirs(parent, exist_ok=True)
    _, ext = os.path.splitext(dest)
    tmp_dest = f"{dest}.{os.getpid()}.{threading.get_ident()}.tmp{ext}"
    try:
        run_ffmpeg(["-y", "-i", src, "-c:a", "copy", tmp_dest], "Stem copy")
        os.replace(tmp_dest, dest)
    except BaseException:
        if os.path.exists(tmp_dest):
            try:
                os.unlink(tmp_dest)
            except OSError:
                pass
        raise


def _check_cancelled(cancel_event, context="pipeline"):
    if cancel_event is not None and cancel_event.is_set():
        raise ModelDownloadCancelledError(context)


class AudioContext:
    """Per-job lazy cache for the 16 kHz mono vocal waveform."""

    def __init__(self):
        self._lock = threading.Lock()
        self._vocals_path = None
        self._vocals_16k = None

    def get_vocals_16k(self, vocals_path):
        if not vocals_path:
            return None
        abs_path = os.path.abspath(vocals_path)
        with self._lock:
            if self._vocals_path == abs_path and self._vocals_16k is not None:
                return self._vocals_16k
        decoded = _load_mono_16k(abs_path)
        with self._lock:
            self._vocals_path = abs_path
            self._vocals_16k = decoded
        return decoded


def separate_and_cache(
    audio_path,
    output_dir,
    file_hash,
    separator,
    device,
    key,
    tempo,
    free_gpu_fn=None,
    backing_vocals_in_karaoke=True,
    cancel_event=None,
    allow_stem_cache=True,
    gpu_semaphore=None,
    key_resolver=None,
):
    """Run stem separation or reuse cached stems.

    ``key_resolver`` (optional callable returning the detected key string) allows
    key detection to run concurrently on CPU while GPU stem separation executes,
    resolving the final key right before stems are atomically saved to cache.

    Returns ``(vocals_path, sep_meta)`` where ``sep_meta`` records which
    separator ran, whether lead/backing separation succeeded, and the resolved key.
    """
    tempo_safe = format_tempo(tempo)

    if allow_stem_cache and key is not None:
        key_safe = sanitize_key(key)
        final_vocals = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
        final_instrumental = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")
        final_karaoke_m4a = os.path.join(output_dir, f"{file_hash}_karaoke_{key_safe}_{tempo_safe}.m4a")

        if os.path.isfile(final_vocals) and os.path.isfile(final_instrumental):
            emit_stage_progress(
                "separation",
                "Stems already cached, skipping separation",
                stage_status="completed",
                stage_pct=100.0,
                pct=50,
                indeterminate=False,
            )
            return final_vocals, {
                "separator_used": separator,
                "lead_split_used": os.path.isfile(final_karaoke_m4a),
                "key": key,
            }

        legacy_mp3_v = os.path.join(output_dir, f"{file_hash}_vocals.mp3")
        legacy_mp3_i = os.path.join(output_dir, f"{file_hash}_instrumental.mp3")
        if os.path.isfile(legacy_mp3_v) and os.path.isfile(legacy_mp3_i):
            progress(50, "Copying legacy mp3 stems to key/tempo variant...")
            copy_stem(legacy_mp3_v, final_vocals)
            copy_stem(legacy_mp3_i, final_instrumental)
            return final_vocals, {"separator_used": "legacy_mp3", "lead_split_used": False, "key": key}

        for ext in (".ogg", ".wav"):
            legacy_v = os.path.join(output_dir, f"{file_hash}_vocals{ext}")
            legacy_i = os.path.join(output_dir, f"{file_hash}_instrumental{ext}")
            if os.path.isfile(legacy_v) and os.path.isfile(legacy_i):
                progress(50, f"Converting legacy {ext} stems to MP3...")
                convert_to_mp3(legacy_v, final_vocals)
                convert_to_mp3(legacy_i, final_instrumental)
                return final_vocals, {
                    "separator_used": f"legacy_{ext.lstrip('.')}",
                    "lead_split_used": False,
                    "key": key,
                }

    models_base = _models_base_dir(output_dir)
    sep_meta = {"separator_used": separator, "lead_split_used": False}

    def _run_gpu_sep(work_dir):
        _check_cancelled(cancel_event, "separation")
        if separator == "roformer_2stage":
            emit_stage_progress(
                "separation",
                "Separating vocals and backing harmonies (RoFormer 2-stage)...",
                stage_pct=None,
                indeterminate=True,
            )
            result = roformer_split.separate_roformer_2stage(
                audio_path,
                work_dir,
                models_base,
                device,
                enable_lead_split=backing_vocals_in_karaoke,
                model_manager=ModelManager(models_base, cancel_event=cancel_event),
            )
            vp_local = result.vocals_path
            ip_local = result.instrumental_path
            meta_local = {
                "separator_used": result.separator_used,
                "lead_split_used": result.lead_split_used,
                "warnings": list(result.warnings),
            }
            karaoke_src_local = (
                result.karaoke_m4a_path
                if (result.karaoke_m4a_path and os.path.isfile(result.karaoke_m4a_path))
                else None
            )
            if karaoke_src_local and result.lead_split_used:
                ip_local = karaoke_src_local
            return vp_local, ip_local, karaoke_src_local, meta_local
        if separator == "karaoke":
            uvr_models_dir = os.path.join(models_base, "audio_separator")
            os.makedirs(uvr_models_dir, exist_ok=True)
            vp_local, ip_local = separate_stems_uvr(audio_path, work_dir, uvr_models_dir)
            return vp_local, ip_local, None, {"separator_used": "uvr_karaoke", "lead_split_used": False}
        vp_local, ip_local = separate_stems(audio_path, work_dir, device)
        return vp_local, ip_local, None, {"separator_used": "htdemucs", "lead_split_used": False}

    with tempfile.TemporaryDirectory(prefix="nightingale_") as work_dir:
        if gpu_semaphore is not None:
            with gpu_semaphore:
                vp, ip, karaoke_src, sep_meta = _run_gpu_sep(work_dir)
        else:
            vp, ip, karaoke_src, sep_meta = _run_gpu_sep(work_dir)

        _check_cancelled(cancel_event, "separation")
        resolved_key = key_resolver() if key_resolver is not None else key
        key_safe = sanitize_key(resolved_key)
        final_vocals = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
        final_instrumental = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")
        final_karaoke_m4a = os.path.join(output_dir, f"{file_hash}_karaoke_{key_safe}_{tempo_safe}.m4a")

        if karaoke_src:
            _atomic_copy_file(karaoke_src, final_karaoke_m4a)

        progress(51, "Saving stems to cache...")
        convert_to_mp3(vp, final_vocals)
        convert_to_mp3(ip, final_instrumental)
        sep_meta["key"] = resolved_key

    if free_gpu_fn:
        free_gpu_fn()

    return final_vocals, sep_meta


def _load_mono_16k(audio_path):
    """Decode an audio file to float32 16 kHz mono numpy array using ffmpeg."""
    import numpy as np
    from scipy.io import wavfile

    with tempfile.TemporaryDirectory(prefix="nightingale_16k_") as tmp_dir:
        wav_path = os.path.join(tmp_dir, "audio_16k.wav")
        run_ffmpeg(
            ["-y", "-i", audio_path, "-ac", "1", "-ar", "16000", "-f", "wav", wav_path],
            "16kHz mono decode",
        )
        _sr, data = wavfile.read(wav_path)
        arr = np.asarray(data, dtype=np.float32)
        if np.issubdtype(data.dtype, np.integer):
            arr = arr / float(np.iinfo(data.dtype).max)
        return arr


def transcribe_or_align(
    vocals_path,
    audio_path,
    device,
    *,
    model_name,
    beam_size=5,
    batch_size=16,
    engine="whisper",
    lyrics_path=None,
    language_override=None,
    pre_align_cleanup=None,
    pitch_ref=None,
    models_base=None,
    cancel_event=None,
    audio_ctx=None,
    gpu_semaphore=None,
):
    """Align provider lyrics directly when present, or fall back to ASR transcription."""
    model_mgr = ModelManager(models_base, cancel_event=cancel_event) if models_base else None

    def _get_vocals_16k():
        if audio_ctx is not None:
            return audio_ctx.get_vocals_16k(vocals_path)
        return _load_mono_16k(vocals_path)

    if lyrics_path and os.path.isfile(lyrics_path):
        print(f"[nightingale:LOG] Using pre-fetched lyrics: {lyrics_path}", flush=True)
        try:
            with open(lyrics_path, "r", encoding="utf-8") as f:
                lyrics_data = json.load(f)
        except (OSError, ValueError):
            lyrics_data = {}

        lines = [str(x) for x in (lyrics_data.get("lines") or [])]
        windows = lyrics_data.get("windows")

        align_backend = get_align_backend()
        if align_backend in ("mms", "wav2vec2") and lines and vocals_path and os.path.isfile(vocals_path):
            try:
                emit_stage_progress(
                    "alignment",
                    f"Aligning lyrics ({align_backend})...",
                    stage_pct=None,
                    indeterminate=True,
                )
                audio_16k = _get_vocals_16k()
                pitch_midi = None
                if isinstance(pitch_ref, dict):
                    pitch_midi = (pitch_ref.get("pitch") or {}).get("midi")
                if gpu_semaphore is not None:
                    with gpu_semaphore:
                        aligned = mms_align.align_lines_with_fallback(
                            lines,
                            audio_16k,
                            language=language_override or "en",
                            preferred_backend=align_backend,
                            line_windows=windows,
                            pitch_midi_50hz=pitch_midi,
                            device=device,
                            model_manager=model_mgr,
                        )
                else:
                    aligned = mms_align.align_lines_with_fallback(
                        lines,
                        audio_16k,
                        language=language_override or "en",
                        preferred_backend=align_backend,
                        line_windows=windows,
                        pitch_midi_50hz=pitch_midi,
                        device=device,
                        model_manager=model_mgr,
                    )
                emit_stage_progress(
                    "alignment",
                    f"Lyrics alignment complete ({aligned['backend_used']})",
                    stage_status="completed",
                    stage_pct=100.0,
                    indeterminate=False,
                )
                if isinstance(pitch_ref, dict) and aligned.get("notes"):
                    emit_stage_progress(
                        "scoring",
                        f"Finalizing {len(aligned['notes'])} pitch scoring notes...",
                        stage_status="completed",
                        stage_pct=100.0,
                        items_done=len(aligned["notes"]),
                        items_total=len(aligned["notes"]),
                        indeterminate=False,
                    )
                    pitch_ref["notes"] = aligned["notes"]
                    pitch_ref.setdefault("made", {})["aligner"] = aligned["backend_used"]
                return {
                    "language": language_override or "unknown",
                    "segments": aligned["segments"],
                    "source": "lyrics",
                    "align_backend": aligned["backend_used"],
                }
            except ModelDownloadCancelledError:
                raise
            except Exception as e:
                print(
                    f"[nightingale:LOG] {align_backend} alignment failed ({e}); "
                    "falling back to existing Nightingale aligner",
                    flush=True,
                )

        return align_lyrics(
            lyrics_path,
            vocals_path,
            device,
            model_name=model_name,
            language_override=language_override,
            pre_align_cleanup=pre_align_cleanup,
        )

    # No provider lyrics: try Qwen3-ASR fallback first, then fall back to Whisper / Parakeet.
    if vocals_path and os.path.isfile(vocals_path):
        try:
            audio_16k = _get_vocals_16k()
            if gpu_semaphore is not None:
                with gpu_semaphore:
                    qwen_tx = qwen_asr.transcribe_quiet_chunks(
                        audio_16k,
                        language=language_override,
                        device=device,
                        model_manager=model_mgr,
                    )
            else:
                qwen_tx = qwen_asr.transcribe_quiet_chunks(
                    audio_16k,
                    language=language_override,
                    device=device,
                    model_manager=model_mgr,
                )
            if qwen_tx is not None:
                return qwen_tx
        except ModelDownloadCancelledError:
            raise
        except qwen_asr.QwenAsrWeightLoadError as e:
            print(
                f"[nightingale:ERROR] Qwen3-ASR fallback aborted due to weight mismatch: {e}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as e:
            print(f"[nightingale:LOG] Qwen3-ASR transcription unavailable ({e}); using Whisper/Parakeet", flush=True)

    return transcribe_vocals(
        vocals_path,
        audio_path,
        device,
        model_name=model_name,
        beam_size=beam_size,
        batch_size=batch_size,
        engine=engine,
        language_override=language_override,
        pre_align_cleanup=pre_align_cleanup,
    )


def run_pipeline(
    audio_path,
    output_dir,
    file_hash,
    device,
    *,
    model_name="large-v3",
    beam_size=5,
    batch_size=16,
    separator="roformer_2stage",
    engine="whisper",
    lyrics_path=None,
    language_override=None,
    pre_align_cleanup=None,
    free_gpu_fn=None,
    skip_transcription=False,
    skip_separation=False,
    backing_vocals_in_karaoke=True,
    rmvpe_pitch_enabled=True,
    cancel_event=None,
):
    """Full analysis pipeline: parallel key+separation -> RMVPE pitch -> align/fallback ASR -> atomic save."""
    os.makedirs(output_dir, exist_ok=True)

    transcript_path = os.path.join(output_dir, f"{file_hash}_transcript.json")
    pitch_ref_path = os.path.join(output_dir, f"{file_hash}_pitch_ref.json")
    transcript_exists = os.path.isfile(transcript_path)

    align_backend = get_align_backend()
    lyrics_sha256 = _file_sha256(lyrics_path)
    existing_manifest = _load_cache_manifest(output_dir, file_hash)
    expected_manifest = _build_cache_manifest(
        separator=separator,
        backing_vocals_in_karaoke=backing_vocals_in_karaoke,
        align_backend=align_backend,
        lyrics_sha256=lyrics_sha256,
        rmvpe_pitch_enabled=rmvpe_pitch_enabled,
    )

    if transcript_exists and not skip_transcription:
        manifest_ok = _manifest_matches_full(existing_manifest, expected_manifest)
        pitch_ok = (not rmvpe_pitch_enabled) or os.path.isfile(pitch_ref_path)
        if manifest_ok and pitch_ok:
            progress(100, "Already analyzed, skipping")
            return

    _check_cancelled(cancel_event, "initializing")
    emit_stage_progress(
        "initializing",
        f"Using device: {device}",
        stage_pct=100.0,
        pct=2,
        indeterminate=False,
    )
    models_base = _models_base_dir(output_dir)
    gpu_semaphore = threading.Semaphore(1)
    audio_ctx = AudioContext()
    stems_cache_valid = _manifest_matches_stems(
        existing_manifest, separator, backing_vocals_in_karaoke
    )

    try:
        log_vram("phase:start")
        _check_cancelled(cancel_event, "initializing")
        tempo = 1.0
        vocals_path = None
        sep_meta = {"separator_used": separator, "lead_split_used": False}

        if skip_separation:
            detected_key = detect_key(audio_path)
        else:
            cached_key = existing_manifest.get("key") if (stems_cache_valid and existing_manifest) else None
            # Check if we already have cached stems under the manifest's key before spawning workers.
            cached_hit = False
            if cached_key:
                key_safe = sanitize_key(cached_key)
                tempo_safe = format_tempo(tempo)
                v_cand = os.path.join(output_dir, f"{file_hash}_vocals_{key_safe}_{tempo_safe}.mp3")
                i_cand = os.path.join(output_dir, f"{file_hash}_instrumental_{key_safe}_{tempo_safe}.mp3")
                if os.path.isfile(v_cand) and os.path.isfile(i_cand):
                    detected_key = cached_key
                    vocals_path, sep_meta = separate_and_cache(
                        audio_path,
                        output_dir,
                        file_hash,
                        separator,
                        device,
                        key=detected_key,
                        tempo=tempo,
                        free_gpu_fn=free_gpu_fn,
                        backing_vocals_in_karaoke=backing_vocals_in_karaoke,
                        cancel_event=cancel_event,
                        allow_stem_cache=True,
                        gpu_semaphore=gpu_semaphore,
                    )
                    cached_hit = True

            if not cached_hit:
                _check_cancelled(cancel_event, "separation")
                # Overlap CPU key detection with GPU stem separation in a bounded 2-worker pool.
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="nightingale-pipe") as pool:
                    key_future = pool.submit(detect_key, audio_path)
                    try:
                        vocals_path, sep_meta = separate_and_cache(
                            audio_path,
                            output_dir,
                            file_hash,
                            separator,
                            device,
                            key=None,
                            tempo=tempo,
                            free_gpu_fn=free_gpu_fn,
                            backing_vocals_in_karaoke=backing_vocals_in_karaoke,
                            cancel_event=cancel_event,
                            allow_stem_cache=stems_cache_valid,
                            gpu_semaphore=gpu_semaphore,
                            key_resolver=key_future.result,
                        )
                    except BaseException:
                        key_future.cancel()
                        raise
                    detected_key = sep_meta.get("key") or key_future.result()

            log_vram("phase:after_separation")

        pitch_ref = None
        if rmvpe_pitch_enabled and vocals_path and os.path.isfile(vocals_path):
            _check_cancelled(cancel_event, "pitch")
            try:
                vocals_16k = audio_ctx.get_vocals_16k(vocals_path)
                with gpu_semaphore:
                    pitch_ref = rmvpe_pitch.extract_pitch_reference(
                        vocals_path,
                        device=device,
                        models_dir=models_base,
                        lead_split=bool(sep_meta.get("lead_split_used", False)),
                        separator_used=str(sep_meta.get("separator_used", separator)),
                        model_manager=ModelManager(models_base, cancel_event=cancel_event),
                        audio_16k=vocals_16k,
                    )
                if free_gpu_fn:
                    free_gpu_fn()
            except ModelDownloadCancelledError:
                raise
            except Exception as e:
                print(f"[nightingale:LOG] RMVPE pitch extraction skipped: {e}", flush=True)
                pitch_ref = None

        if skip_transcription:
            transcript = {}
            if transcript_exists:
                try:
                    with open(transcript_path, "r", encoding="utf-8") as f:
                        transcript = json.load(f)
                except (OSError, ValueError) as e:
                    print(f"[nightingale:LOG] Failed to read provided transcript: {e}", flush=True)
            transcript["key"] = detected_key
            transcript["tempo"] = normalize_tempo(tempo)
            emit_stage_progress(
                "finalizing",
                "Writing transcript...",
                stage_pct=50.0,
                pct=98,
                indeterminate=False,
            )
            if pitch_ref is not None:
                _atomic_write_json(pitch_ref_path, pitch_ref)
            _atomic_write_json(transcript_path, transcript, indent=2)
            expected_manifest["key"] = detected_key
            _atomic_write_json(_manifest_path(output_dir, file_hash), expected_manifest)
            return

        _check_cancelled(cancel_event, "lyrics")
        transcript = transcribe_or_align(
            vocals_path,
            audio_path,
            device,
            model_name=model_name,
            beam_size=beam_size,
            batch_size=batch_size,
            engine=engine,
            lyrics_path=lyrics_path,
            language_override=language_override,
            pre_align_cleanup=pre_align_cleanup,
            pitch_ref=pitch_ref,
            models_base=models_base,
            cancel_event=cancel_event,
            audio_ctx=audio_ctx,
            gpu_semaphore=gpu_semaphore,
        )
        log_vram("phase:after_transcribe_or_align")

        if pitch_ref is not None:
            try:
                _atomic_write_json(pitch_ref_path, pitch_ref)
            except OSError as e:
                print(f"[nightingale:LOG] Failed to write pitch reference: {e}", flush=True)

        transcript["key"] = detected_key
        transcript["tempo"] = normalize_tempo(tempo)

        progress(95, "Writing transcript...")
        _atomic_write_json(transcript_path, transcript, indent=2)
        expected_manifest["key"] = detected_key
        _atomic_write_json(_manifest_path(output_dir, file_hash), expected_manifest)
    finally:
        hard_free_gpu("pipeline_end")
