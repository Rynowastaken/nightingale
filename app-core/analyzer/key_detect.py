"""Lightweight vectorized key detection for pitch-class output (e.g. C, F#m)."""

from __future__ import annotations

import numpy as np

from audio import ALIGNMENT_SAMPLE_RATE

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
KRUMHANSL_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KRUMHANSL_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_FRAME = 4096
_HOP = 1024
_CHROMA_MATRIX_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _chroma_matrix(frame: int, sr: int) -> np.ndarray:
    key = (frame, sr)
    mat = _CHROMA_MATRIX_CACHE.get(key)
    if mat is not None:
        return mat
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    mat = np.zeros((12, freqs.shape[0]), dtype=np.float64)
    mask = (freqs >= 40.0) & (freqs <= 5000.0)
    valid_idx = np.nonzero(mask)[0]
    if valid_idx.size > 0:
        midi = np.rint(69.0 + 12.0 * np.log2(freqs[valid_idx] / 440.0)).astype(np.int64)
        pcs = midi % 12
        mat[pcs, valid_idx] = 1.0
    _CHROMA_MATRIX_CACHE[key] = mat
    return mat


def _pc_profile(audio: np.ndarray, sr: int = ALIGNMENT_SAMPLE_RATE) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float64).reshape(-1)
    if samples.shape[0] < _FRAME:
        return np.zeros(12, dtype=np.float64)

    n_frames = 1 + (samples.shape[0] - _FRAME) // _HOP
    strides = (samples.strides[0] * _HOP, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, _FRAME), strides=strides)
    win = np.hanning(_FRAME)
    chroma_mat = _chroma_matrix(_FRAME, sr)

    chroma = np.zeros(12, dtype=np.float64)
    # Process in bounded frame batches to keep peak RAM small.
    batch = 256
    for start in range(0, n_frames, batch):
        chunk = frames[start : start + batch] * win
        mags = np.abs(np.fft.rfft(chunk, axis=1))
        chroma += chroma_mat @ mags.sum(axis=0)

    total = float(chroma.sum())
    if total > 0.0:
        chroma /= total
    return chroma


def detect_key_from_audio(audio: np.ndarray, sr: int = ALIGNMENT_SAMPLE_RATE) -> str:
    if audio is None or len(audio) == 0:
        return "C"
    profile = _pc_profile(audio, sr=sr)
    if profile.sum() <= 0.0:
        return "C"

    best_score = float("-inf")
    best_key = "C"
    for i, note in enumerate(NOTE_NAMES):
        score_major = float(np.dot(profile, np.roll(KRUMHANSL_MAJOR, i)))
        if score_major > best_score:
            best_score = score_major
            best_key = note
        score_minor = float(np.dot(profile, np.roll(KRUMHANSL_MINOR, i)))
        if score_minor > best_score:
            best_score = score_minor
            best_key = f"{note}m"
    return best_key


def detect_key(audio_path: str) -> str:
    try:
        import whisperx

        audio = whisperx.load_audio(audio_path)
        return detect_key_from_audio(audio)
    except Exception:
        return "C"
