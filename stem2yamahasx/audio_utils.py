"""Shared audio loading, trimming, velocity scaling, and quantization helpers."""

from __future__ import annotations

import librosa
import numpy as np
import soundfile as sf

from .config import BEATS_PER_BAR, MAX_VELOCITY, MIN_VELOCITY, SAMPLE_RATE


def load_audio_mono(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as a float32 mono array at the target sample rate."""
    data, file_sr = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1)
    if file_sr != sr:
        mono = librosa.resample(mono, orig_sr=file_sr, target_sr=sr)
    return np.asarray(mono, dtype=np.float32)


def trim_to_bar_range(
    audio: np.ndarray,
    bpm: float,
    start_bar: int = 0,
    end_bar: int = 0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Trim audio to an optional 1-indexed [start_bar, end_bar] range.

    If start_bar <= 0 and end_bar <= 0, returns the full audio.
    """
    if start_bar <= 0 and end_bar <= 0:
        return audio

    bar_samples = int(round((BEATS_PER_BAR * 60.0 / bpm) * sr))
    start_idx = max(0, (start_bar - 1) * bar_samples) if start_bar > 0 else 0
    end_idx = min(len(audio), end_bar * bar_samples) if end_bar > 0 else len(audio)

    if end_idx <= start_idx:
        raise ValueError(
            f"Invalid bar range ({start_bar} to {end_bar}): resulting audio is empty."
        )
    return audio[start_idx:end_idx]


def quantize_time(time_sec: float, bpm: float, grid: str) -> float:
    """Quantize a timestamp in seconds to 'Off', '1/16', or '1/32' grid."""
    if grid == "Off":
        return max(0.0, time_sec)

    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0 if grid == "1/16" else beat_sec / 8.0
    return max(0.0, round(time_sec / step_sec) * step_sec)


def scale_velocities(peaks: np.ndarray) -> list[int]:
    """Scale peak amplitudes cleanly into [MIN_VELOCITY, MAX_VELOCITY]."""
    if len(peaks) == 0:
        return []
    max_peak = float(np.max(peaks))
    min_peak = float(np.min(peaks))
    if max_peak <= 0.0 or np.isclose(max_peak, min_peak):
        return [MAX_VELOCITY] * len(peaks)

    norm = (peaks - min_peak) / (max_peak - min_peak)
    # Slight square-root curve preserves punch while keeping dynamics natural
    curved = np.sqrt(norm)
    scaled = MIN_VELOCITY + curved * (MAX_VELOCITY - MIN_VELOCITY)
    return [int(np.clip(round(v), MIN_VELOCITY, MAX_VELOCITY)) for v in scaled]
