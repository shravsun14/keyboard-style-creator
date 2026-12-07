"""Stage 1: Tempo, downbeat alignment, root key/scale detection, and time-stretching."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .config import SAMPLE_RATE

# Krumhansl-Schmuckler key profiles
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_TO_PC = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5,
    "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11,
}


def parse_song_key_to_transpose(song_key: str) -> tuple[str, str, int] | None:
    """Parse a human key string like 'D Minor' or 'F# Major' into (root, mode, semitones_to_c)."""
    text = (song_key or "").strip()
    if not text or text.lower().startswith("auto"):
        return None
    parts = text.split()
    root_raw = parts[0].upper()
    mode = "minor" if (len(parts) > 1 and "min" in parts[1].lower()) else "major"
    if root_raw not in _NOTE_TO_PC:
        return None
    pc = _NOTE_TO_PC[root_raw]
    shift = -pc
    if shift < -6:
        shift += 12
    elif shift > 6:
        shift -= 12
    return _PITCH_NAMES[pc], mode, shift


@dataclass
class TrackAnalysis:
    """Detected tempo, downbeat, and key metadata for an audio track."""

    bpm: float
    downbeat_sec: float
    root_name: str
    mode: str  # "major" or "minor"
    semitones_to_c: int

    @property
    def key_label(self) -> str:
        suffix = "maj" if self.mode == "major" else "min"
        return f"{self.root_name}{suffix}"


def detect_tempo_and_downbeat(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[float, float]:
    """Detect BPM and the first strong beat timestamp in seconds."""
    if len(audio) < sr:
        return 120.0, 0.0

    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
    tempo_raw, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    bpm = float(np.atleast_1d(tempo_raw)[0])
    if bpm <= 20.0 or np.isnan(bpm):
        bpm = 120.0

    # Normalize half/double-time outliers into practical arranger range 65..175 BPM
    while bpm < 65.0:
        bpm *= 2.0
    while bpm > 175.0:
        bpm *= 0.5

    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    downbeat_sec = float(beat_times[0]) if len(beat_times) > 0 else 0.0
    # Only snap if first beat is within the first 2 seconds
    if downbeat_sec > 2.0:
        downbeat_sec = 0.0
    return round(bpm, 2), downbeat_sec


def detect_root_key(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str, str, int]:
    """Detect musical root key & mode using Krumhansl-Schmuckler chroma correlation."""
    if len(audio) < sr // 2:
        return "C", "minor", 0

    # Downsample slice for fast chroma analysis (up to 60s from middle of track)
    max_samples = 60 * sr
    if len(audio) > max_samples:
        mid = len(audio) // 2
        segment = audio[mid - max_samples // 2 : mid + max_samples // 2]
    else:
        segment = audio

    chroma = librosa.feature.chroma_cqt(y=segment, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    if float(np.sum(chroma_mean)) <= 1e-8:
        return "C", "minor", 0

    best_corr = -np.inf
    best_pc = 0
    best_mode = "minor"

    for pc in range(12):
        maj_rot = np.roll(_MAJOR_PROFILE, pc)
        min_rot = np.roll(_MINOR_PROFILE, pc)
        corr_maj = float(np.corrcoef(chroma_mean, maj_rot)[0, 1])
        corr_min = float(np.corrcoef(chroma_mean, min_rot)[0, 1])
        if corr_maj > best_corr:
            best_corr = corr_maj
            best_pc = pc
            best_mode = "major"
        if corr_min > best_corr:
            best_corr = corr_min
            best_pc = pc
            best_mode = "minor"

    # Shortest signed semitone shift to C (pc == 0)
    shift = -best_pc
    if shift < -6:
        shift += 12
    elif shift > 6:
        shift -= 12

    return _PITCH_NAMES[best_pc], best_mode, shift


def analyze_track(audio: np.ndarray, sr: int = SAMPLE_RATE, override_bpm: float | None = None) -> TrackAnalysis:
    """Run tempo, downbeat, and key detection on a mono audio array."""
    detected_bpm, downbeat_sec = detect_tempo_and_downbeat(audio, sr=sr)
    bpm = float(override_bpm) if (override_bpm and override_bpm > 0) else detected_bpm
    root_name, mode, shift = detect_root_key(audio, sr=sr)
    return TrackAnalysis(
        bpm=bpm,
        downbeat_sec=downbeat_sec,
        root_name=root_name,
        mode=mode,
        semitones_to_c=shift,
    )


def align_and_stretch_audio(
    audio: np.ndarray,
    downbeat_sec: float,
    src_bpm: float,
    target_bpm: float,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Trim pre-roll to downbeat and time-stretch to match target_bpm."""
    start_idx = max(0, int(round(downbeat_sec * sr)))
    aligned = audio[start_idx:] if start_idx < len(audio) - sr else audio
    if src_bpm > 0 and target_bpm > 0 and abs(src_bpm - target_bpm) > 0.25:
        rate = float(target_bpm) / float(src_bpm)
        aligned = librosa.effects.time_stretch(aligned.astype(np.float32), rate=rate)
    return np.asarray(aligned, dtype=np.float32)
