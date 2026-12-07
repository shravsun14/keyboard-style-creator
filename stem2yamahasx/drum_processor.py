"""Drum stem onset detection, spectral clustering, smart tail one-shot mastering, and MIDI mapping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.preprocessing import StandardScaler

from .audio_utils import load_audio_mono, quantize_time, scale_velocities, trim_to_bar_range
from .config import (
    BEATS_PER_BAR,
    FADE_MS,
    SAMPLE_RATE,
    SILENCE_THRESHOLD_DB,
    TARGET_PEAK_LINEAR,
    YAMAHA_DRUM_MAP,
)


@dataclass
class DrumHitEvent:
    """A single detected and quantized drum hit."""

    time_sec: float
    midi_note: int
    velocity: int
    cluster_id: int


@dataclass
class DrumClusterInfo:
    """Metadata, source hit bounds, and exported sample path for one sorted drum cluster."""

    cluster_id: int
    midi_note: int
    note_name: str
    filename: str
    filepath: str
    centroid_hz: float
    hit_count: int
    best_start_sample: int
    best_next_sample: int
    clean_gap_ms: float


@dataclass
class DrumProcessResult:
    """Complete output from processing a drum stem."""

    events: list[DrumHitEvent]
    clusters: list[DrumClusterInfo]
    total_detected_hits: int
    loop_duration_sec: float
    trimmed_audio: np.ndarray


def _apply_linear_fade_in(audio: np.ndarray, sr: int, fade_ms: float = FADE_MS) -> np.ndarray:
    """Apply a short linear fade-in to prevent start clicks."""
    out = audio.copy()
    fade_samples = min(int(round(fade_ms * 0.001 * sr)), len(out) // 4)
    if fade_samples > 1:
        out[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    return out


def _apply_linear_fades(audio: np.ndarray, sr: int, fade_ms: float = FADE_MS) -> np.ndarray:
    """Apply short linear fade-in and fade-out to prevent clicks."""
    out = _apply_linear_fade_in(audio, sr, fade_ms=fade_ms)
    fade_samples = min(int(round(fade_ms * 0.001 * sr)), len(out) // 2)
    if fade_samples > 1:
        out[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    return out


def _make_decay_envelope(length: int, curve: str = "Cosine") -> np.ndarray:
    """Create a smooth 1.0 -> 0.0 decay envelope ('Cosine' or 'Exponential')."""
    if length <= 1:
        return np.ones(length, dtype=np.float32)
    x = np.linspace(0.0, 1.0, length, dtype=np.float32)
    if curve == "Exponential":
        env = np.exp(-5.0 * x).astype(np.float32)
        # Taper final 5% to exact 0.0 so there is no DC step at the end
        taper = max(2, length // 20)
        env[-taper:] *= np.linspace(1.0, 0.0, taper, dtype=np.float32)
        return env
    # Default: smooth raised-cosine half-period
    return (0.5 * (1.0 + np.cos(np.pi * x))).astype(np.float32)


def _extract_slice_features(slice_audio: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Extract spectral, band-energy, and MFCC features for a drum hit slice."""
    n_fft = 2048
    padded = slice_audio
    if len(padded) < n_fft:
        padded = np.pad(padded, (0, n_fft - len(padded)))

    hop_length = 512
    stft_mag = np.abs(librosa.stft(padded, n_fft=n_fft, hop_length=hop_length))
    power_spec = stft_mag ** 2

    centroid = float(np.mean(librosa.feature.spectral_centroid(S=stft_mag, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr)))
    rolloff = float(np.mean(librosa.feature.spectral_rolloff(S=stft_mag, sr=sr)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(padded, frame_length=n_fft, hop_length=hop_length)))

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mean_power = np.mean(power_spec, axis=1)
    total_power = float(np.sum(mean_power)) + 1e-12

    low_energy = float(np.sum(mean_power[(freqs >= 20.0) & (freqs < 150.0)])) / total_power
    mid_energy = float(np.sum(mean_power[(freqs >= 150.0) & (freqs < 2000.0)])) / total_power
    high_energy = float(np.sum(mean_power[freqs >= 2000.0])) / total_power

    mfccs = librosa.feature.mfcc(
        S=librosa.power_to_db(power_spec + 1e-10),
        sr=sr,
        n_mfcc=13,
    )
    mfcc_means = np.mean(mfccs, axis=1)

    features = np.concatenate([
        np.array([centroid, bandwidth, rolloff, zcr, low_energy, mid_energy, high_energy], dtype=np.float64),
        mfcc_means.astype(np.float64),
    ])
    return features, centroid


def _score_master_candidate(
    slice_audio: np.ndarray,
    gap_samples: int,
    max_decay_samples: int,
    sr: int,
) -> float:
    """Score a hit for master selection, prioritizing longest clean gap and isolation."""
    peak = float(np.max(np.abs(slice_audio)))
    if peak <= 1e-6:
        return 0.0

    attack_len = min(len(slice_audio), max(1, int(0.04 * sr)))
    tail_len = min(len(slice_audio), max(1, int(0.05 * sr)))
    attack_rms = float(np.sqrt(np.mean(slice_audio[:attack_len] ** 2)))
    tail_rms = float(np.sqrt(np.mean(slice_audio[-tail_len:] ** 2)))
    isolation = attack_rms / (tail_rms + 1e-5)

    effective_gap_sec = min(gap_samples, max_decay_samples) / sr
    return (effective_gap_sec + 0.05) * (peak ** 0.5) * (1.0 + 0.2 * min(10.0, isolation))


def render_master_oneshot(
    audio: np.ndarray,
    start_sample: int,
    next_sample: int,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str = "Cosine",
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Extract and master a one-shot with smart tail windowing and smooth decay."""
    max_decay_samples = max(int(0.03 * sr), int(round(max_decay_ms * 0.001 * sr)))
    end_sample = min(len(audio), start_sample + max_decay_samples)
    raw_slice = audio[start_sample:end_sample].copy()
    if len(raw_slice) == 0:
        return np.zeros(int(0.05 * sr), dtype=np.float32)

    raw_slice = _apply_linear_fade_in(raw_slice, sr, fade_ms=FADE_MS)
    gap_samples = max(0, next_sample - start_sample)
    release_samples = max(int(0.015 * sr), int(round(tail_release_ms * 0.001 * sr)))

    if gap_samples < len(raw_slice):
        # Next onset arrives before max_decay_ms: start smooth tail decay right before it
        # so the body rings out naturally while attenuating bleed from the next transient.
        env_start = max(int(0.015 * sr), gap_samples - int(0.005 * sr))
        env_len = min(release_samples, len(raw_slice) - env_start)
        if env_len > 1:
            raw_slice[env_start : env_start + env_len] *= _make_decay_envelope(env_len, decay_curve)
            raw_slice = raw_slice[: env_start + env_len]
    else:
        # Clean gap: apply smooth release fade across the tail
        env_len = min(release_samples, max(2, len(raw_slice) // 2))
        env_start = len(raw_slice) - env_len
        raw_slice[env_start:] *= _make_decay_envelope(env_len, decay_curve)

    # Trim trailing silence below -50 dB relative to peak
    peak = float(np.max(np.abs(raw_slice)))
    if peak > 1e-8:
        threshold = peak * (10 ** (SILENCE_THRESHOLD_DB / 20.0))
        above = np.where(np.abs(raw_slice) >= threshold)[0]
        if len(above) > 0:
            trim_end = min(len(raw_slice), int(above[-1]) + int(0.010 * sr))
            raw_slice = raw_slice[:trim_end]

    # Ensure clean 5ms fade-out at the very end and peak-normalize to -0.3 dBFS
    fade_out_len = min(int(round(FADE_MS * 0.001 * sr)), len(raw_slice) // 4)
    if fade_out_len > 1:
        raw_slice[-fade_out_len:] *= np.linspace(1.0, 0.0, fade_out_len, dtype=np.float32)

    new_peak = float(np.max(np.abs(raw_slice)))
    if new_peak > 1e-8:
        raw_slice = raw_slice * (TARGET_PEAK_LINEAR / new_peak)
    return np.clip(raw_slice, -1.0, 1.0).astype(np.float32)


def rerender_cluster_oneshots(
    trimmed_audio: np.ndarray,
    clusters: list[DrumClusterInfo],
    export_kit_dir: str | Path,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str,
) -> list[DrumClusterInfo]:
    """Re-render all cluster one-shot WAVs using updated decay/release settings."""
    kit_dir = Path(export_kit_dir)
    kit_dir.mkdir(parents=True, exist_ok=True)
    for cl in clusters:
        mastered = render_master_oneshot(
            audio=trimmed_audio,
            start_sample=cl.best_start_sample,
            next_sample=cl.best_next_sample,
            max_decay_ms=max_decay_ms,
            tail_release_ms=tail_release_ms,
            decay_curve=decay_curve,
            sr=SAMPLE_RATE,
        )
        sf.write(cl.filepath, mastered, SAMPLE_RATE, subtype="PCM_16")
    return clusters


def process_drum_stem(
    drum_wav_path: str,
    bpm: float,
    target_bars: int,
    export_kit_dir: str | Path,
    n_clusters: int = 6,
    clustering_method: str = "Agglomerative",
    max_decay_ms: float = 500.0,
    tail_release_ms: float = 200.0,
    decay_curve: str = "Cosine",
    quantize_grid: str = "1/16",
    start_bar: int = 0,
    end_bar: int = 0,
) -> DrumProcessResult:
    """Process an isolated drum stem into mastered YEM one-shots and MIDI hit events."""
    audio = load_audio_mono(drum_wav_path, sr=SAMPLE_RATE)
    audio = trim_to_bar_range(audio, bpm=bpm, start_bar=start_bar, end_bar=end_bar, sr=SAMPLE_RATE)

    if len(audio) < int(0.05 * SAMPLE_RATE):
        raise ValueError("Drum audio is too short to analyze.")

    onset_samples = librosa.onset.onset_detect(
        y=audio,
        sr=SAMPLE_RATE,
        backtrack=True,
        units="samples",
    )
    if len(onset_samples) == 0:
        raise ValueError("No drum transients were detected in the provided drum stem.")

    max_decay_samples = int(round(max_decay_ms * 0.001 * SAMPLE_RATE))
    analysis_slices: list[np.ndarray] = []
    valid_onsets: list[int] = []
    next_onsets: list[int] = []

    for i, start_sample in enumerate(onset_samples):
        next_start = int(onset_samples[i + 1]) if i + 1 < len(onset_samples) else len(audio)
        analysis_end = min(next_start, int(start_sample) + max_decay_samples, len(audio))
        if analysis_end - int(start_sample) < int(0.015 * SAMPLE_RATE):
            continue
        raw_slice = audio[int(start_sample):analysis_end]
        if float(np.max(np.abs(raw_slice))) < 1e-4:
            continue
        analysis_slices.append(_apply_linear_fades(raw_slice, SAMPLE_RATE, fade_ms=FADE_MS))
        valid_onsets.append(int(start_sample))
        next_onsets.append(next_start)

    if not analysis_slices:
        raise ValueError("No valid drum hits remained after slicing.")

    feature_rows = []
    centroids = []
    for sl in analysis_slices:
        feat, cent = _extract_slice_features(sl, SAMPLE_RATE)
        feature_rows.append(feat)
        centroids.append(cent)

    feature_matrix = StandardScaler().fit_transform(np.vstack(feature_rows))
    effective_k = max(1, min(int(n_clusters), len(analysis_slices), len(YAMAHA_DRUM_MAP)))

    if effective_k == 1:
        raw_labels = np.zeros(len(analysis_slices), dtype=int)
    elif clustering_method == "K-Means":
        raw_labels = KMeans(n_clusters=effective_k, n_init=10, random_state=42).fit_predict(feature_matrix)
    else:
        raw_labels = AgglomerativeClustering(n_clusters=effective_k).fit_predict(feature_matrix)

    # Sort clusters from lowest mean spectral centroid to highest
    cluster_mean_centroids = []
    for cid in range(effective_k):
        idxs = [i for i, lbl in enumerate(raw_labels) if lbl == cid]
        mean_cent = float(np.mean([centroids[i] for i in idxs]))
        cluster_mean_centroids.append((cid, mean_cent, idxs))

    cluster_mean_centroids.sort(key=lambda item: item[1])

    kit_dir = Path(export_kit_dir)
    kit_dir.mkdir(parents=True, exist_ok=True)
    for old_wav in kit_dir.glob("*.wav"):
        old_wav.unlink()

    raw_to_sorted: dict[int, int] = {}
    cluster_infos: list[DrumClusterInfo] = []

    for sorted_idx, (orig_cid, mean_cent, idxs) in enumerate(cluster_mean_centroids):
        raw_to_sorted[orig_cid] = sorted_idx
        midi_note, note_name = YAMAHA_DRUM_MAP[sorted_idx]
        filename = f"{midi_note}_{note_name}_Hit{sorted_idx + 1}.wav"
        filepath = kit_dir / filename

        best_idx = max(
            idxs,
            key=lambda idx: _score_master_candidate(
                analysis_slices[idx],
                next_onsets[idx] - valid_onsets[idx],
                max_decay_samples,
                SAMPLE_RATE,
            ),
        )
        best_start = valid_onsets[best_idx]
        best_next = next_onsets[best_idx]
        clean_gap_ms = ((best_next - best_start) / SAMPLE_RATE) * 1000.0

        mastered = render_master_oneshot(
            audio=audio,
            start_sample=best_start,
            next_sample=best_next,
            max_decay_ms=max_decay_ms,
            tail_release_ms=tail_release_ms,
            decay_curve=decay_curve,
            sr=SAMPLE_RATE,
        )
        sf.write(str(filepath), mastered, SAMPLE_RATE, subtype="PCM_16")

        cluster_infos.append(
            DrumClusterInfo(
                cluster_id=sorted_idx,
                midi_note=midi_note,
                note_name=note_name,
                filename=filename,
                filepath=str(filepath),
                centroid_hz=mean_cent,
                hit_count=len(idxs),
                best_start_sample=best_start,
                best_next_sample=best_next,
                clean_gap_ms=clean_gap_ms,
            )
        )

    peaks = np.array([float(np.max(np.abs(sl))) for sl in analysis_slices], dtype=np.float64)
    velocities = scale_velocities(peaks)

    bar_sec = BEATS_PER_BAR * 60.0 / bpm
    loop_duration_sec = target_bars * bar_sec

    dedup_map: dict[tuple[float, int], DrumHitEvent] = {}
    for i, start_sample in enumerate(valid_onsets):
        raw_time = start_sample / SAMPLE_RATE
        q_time = quantize_time(raw_time, bpm=bpm, grid=quantize_grid)
        if q_time >= loop_duration_sec - 1e-4:
            continue

        sorted_cid = raw_to_sorted[int(raw_labels[i])]
        midi_note = YAMAHA_DRUM_MAP[sorted_cid][0]
        vel = velocities[i]
        key = (round(q_time, 6), midi_note)
        if key not in dedup_map or vel > dedup_map[key].velocity:
            dedup_map[key] = DrumHitEvent(
                time_sec=q_time,
                midi_note=midi_note,
                velocity=vel,
                cluster_id=sorted_cid,
            )

    events = sorted(dedup_map.values(), key=lambda e: (e.time_sec, e.midi_note))
    return DrumProcessResult(
        events=events,
        clusters=cluster_infos,
        total_detected_hits=len(analysis_slices),
        loop_duration_sec=loop_duration_sec,
        trimmed_audio=audio,
    )
