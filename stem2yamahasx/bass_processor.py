"""Optional bass stem pitch tracking, quantization, transposition, and auto-looping."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from .audio_utils import load_audio_mono, quantize_time, scale_velocities, trim_to_bar_range
from .config import BEATS_PER_BAR, SAMPLE_RATE


@dataclass
class BassNoteEvent:
    """A single quantized, transposed bass MIDI note."""

    start_sec: float
    duration_sec: float
    midi_note: int
    velocity: int


@dataclass
class BassProcessResult:
    """Complete output from processing an optional bass stem."""

    events: list[BassNoteEvent]
    source_bars: int
    target_bars: int


def process_bass_stem(
    bass_wav_path: str,
    bpm: float,
    target_bars: int,
    quantize_grid: str = "1/16",
    transpose_semitones: int = 0,
    start_bar: int = 0,
    end_bar: int = 0,
) -> BassProcessResult:
    """Extract, quantize, transpose, and auto-loop a monophonic bassline."""
    audio = load_audio_mono(bass_wav_path, sr=SAMPLE_RATE)
    audio = trim_to_bar_range(audio, bpm=bpm, start_bar=start_bar, end_bar=end_bar, sr=SAMPLE_RATE)

    if len(audio) < int(0.05 * SAMPLE_RATE):
        raise ValueError("Bass audio is too short to analyze.")

    effective_grid = quantize_grid if quantize_grid in ("1/16", "1/32") else "1/16"
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0 if effective_grid == "1/16" else beat_sec / 8.0
    bar_sec = BEATS_PER_BAR * beat_sec

    hop_length = 512
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=float(librosa.note_to_hz("E1")),
        fmax=float(librosa.note_to_hz("G3")),
        sr=SAMPLE_RATE,
        frame_length=4096,
        hop_length=hop_length,
    )

    onset_samples = librosa.onset.onset_detect(
        y=audio,
        sr=SAMPLE_RATE,
        backtrack=True,
        units="samples",
    )
    if len(onset_samples) == 0:
        onset_samples = np.array([0], dtype=int)

    raw_notes: list[tuple[float, float, int, float]] = []
    for i, start_sample in enumerate(onset_samples):
        end_sample = int(onset_samples[i + 1]) if i + 1 < len(onset_samples) else len(audio)
        if end_sample - int(start_sample) < int(0.03 * SAMPLE_RATE):
            continue

        segment = audio[int(start_sample):end_sample]
        peak = float(np.max(np.abs(segment)))
        if peak < 1e-4:
            continue

        start_frame = int(librosa.samples_to_frames(int(start_sample), hop_length=hop_length))
        end_frame = max(start_frame + 1, int(librosa.samples_to_frames(end_sample, hop_length=hop_length)))
        seg_f0 = f0[start_frame:end_frame]
        seg_voiced = voiced_flag[start_frame:end_frame]

        valid_hz = seg_f0[(seg_voiced) & (~np.isnan(seg_f0))]
        if len(valid_hz) == 0:
            continue

        median_hz = float(np.median(valid_hz))
        midi_pitch = int(round(librosa.hz_to_midi(median_hz))) + int(transpose_semitones)
        midi_pitch = int(np.clip(midi_pitch, 0, 127))

        raw_start = int(start_sample) / SAMPLE_RATE
        raw_dur = (end_sample - int(start_sample)) / SAMPLE_RATE
        raw_notes.append((raw_start, raw_dur, midi_pitch, peak))

    if not raw_notes:
        raise ValueError("No pitched bass notes were detected in the provided bass stem.")

    peaks = np.array([n[3] for n in raw_notes], dtype=np.float64)
    velocities = scale_velocities(peaks)

    clip_duration_sec = len(audio) / SAMPLE_RATE
    source_bars = max(1, int(round(clip_duration_sec / bar_sec)))
    source_loop_sec = source_bars * bar_sec

    quantized_base: list[BassNoteEvent] = []
    for idx, (raw_start, raw_dur, midi_pitch, _) in enumerate(raw_notes):
        q_start = quantize_time(raw_start, bpm=bpm, grid=effective_grid)
        if q_start >= source_loop_sec - 1e-4:
            continue

        q_dur = max(step_sec, quantize_time(raw_dur, bpm=bpm, grid=effective_grid))
        if q_start + q_dur > source_loop_sec:
            q_dur = max(step_sec * 0.5, source_loop_sec - q_start)

        quantized_base.append(
            BassNoteEvent(
                start_sec=q_start,
                duration_sec=q_dur,
                midi_note=midi_pitch,
                velocity=velocities[idx],
            )
        )

    # Enforce monophonic non-overlapping notes in the base loop
    quantized_base.sort(key=lambda n: n.start_sec)
    cleaned_base: list[BassNoteEvent] = []
    for i, note in enumerate(quantized_base):
        if i + 1 < len(quantized_base):
            next_start = quantized_base[i + 1].start_sec
            if abs(next_start - note.start_sec) < 1e-5:
                continue
            max_dur = max(step_sec * 0.5, next_start - note.start_sec)
            note.duration_sec = min(note.duration_sec, max_dur)
        cleaned_base.append(note)

    # Auto-loop / tile to match target_bars
    target_loop_sec = target_bars * bar_sec
    tiled_events: list[BassNoteEvent] = []
    tile_idx = 0
    while tile_idx * source_loop_sec < target_loop_sec - 1e-4:
        offset = tile_idx * source_loop_sec
        for note in cleaned_base:
            t_start = offset + note.start_sec
            if t_start >= target_loop_sec - 1e-4:
                continue
            t_dur = min(note.duration_sec, target_loop_sec - t_start)
            if t_dur <= 1e-4:
                continue
            tiled_events.append(
                BassNoteEvent(
                    start_sec=t_start,
                    duration_sec=t_dur,
                    midi_note=note.midi_note,
                    velocity=note.velocity,
                )
            )
        tile_idx += 1

    return BassProcessResult(
        events=tiled_events,
        source_bars=source_bars,
        target_bars=target_bars,
    )
