"""Stage 3: Multi-channel audio-to-MIDI transcription for Yamaha Channels 11-16."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import librosa
import numpy as np
import soundfile as sf

from .audio_utils import quantize_time
from .config import (
    CH_BASS,
    CH_CHD1,
    CH_CHD2,
    CH_PAD,
    CH_PHR1,
    CH_PHR2,
    SAMPLE_RATE,
    STYLE_VEL_MAX,
    STYLE_VEL_MIN,
)


@dataclass
class MidiNoteEvent:
    """Generic MIDI note event on any Yamaha Style channel (0-indexed 8..15)."""

    channel: int
    start_sec: float
    duration_sec: float
    midi_note: int
    velocity: int


def _normalize_style_velocity(raw_vel: int) -> int:
    """Normalize raw MIDI velocity [1..127] into Yamaha style range [85..110]."""
    norm = np.clip(raw_vel / 127.0, 0.0, 1.0)
    return int(round(STYLE_VEL_MIN + norm * (STYLE_VEL_MAX - STYLE_VEL_MIN)))


def _enforce_bass_octave(midi_note: int) -> int:
    """Keep bass notes >= C1 (MIDI 36) and <= G3 (MIDI 55) so Yamaha bass voices never drop out."""
    while midi_note < 36:
        midi_note += 12
    while midi_note > 55:
        midi_note -= 12
    return midi_note


def _transcribe_with_basic_pitch(audio: np.ndarray, sr: int) -> list[tuple[float, float, int, int]] | None:
    """Run Spotify basic-pitch if installed; return list of (start, dur, pitch, vel) or None."""
    try:
        from basic_pitch.inference import predict  # type: ignore[import-not-found]
    except ImportError:
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        sf.write(tmp.name, audio.astype(np.float32), sr, subtype="PCM_16")
        try:
            _, _, note_events = predict(tmp.name)
        except Exception:
            return None

    # basic_pitch returns (start_time_s, end_time_s, pitch_midi, amplitude, pitch_bends)
    out: list[tuple[float, float, int, int]] = []
    for item in note_events:
        start_s = float(item[0])
        end_s = float(item[1])
        pitch = int(item[2])
        amp = float(item[3])
        dur = max(0.05, end_s - start_s)
        vel = int(np.clip(round(amp * 127.0), 30, 127))
        out.append((start_s, dur, pitch, vel))
    return out


def _transcribe_fallback_librosa(
    audio: np.ndarray,
    sr: int,
    monophonic: bool = False,
    fmin_note: str = "E1",
    fmax_note: str = "C6",
    bpm: float = 120.0,
) -> list[tuple[float, float, int, int]]:
    """Musical, noise-gated librosa pitch & chord fallback when basic-pitch is unavailable."""
    if len(audio) < int(0.05 * sr) or float(np.max(np.abs(audio))) < 1e-4:
        return []

    hop_length = 512
    rms_env = librosa.feature.rms(y=audio, hop_length=hop_length)[0]
    p90_rms = float(np.percentile(rms_env, 90)) if len(rms_env) > 0 else 0.0
    gate_rms = max(0.005, 0.15 * p90_rms)

    fmin_hz = float(librosa.note_to_hz(fmin_note))
    fmax_hz = float(librosa.note_to_hz(fmax_note))

    if monophonic:
        onset_samples = librosa.onset.onset_detect(y=audio, sr=sr, backtrack=True, units="samples")
        if len(onset_samples) == 0:
            onset_samples = np.array([0], dtype=int)

        f0, voiced, voiced_probs = librosa.pyin(
            audio,
            fmin=fmin_hz,
            fmax=fmax_hz,
            sr=sr,
            frame_length=4096,
            hop_length=hop_length,
        )
        notes: list[tuple[float, float, int, int]] = []
        for i, s_idx in enumerate(onset_samples):
            e_idx = int(onset_samples[i + 1]) if i + 1 < len(onset_samples) else len(audio)
            if e_idx - int(s_idx) < int(0.05 * sr):
                continue
            seg = audio[int(s_idx):e_idx]
            seg_rms = float(np.sqrt(np.mean(seg ** 2)))
            if seg_rms < gate_rms:
                continue
            sf0 = int(librosa.samples_to_frames(int(s_idx), hop_length=hop_length))
            ef0 = max(sf0 + 1, int(librosa.samples_to_frames(e_idx, hop_length=hop_length)))
            mask = voiced[sf0:ef0] & (~np.isnan(f0[sf0:ef0])) & (voiced_probs[sf0:ef0] >= 0.55)
            valid = f0[sf0:ef0][mask]
            if len(valid) == 0:
                continue
            midi_p = int(round(librosa.hz_to_midi(float(np.median(valid)))))
            vel = int(np.clip(round((seg_rms / (p90_rms + 1e-6)) * 110.0), 50, 120))
            notes.append((int(s_idx) / sr, (e_idx - int(s_idx)) / sr, midi_p, vel))
        return notes

    # Polyphonic chord-window transcription (aligned to beat/half-beat windows to avoid random blips)
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sr, hop_length=hop_length)
    beat_sec = 60.0 / max(40.0, bpm)
    win_sec = beat_sec  # 1-beat harmonic windows
    win_samples = max(int(0.1 * sr), int(round(win_sec * sr)))
    base_octave_midi = 48 if fmin_note in ("C3", "E2") else 60
    notes = []

    for s_idx in range(0, len(audio) - win_samples // 2, win_samples):
        e_idx = min(len(audio), s_idx + win_samples)
        seg = audio[s_idx:e_idx]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        if seg_rms < gate_rms:
            continue
        sf0 = int(librosa.samples_to_frames(s_idx, hop_length=hop_length))
        ef0 = max(sf0 + 1, int(librosa.samples_to_frames(e_idx, hop_length=hop_length)))
        seg_chroma = np.mean(chroma[:, sf0:ef0], axis=1)
        mean_c = float(np.mean(seg_chroma)) + 1e-9
        max_c = float(np.max(seg_chroma))
        # Reject flat atonal/percussive noise
        if max_c / mean_c < 1.65:
            continue
        top_pcs = np.argsort(seg_chroma)[-3:][::-1]
        vel = int(np.clip(round((seg_rms / (p90_rms + 1e-6)) * 105.0), 50, 115))
        for pc in top_pcs:
            if seg_chroma[pc] >= 0.65 * max_c:
                notes.append((s_idx / sr, (e_idx - s_idx) / sr, base_octave_midi + int(pc), vel))
    return notes


def transcribe_stem_to_events(
    audio: np.ndarray,
    channel: int,
    bpm: float,
    quantize_grid: str = "1/16",
    transpose_semitones: int = 0,
    monophonic: bool = False,
    min_duration_beats: float = 0.0,
    max_duration_beats: float = 16.0,
    sr: int = SAMPLE_RATE,
) -> list[MidiNoteEvent]:
    """Transcribe a stem array into quantized, transposed, velocity-normalized MidiNoteEvents."""
    if len(audio) < int(0.05 * sr) or float(np.max(np.abs(audio))) < 1e-4:
        return []

    raw = _transcribe_with_basic_pitch(audio, sr=sr)
    if raw is None:
        raw = _transcribe_fallback_librosa(
            audio,
            sr=sr,
            monophonic=monophonic,
            fmin_note="E1" if channel == CH_BASS else "C3",
            fmax_note="G3" if channel == CH_BASS else "C6",
            bpm=bpm,
        )

    eff_grid = quantize_grid if quantize_grid in ("1/16", "1/32") else "1/16"
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0 if eff_grid == "1/16" else beat_sec / 8.0
    min_dur_sec = max(step_sec, min_duration_beats * beat_sec)
    max_dur_sec = max_duration_beats * beat_sec

    events: list[MidiNoteEvent] = []
    for start_s, dur_s, pitch, vel in raw:
        if dur_s < min_duration_beats * beat_sec * 0.7:
            continue
        q_start = quantize_time(start_s, bpm=bpm, grid=eff_grid)
        q_dur = max(step_sec, quantize_time(min(dur_s, max_dur_sec), bpm=bpm, grid=eff_grid))
        if q_dur < min_dur_sec:
            q_dur = min_dur_sec

        transposed = pitch + int(transpose_semitones)
        if channel == CH_BASS:
            transposed = _enforce_bass_octave(transposed)
        else:
            transposed = int(np.clip(transposed, 36, 96))

        events.append(
            MidiNoteEvent(
                channel=channel,
                start_sec=q_start,
                duration_sec=q_dur,
                midi_note=transposed,
                velocity=_normalize_style_velocity(vel),
            )
        )

    events.sort(key=lambda e: (e.start_sec, e.midi_note))

    if monophonic and events:
        mono_clean: list[MidiNoteEvent] = []
        for i, ev in enumerate(events):
            if i + 1 < len(events):
                nxt = events[i + 1].start_sec
                if abs(nxt - ev.start_sec) < 1e-5:
                    continue
                ev.duration_sec = min(ev.duration_sec, max(step_sec * 0.5, nxt - ev.start_sec))
            mono_clean.append(ev)
        return mono_clean

    return events


def transcribe_all_melodic_stems(
    stems: dict[str, np.ndarray],
    bpm: float,
    quantize_grid: str = "1/16",
    transpose_semitones: int = 0,
) -> dict[int, list[MidiNoteEvent]]:
    """Transcribe bass, guitar, piano, and other stems into Yamaha Channels 11-16."""
    result: dict[int, list[MidiNoteEvent]] = {
        CH_BASS: [],
        CH_CHD1: [],
        CH_CHD2: [],
        CH_PAD: [],
        CH_PHR1: [],
        CH_PHR2: [],
    }

    if "bass" in stems:
        result[CH_BASS] = transcribe_stem_to_events(
            stems["bass"],
            channel=CH_BASS,
            bpm=bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            monophonic=True,
        )

    if "guitar" in stems:
        result[CH_CHD1] = transcribe_stem_to_events(
            stems["guitar"],
            channel=CH_CHD1,
            bpm=bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            monophonic=False,
        )

    if "piano" in stems:
        result[CH_CHD2] = transcribe_stem_to_events(
            stems["piano"],
            channel=CH_CHD2,
            bpm=bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            monophonic=False,
        )

    if "other" in stems:
        other_audio = stems["other"]
        # Pad: sustained background chords (>= 0.5 beat)
        result[CH_PAD] = transcribe_stem_to_events(
            other_audio,
            channel=CH_PAD,
            bpm=bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            monophonic=False,
            min_duration_beats=0.5,
        )
        # Phrase 1: melodic lead hook from 'other'
        result[CH_PHR1] = transcribe_stem_to_events(
            other_audio,
            channel=CH_PHR1,
            bpm=bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            monophonic=True,
        )

    # Note: Vocals are intentionally excluded from backing Style MIDI channels (Ch 11-16)
    # so the arranger style stays purely instrumental for live right-hand performance.

    return result
