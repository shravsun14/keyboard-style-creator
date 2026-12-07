"""Render beat previews and dual candidate auditions (Reconstructed MIDI vs Original Stems)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import librosa
import mido
import numpy as np
import soundfile as sf

from .bass_processor import BassNoteEvent
from .config import (
    CH_BASS,
    CH_CHD1,
    CH_CHD2,
    CH_PAD,
    CH_PHR1,
    CH_PHR2,
    CH_RHY2,
    SAMPLE_RATE,
)
from .drum_processor import DrumClusterInfo, DrumHitEvent
from .melodic_transcriber import MidiNoteEvent


def _synth_voice_note(
    freq_hz: float,
    duration_sec: float,
    velocity: int,
    channel: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a lightweight instrument timbre for auditioning Yamaha Style channels."""
    n_samples = max(1, int(round(duration_sec * sr)))
    t = np.arange(n_samples, dtype=np.float32) / sr

    if channel == CH_BASS:
        wave = (
            0.70 * np.sin(2.0 * np.pi * freq_hz * t)
            + 0.22 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
        )
        gain_scale = 0.42
    elif channel in (CH_CHD1, CH_CHD2):
        # Plucked / electric piano harmonic decay
        wave = (
            0.65 * np.sin(2.0 * np.pi * freq_hz * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t) * np.exp(-4.0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t) * np.exp(-6.0 * t)
        )
        gain_scale = 0.22
    elif channel == CH_PAD:
        # Soft sustained pad
        wave = (
            0.60 * np.sin(2.0 * np.pi * freq_hz * t)
            + 0.40 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        )
        gain_scale = 0.18
    else:
        # Phrase 1 / 2 lead
        wave = (
            0.55 * np.sin(2.0 * np.pi * freq_hz * t)
            + 0.30 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
            + 0.15 * np.sin(2.0 * np.pi * 4.0 * freq_hz * t)
        )
        gain_scale = 0.24

    env = np.ones(n_samples, dtype=np.float32)
    attack = min(n_samples // 4, int((0.04 if channel == CH_PAD else 0.008) * sr))
    release = min(n_samples // 2, int((0.08 if channel == CH_PAD else 0.025) * sr))
    if attack > 1:
        env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
    if release > 1:
        env[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)

    vel_gain = (velocity / 127.0) * gain_scale
    return (wave * env * vel_gain).astype(np.float32)


def render_beat_preview(
    output_wav_path: str | Path,
    loop_duration_sec: float,
    clusters: list[DrumClusterInfo],
    drum_events: list[DrumHitEvent],
    bass_events: list[BassNoteEvent] | None = None,
) -> Path:
    """Mix extracted drum one-shots and optional synth bass into a preview WAV."""
    melodic = {}
    if bass_events:
        melodic[CH_BASS] = [
            MidiNoteEvent(
                channel=CH_BASS,
                start_sec=b.start_sec,
                duration_sec=b.duration_sec,
                midi_note=b.midi_note,
                velocity=b.velocity,
            )
            for b in bass_events
        ]
    return render_candidate_midi_preview(
        output_wav_path=output_wav_path,
        duration_sec=loop_duration_sec,
        clusters=clusters,
        drum_events=drum_events,
        melodic_events=melodic,
    )


_DLS_RENDERER_BIN = Path(__file__).resolve().parent.parent / "bin" / "render_dls_midi"


def _render_melodic_with_macos_dls(
    melodic_events: dict[int, list[MidiNoteEvent]],
    duration_sec: float,
    active_channels: set[int] | None,
    sr: int = SAMPLE_RATE,
) -> np.ndarray | None:
    """Render melodic channels (10..15) using macOS CoreAudio gs_instruments.dls SoundBank."""
    if not _DLS_RENDERER_BIN.exists():
        return None

    melodic_chs = [CH_BASS, CH_CHD1, CH_CHD2, CH_PAD, CH_PHR1, CH_PHR2]
    has_notes = any(
        (active_channels is None or ch in active_channels) and melodic_events.get(ch)
        for ch in melodic_chs
    )
    if not has_notes:
        return np.zeros(max(1, int(round(duration_sec * sr))), dtype=np.float32)

    tpb = 480
    bpm = 120.0
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    # Tempo track (AVAudioSequencer separates this into tempoTrack)
    t0 = mido.MidiTrack()
    t0.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    t0.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(t0)

    def sec_to_ticks(s: float) -> int:
        return max(0, int(round(s * (bpm / 60.0) * tpb)))

    for ch in melodic_chs:
        tr = mido.MidiTrack()
        evs = melodic_events.get(ch, []) if (active_channels is None or ch in active_channels) else []
        abs_msgs: list[tuple[int, int, mido.Message]] = []
        for mev in evs:
            on_t = sec_to_ticks(mev.start_sec)
            off_t = max(on_t + 30, sec_to_ticks(mev.start_sec + mev.duration_sec))
            abs_msgs.append((on_t, 1, mido.Message("note_on", channel=ch, note=mev.midi_note, velocity=mev.velocity)))
            abs_msgs.append((off_t, 0, mido.Message("note_off", channel=ch, note=mev.midi_note, velocity=0)))
        abs_msgs.sort(key=lambda x: (x[0], x[1]))
        cur = 0
        for tk, _, msg in abs_msgs:
            tr.append(msg.copy(time=max(0, tk - cur)))
            cur = max(cur, tk)
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)

    with tempfile.TemporaryDirectory() as td:
        mid_p = Path(td) / "melodic.mid"
        wav_p = Path(td) / "melodic.wav"
        mid.save(str(mid_p))
        proc = subprocess.run(
            [str(_DLS_RENDERER_BIN), str(mid_p), str(wav_p), f"{duration_sec:.3f}"],
            capture_output=True,
            timeout=20,
        )
        if proc.returncode != 0 or not wav_p.exists():
            return None
        data, _ = sf.read(str(wav_p), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return data


def render_candidate_midi_preview(
    output_wav_path: str | Path,
    duration_sec: float,
    clusters: list[DrumClusterInfo],
    drum_events: list[DrumHitEvent],
    melodic_events: dict[int, list[MidiNoteEvent]],
    active_channels: set[int] | None = None,
) -> Path:
    """Render a candidate's Reconstructed MIDI using extracted drum one-shots + macOS DLS voices."""
    total_samples = max(1, int(round(duration_sec * SAMPLE_RATE)))
    mix = np.zeros(total_samples, dtype=np.float32)

    if active_channels is None or CH_RHY2 in active_channels:
        note_to_sample: dict[int, np.ndarray] = {}
        for cl in clusters:
            if Path(cl.filepath).exists():
                data, _ = sf.read(cl.filepath, dtype="float32")
                if data.ndim > 1:
                    data = np.mean(data, axis=1)
                note_to_sample[cl.midi_note] = data

        for ev in drum_events:
            sample = note_to_sample.get(ev.midi_note)
            if sample is None:
                continue
            start_idx = int(round(ev.time_sec * SAMPLE_RATE))
            if start_idx >= total_samples:
                continue
            end_idx = min(total_samples, start_idx + len(sample))
            mix[start_idx:end_idx] += sample[: end_idx - start_idx] * (ev.velocity / 127.0)

    dls_melodic = _render_melodic_with_macos_dls(
        melodic_events=melodic_events,
        duration_sec=duration_sec,
        active_channels=active_channels,
        sr=SAMPLE_RATE,
    )
    if dls_melodic is not None:
        n_copy = min(total_samples, len(dls_melodic))
        mix[:n_copy] += dls_melodic[:n_copy] * 0.85
    else:
        for ch, evs in melodic_events.items():
            if active_channels is not None and ch not in active_channels:
                continue
            for mev in evs:
                start_idx = int(round(mev.start_sec * SAMPLE_RATE))
                if start_idx >= total_samples:
                    continue
                freq_hz = float(librosa.midi_to_hz(mev.midi_note))
                synth = _synth_voice_note(freq_hz, mev.duration_sec, mev.velocity, channel=ch)
                end_idx = min(total_samples, start_idx + len(synth))
                mix[start_idx:end_idx] += synth[: end_idx - start_idx]

    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix = mix * (0.95 / peak)

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, SAMPLE_RATE, subtype="PCM_16")
    return out_path


def render_candidate_stems_preview(
    output_wav_path: str | Path,
    stems: dict[str, np.ndarray],
    start_sec: float,
    end_sec: float,
    active_channels: set[int] | None = None,
) -> Path:
    """Mix the original separated stems for a candidate window with channel Solo/Mute."""
    s_idx = max(0, int(round(start_sec * SAMPLE_RATE)))
    e_idx = max(s_idx + 1, int(round(end_sec * SAMPLE_RATE)))
    n_samples = e_idx - s_idx
    mix = np.zeros(n_samples, dtype=np.float32)

    stem_to_ch = {
        "drums": CH_RHY2,
        "bass": CH_BASS,
        "guitar": CH_CHD1,
        "piano": CH_CHD2,
        "other": CH_PAD,
    }
    for stem_name, ch in stem_to_ch.items():
        if active_channels is not None and ch not in active_channels:
            continue
        arr = stems.get(stem_name)
        if arr is None or s_idx >= len(arr):
            continue
        seg = arr[s_idx:min(len(arr), e_idx)]
        mix[: len(seg)] += seg

    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix = mix * (0.95 / peak)

    out_path = Path(output_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mix, SAMPLE_RATE, subtype="PCM_16")
    return out_path
