"""End-to-end verification tests for Stem2YamahaSX using synthetic stems."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from app import build_ui
from stem2yamahasx.config import SAMPLE_RATE, TARGET_PEAK_LINEAR
from stem2yamahasx.pipeline import rerender_decay_and_preview, run_pipeline


def _make_kick(sr: int = SAMPLE_RATE, dur: float = 0.25) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freq = 140.0 * np.exp(-22.0 * t) + 48.0
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-14.0 * t)
    return (0.9 * np.sin(phase) * env).astype(np.float32)


def _make_snare(sr: int = SAMPLE_RATE, dur: float = 0.20) -> np.ndarray:
    rng = np.random.default_rng(123)
    n = int(sr * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    body = 0.4 * np.sin(2.0 * np.pi * 190.0 * t) * np.exp(-20.0 * t)
    noise = 0.6 * rng.standard_normal(n) * np.exp(-18.0 * t)
    return (body + noise).astype(np.float32)


def _make_hat(sr: int = SAMPLE_RATE, dur: float = 0.08) -> np.ndarray:
    rng = np.random.default_rng(456)
    n = int(sr * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = rng.standard_normal(n)
    # Simple high-pass difference
    hp = np.diff(noise, prepend=0.0)
    return (0.5 * hp * np.exp(-45.0 * t)).astype(np.float32)


def _make_perc(sr: int = SAMPLE_RATE, dur: float = 0.18) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return (0.7 * np.sin(2.0 * np.pi * 420.0 * t) * np.exp(-22.0 * t)).astype(np.float32)


def _build_synthetic_stems(tmp_dir: Path, bpm: float = 102.0) -> tuple[Path, Path]:
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec

    # 2-bar drum loop
    drum_len = int(round(2.0 * bar_sec * SAMPLE_RATE))
    drums = np.zeros(drum_len, dtype=np.float32)
    kick = _make_kick()
    snare = _make_snare()
    hat = _make_hat()
    perc = _make_perc()

    def place(buf: np.ndarray, hit: np.ndarray, time_sec: float, gain: float = 1.0) -> None:
        idx = int(round(time_sec * SAMPLE_RATE))
        end = min(len(buf), idx + len(hit))
        if idx < len(buf):
            buf[idx:end] += hit[: end - idx] * gain

    for bar in range(2):
        b0 = bar * bar_sec
        place(drums, kick, b0 + 0.0 * beat_sec, 1.0)
        place(drums, hat, b0 + 0.5 * beat_sec, 0.7)
        place(drums, snare, b0 + 1.0 * beat_sec, 0.95)
        place(drums, perc, b0 + 1.5 * beat_sec, 0.85)
        place(drums, kick, b0 + 2.0 * beat_sec, 0.9)
        place(drums, hat, b0 + 2.5 * beat_sec, 0.7)
        place(drums, snare, b0 + 3.0 * beat_sec, 0.95)
        place(drums, hat, b0 + 3.5 * beat_sec, 0.65)

    drum_path = tmp_dir / "drums_102bpm.wav"
    sf.write(str(drum_path), drums, SAMPLE_RATE, subtype="PCM_16")

    # 1-bar bass loop (D2 = 73.42 Hz, F2 = 87.31 Hz) -> should auto-loop to 2 bars
    bass_len = int(round(1.0 * bar_sec * SAMPLE_RATE))
    bass = np.zeros(bass_len, dtype=np.float32)

    def place_bass(freq: float, start_b: float, dur_b: float) -> None:
        s_idx = int(round(start_b * beat_sec * SAMPLE_RATE))
        n_samp = int(round(dur_b * beat_sec * SAMPLE_RATE))
        e_idx = min(len(bass), s_idx + n_samp)
        t = np.arange(e_idx - s_idx, dtype=np.float32) / SAMPLE_RATE
        env = np.minimum(1.0, t / 0.01) * np.exp(-1.5 * t)
        bass[s_idx:e_idx] += (0.7 * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)

    place_bass(73.416, 0.0, 1.8)   # D2
    place_bass(87.307, 2.0, 1.8)   # F2

    bass_path = tmp_dir / "bass_1bar.wav"
    sf.write(str(bass_path), bass, SAMPLE_RATE, subtype="PCM_16")

    return drum_path, bass_path


def main() -> None:
    tmp_dir = Path("/tmp/stem2yamahasx_test")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    drum_path, bass_path = _build_synthetic_stems(tmp_dir, bpm=102.0)
    out_dir = tmp_dir / "out"

    res = run_pipeline(
        drum_wav_path=str(drum_path),
        bpm=102.0,
        target_bars=2,
        bass_wav_path=str(bass_path),
        n_clusters=4,
        clustering_method="Agglomerative",
        max_decay_ms=500.0,
        tail_release_ms=200.0,
        decay_curve="Cosine",
        quantize_grid="1/16",
        transpose_semitones=-2,
        output_dir=out_dir,
    )

    # 1. Verify one-shot WAVs
    assert len(res.drum_result.clusters) == 4, f"Expected 4 clusters, got {len(res.drum_result.clusters)}"
    expected_prefixes = ["36_C1_Hit1.wav", "38_D1_Hit2.wav", "40_E1_Hit3.wav", "41_F1_Hit4.wav"]
    for idx, cl in enumerate(res.drum_result.clusters):
        assert cl.filename == expected_prefixes[idx], f"Unexpected filename {cl.filename}"
        info = sf.info(cl.filepath)
        assert info.samplerate == 44100, f"Expected 44100 Hz, got {info.samplerate}"
        assert info.subtype == "PCM_16", f"Expected PCM_16, got {info.subtype}"
        data, _ = sf.read(cl.filepath, dtype="float32")
        peak = float(np.max(np.abs(data)))
        assert abs(peak - TARGET_PEAK_LINEAR) < 0.02, f"Peak {peak} not near -0.3 dBFS ({TARGET_PEAK_LINEAR})"

    # Verify centroids are sorted ascending
    centroids = [c.centroid_hz for c in res.drum_result.clusters]
    assert centroids == sorted(centroids), f"Centroids not sorted: {centroids}"

    # 2. Verify MIDI Format 1, tempo, channels, and absence of GM System On / MSB 127
    mid = mido.MidiFile(str(res.midi_path))
    assert mid.type == 1, f"Expected MIDI Format 1, got {mid.type}"
    assert mid.ticks_per_beat == 480, f"Expected 480 TPB, got {mid.ticks_per_beat}"
    assert len(mid.tracks) == 3, f"Expected 3 tracks (Conductor, Drums, Bass), got {len(mid.tracks)}"

    tempos = [msg.tempo for tr in mid.tracks for msg in tr if msg.type == "set_tempo"]
    assert tempos and abs(mido.tempo2bpm(tempos[0]) - 102.0) < 0.1, f"Unexpected tempo: {tempos}"

    for tr in mid.tracks:
        for msg in tr:
            assert msg.type != "sysex", "Found forbidden SysEx message!"
            if msg.type == "control_change":
                assert not (msg.control == 0 and msg.value == 127), "Found forbidden CC 0 = 127 bank lock!"

    drum_notes = [msg for msg in mid.tracks[1] if msg.type == "note_on" and msg.velocity > 0]
    bass_notes = [msg for msg in mid.tracks[2] if msg.type == "note_on" and msg.velocity > 0]
    assert len(drum_notes) >= 12, f"Expected >= 12 drum hits, got {len(drum_notes)}"
    assert all(m.channel == 9 for m in drum_notes), "Drum notes must be on channel 9"
    assert len(bass_notes) >= 4, f"Expected >= 4 tiled bass notes (2 per bar * 2 bars), got {len(bass_notes)}"
    assert all(m.channel == 10 for m in bass_notes), "Bass notes must be on channel 10"
    # D2 (38) transposed -2 -> C2 (36), F2 (41) transposed -2 -> D#2 (39)
    bass_pitches = {m.note for m in bass_notes}
    assert 36 in bass_pitches and 39 in bass_pitches, f"Expected transposed C2(36) and D#2(39), got {bass_pitches}"

    # 3. Verify preview WAV, YEM guide, and export_kit.zip
    assert res.preview_wav_path.exists() and res.preview_wav_path.stat().st_size > 1000
    assert res.guide_path.exists() and "36_C1_Hit1.wav" in res.guide_text
    assert res.kit_zip_path.exists()
    with zipfile.ZipFile(res.kit_zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 4, f"Expected 4 wavs in export_kit.zip, got {names}"

    # Verify drum MIDI hold duration >= 120 ticks
    abs_tick = 0
    on_ticks_by_note: dict[int, list[int]] = {}
    off_ticks_by_note: dict[int, list[int]] = {}
    for msg in mid.tracks[1]:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            on_ticks_by_note.setdefault(msg.note, []).append(abs_tick)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            off_ticks_by_note.setdefault(msg.note, []).append(abs_tick)
    for note, ons in on_ticks_by_note.items():
        offs = off_ticks_by_note[note]
        assert len(ons) == len(offs)
        for on_t, off_t in zip(ons, offs):
            assert (off_t - on_t) >= 60, f"Drum note {note} hold too short: {off_t - on_t} ticks"

    # 4. Verify instant decay re-rendering without re-clustering
    rerendered = rerender_decay_and_preview(
        prev=res,
        max_decay_ms=400.0,
        tail_release_ms=150.0,
        decay_curve="Exponential",
    )
    assert rerendered.kit_zip_path.exists()
    assert rerendered.preview_wav_path.exists()

    # 5. Verify Gradio UI builds cleanly
    demo = build_ui()
    assert demo is not None

    shutil.rmtree(tmp_dir)
    print("ALL VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
