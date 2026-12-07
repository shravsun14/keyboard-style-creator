"""End-to-end verification tests for Stem2YamahaSX Studio."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from server import SESSIONS, app
from stem2yamahasx.config import SAMPLE_RATE
from stem2yamahasx.studio_pipeline import (
    render_candidate_audition,
    rerender_session_decay,
    run_manual_slot_pipeline,
)
from tests.test_pipeline import _make_hat, _make_kick, _make_perc, _make_snare


def _build_8bar_stems(tmp_dir: Path, bpm: float = 108.0) -> dict[str, str]:
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    n_bars = 8
    total_samples = int(round(n_bars * bar_sec * SAMPLE_RATE))

    drums = np.zeros(total_samples, dtype=np.float32)
    bass = np.zeros(total_samples, dtype=np.float32)
    guitar = np.zeros(total_samples, dtype=np.float32)
    piano = np.zeros(total_samples, dtype=np.float32)
    other = np.zeros(total_samples, dtype=np.float32)

    kick = _make_kick()
    snare = _make_snare()
    hat = _make_hat()
    perc = _make_perc()

    def place(buf: np.ndarray, hit: np.ndarray, t_sec: float, gain: float = 1.0) -> None:
        idx = int(round(t_sec * SAMPLE_RATE))
        end = min(len(buf), idx + len(hit))
        if idx < len(buf):
            buf[idx:end] += hit[: end - idx] * gain

    def tone(buf: np.ndarray, freq: float, start_s: float, dur_s: float, amp: float = 0.5) -> None:
        s = int(round(start_s * SAMPLE_RATE))
        e = min(len(buf), s + int(round(dur_s * SAMPLE_RATE)))
        if e <= s:
            return
        t = np.arange(e - s, dtype=np.float32) / SAMPLE_RATE
        env = np.minimum(1.0, t / 0.01) * np.exp(-2.0 * t)
        buf[s:e] += (amp * np.sin(2.0 * np.pi * freq * t) * env).astype(np.float32)

    for bar in range(n_bars):
        b0 = bar * bar_sec
        place(drums, kick, b0 + 0.0 * beat_sec, 1.0)
        place(drums, hat, b0 + 0.5 * beat_sec, 0.7)
        place(drums, snare, b0 + 1.0 * beat_sec, 0.95)
        place(drums, perc, b0 + 1.5 * beat_sec, 0.85)
        place(drums, kick, b0 + 2.0 * beat_sec, 0.9)
        place(drums, hat, b0 + 2.5 * beat_sec, 0.7)
        place(drums, snare, b0 + 3.0 * beat_sec, 0.95)
        # Extra fill density on bar 3
        if bar == 3:
            for sub in (3.25, 3.5, 3.75):
                place(drums, snare, b0 + sub * beat_sec, 0.9)

        # D minor bass & chords (D2=73.42, F2=87.31, A3=220, D4=293.66)
        tone(bass, 73.416, b0, 1.8 * beat_sec, 0.7)
        tone(bass, 87.307, b0 + 2.0 * beat_sec, 1.8 * beat_sec, 0.7)
        tone(guitar, 293.66, b0 + 0.5 * beat_sec, 0.4 * beat_sec, 0.4)
        tone(piano, 220.0, b0, 1.5 * beat_sec, 0.4)
        tone(other, 440.0, b0, 2.0 * beat_sec, 0.35)

    paths = {}
    for name, arr in [("drums", drums), ("bass", bass), ("guitar", guitar), ("piano", piano), ("other", other)]:
        p = tmp_dir / f"{name}.wav"
        sf.write(str(p), arr, SAMPLE_RATE, subtype="PCM_16")
        paths[name] = str(p)
    return paths


def main() -> None:
    tmp_dir = Path("/tmp/stem2yamahasx_studio_test")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    stems = _build_8bar_stems(tmp_dir, bpm=108.0)
    out_dir = tmp_dir / "studio_out"

    session = run_manual_slot_pipeline(
        session_id="test_sess",
        slot_files={"MAIN A": stems},
        override_bpm=108.0,
        override_transpose=-2,
        n_clusters=4,
        output_dir=out_dir,
    )

    # 1. Only the slot explicitly imported by the user is assigned.
    assert list(session.slot_assignments) == ["MAIN A"]
    assert all(not candidate.ai_generated for candidate in session.candidates)

    # 2. Verify Format 1 sequential MIDI with Markers and no SysEx / MSB 127
    mid = mido.MidiFile(str(session.midi_path))
    assert mid.type == 1
    assert mid.ticks_per_beat == 480
    markers = [msg.text for msg in mid.tracks[0] if msg.type == "marker"]
    assert markers == ["MAIN A"], f"Unexpected automatically generated markers: {markers}"
    for tr in mid.tracks:
        for msg in tr:
            assert msg.type != "sysex"
            if msg.type == "control_change":
                assert not (msg.control == 0 and msg.value == 127)

    # 3. Verify Bar Map, YEM Guide, and export_kit.zip
    assert session.bar_map_path.exists() and "MAIN A" in session.bar_map_text
    assert "Manual stems" in session.bar_map_text
    assert session.guide_path.exists()
    assert session.kit_zip_path.exists()
    with zipfile.ZipFile(session.kit_zip_path, "r") as zf:
        assert len(zf.namelist()) == 4

    # 4. Verify Dual Audition (MIDI & Stems) + Instant Decay Re-render
    first_cand = session.candidates[0]
    aud_midi = render_candidate_audition(session, first_cand.candidate_id, mode="midi", active_channels={9, 10})
    aud_stems = render_candidate_audition(session, first_cand.candidate_id, mode="stems", active_channels={9, 10})
    assert aud_midi.exists() and aud_midi.stat().st_size > 1000
    assert aud_stems.exists() and aud_stems.stat().st_size > 1000

    rerender_session_decay(session, max_decay_ms=400.0, tail_release_ms=150.0, decay_curve="Exponential")
    assert "MAIN A" in session.main_previews and session.main_previews["MAIN A"].exists()

    # 5. Verify FastAPI routes & hardware capability detection
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200 and "Stem2YamahaSX" in r_home.text and "Key of Song" in r_home.text and 'id="songKey"' in r_home.text
    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200 and "background-color: #020617" in r_css.text
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert "arch" in h and "is_apple_silicon" in h and "full_mix_separation_enabled" in h

    if not h["full_mix_separation_enabled"]:
        r_block = client.post(
            "/api/process",
            files={"tracks": ("dummy.wav", b"RIFF0000WAVEfmt ", "audio/wav")},
        )
        assert r_block.status_code == 400 and "Apple Silicon" in r_block.json()["detail"]

    # 6. Verify MIDI Note Editor GET & POST /api/notes/update
    SESSIONS[session.session_id] = session
    target_cid = session.slot_assignments["MAIN A"]
    r_notes = client.get(f"/api/notes/{session.session_id}/{target_cid}")
    assert r_notes.status_code == 200
    drum_list = r_notes.json()["notes_by_channel"]["9"]
    assert len(drum_list) > 1
    trimmed_drums = drum_list[:1]
    r_upd = client.post(
        "/api/notes/update",
        json={
            "session_id": session.session_id,
            "candidate_id": target_cid,
            "channel": 9,
            "notes": trimmed_drums,
        },
    )
    assert r_upd.status_code == 200
    r_notes_after = client.get(f"/api/notes/{session.session_id}/{target_cid}")
    assert len(r_notes_after.json()["notes_by_channel"]["9"]) == 1
    SESSIONS.pop(session.session_id, None)

    shutil.rmtree(tmp_dir)
    print("ALL STUDIO VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
