from __future__ import annotations

from pathlib import Path
import threading

from fastapi.testclient import TestClient
import mido
import numpy as np
import soundfile as sf

import stem2yamahasx.studio_pipeline as studio_pipeline
from stem2yamahasx.analyzer import TrackAnalysis
from stem2yamahasx.config import SAMPLE_RATE
from stem2yamahasx.drum_processor import DrumClusterInfo, DrumHitEvent, DrumProcessResult
import server


def test_filename_inference_and_bar_math() -> None:
    assert studio_pipeline.infer_instrument_from_filename("1_Oyaayie Yaayive - Ayan_(Bass).wav") == "bass"
    assert studio_pipeline.infer_instrument_from_filename("Theme_(Drums).wav") == "drums"
    assert studio_pipeline.infer_instrument_from_filename("Theme_(Guitar).wav") == "guitar"
    assert studio_pipeline.infer_instrument_from_filename("Theme_(Piano).wav") == "piano"
    assert studio_pipeline.infer_instrument_from_filename("Theme_Final.wav") is None

    one_bar_samples = int(4 * 60 / 120 * SAMPLE_RATE)
    assert studio_pipeline.estimate_audio_bars(one_bar_samples, 120) == 1
    assert studio_pipeline.estimate_audio_bars(one_bar_samples * 4, 120) == 4
    audio = np.arange(one_bar_samples, dtype=np.float32)
    looped = studio_pipeline._repeat_audio_to_bars(audio, 4, 120)
    assert len(looped) == one_bar_samples * 4
    np.testing.assert_array_equal(looped, np.tile(audio, 4))


def test_manual_slot_loops_shorter_stems_and_exports_only_imported_slots(
    tmp_path: Path,
    monkeypatch,
) -> None:
    bpm = 120.0
    one_bar_samples = int(4 * 60 / bpm * SAMPLE_RATE)
    drums = np.zeros(one_bar_samples * 4, dtype=np.float32)
    drums[:: SAMPLE_RATE // 2] = 0.5
    bass = np.sin(np.arange(one_bar_samples, dtype=np.float32) * (2 * np.pi * 110 / SAMPLE_RATE)) * 0.2
    drums_path = tmp_path / "MainA_(Drums).wav"
    bass_path = tmp_path / "MainA_(Bass).wav"
    sf.write(drums_path, drums, SAMPLE_RATE, subtype="PCM_16")
    sf.write(bass_path, bass, SAMPLE_RATE, subtype="PCM_16")

    monkeypatch.setattr(
        studio_pipeline,
        "analyze_track",
        lambda audio, sr, override_bpm=None: TrackAnalysis(bpm, 0.0, "D", "minor", -2),
    )
    monkeypatch.setattr(studio_pipeline, "transcribe_all_melodic_stems", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        studio_pipeline,
        "write_yem_mapping_guide",
        lambda output_path, **kwargs: (Path(output_path), "manual kit guide"),
    )

    def fake_process_drum_stem(
        drum_wav_path: str,
        bpm: float,
        target_bars: int,
        export_kit_dir: str | Path,
        **kwargs,
    ) -> DrumProcessResult:
        audio, _ = sf.read(drum_wav_path, dtype="float32")
        kit_dir = Path(export_kit_dir)
        kit_dir.mkdir(parents=True, exist_ok=True)
        sample_path = kit_dir / "36_C1_Hit1.wav"
        sf.write(sample_path, np.array([0.0, 0.5, 0.0], dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
        cluster = DrumClusterInfo(
            cluster_id=0,
            midi_note=36,
            note_name="C1",
            filename=sample_path.name,
            filepath=str(sample_path),
            centroid_hz=120.0,
            hit_count=1,
            best_start_sample=0,
            best_next_sample=len(audio),
            clean_gap_ms=1000.0,
        )
        return DrumProcessResult(
            events=[DrumHitEvent(0.0, 36, 90, 0)],
            clusters=[cluster],
            total_detected_hits=1,
            loop_duration_sec=target_bars * 4 * 60 / bpm,
            trimmed_audio=audio,
        )

    monkeypatch.setattr(studio_pipeline, "process_drum_stem", fake_process_drum_stem)
    session = studio_pipeline.run_manual_slot_pipeline(
        session_id="manual_test",
        slot_files={"MAIN A": {"drums": drums_path, "bass": bass_path}},
        output_dir=tmp_path / "out",
        override_bpm=bpm,
        n_clusters=1,
    )

    assert list(session.slot_assignments) == ["MAIN A"]
    assert len(session.candidates) == 1
    assert not session.candidates[0].ai_generated
    assert session.candidates[0].bars == 4
    assert session.tracks[0].source_bars == {"drums": 4, "bass": 1}
    np.testing.assert_allclose(session.tracks[0].stems["bass"], np.tile(bass, 4), atol=1e-4)

    midi = mido.MidiFile(session.midi_path)
    markers = [message.text for message in midi.tracks[0] if message.type == "marker"]
    assert markers == ["MAIN A"]
    assert "Manual stems" in session.bar_map_text
    assert "Bars 1-4" in session.bar_map_text


def test_manual_upload_api_accepts_filename_tagged_stem(tmp_path: Path, monkeypatch) -> None:
    captured: dict = {}
    finished = threading.Event()

    def fake_pipeline(**kwargs) -> None:
        captured.update(kwargs)
        finished.set()
        raise RuntimeError("stop after request parsing")

    monkeypatch.setattr(server, "run_manual_slot_pipeline", fake_pipeline)
    client = TestClient(server.app)
    response = client.post(
        "/api/process-manual",
        data={"override_bpm": "120", "bars__main_a__drums": "4", "semitones__main_a__bass": "-5"},
        files={"stem__main_a__drums": ("MainA_(Drums).wav", b"test audio", "audio/wav")},
    )

    assert response.status_code == 200, response.text
    assert finished.wait(timeout=3)
    uploaded_path = Path(captured["slot_files"]["MAIN A"]["drums"])
    assert uploaded_path.exists()
    assert captured["bar_overrides"] == {"MAIN A": {"drums": 4}}
    assert captured["transpose_overrides"] == {"MAIN A": {"bass": -5}}
