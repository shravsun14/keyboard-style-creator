"""Stage 1-6 Studio Orchestrator for Stem2YamahaSX Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import tempfile
from typing import Callable
import uuid

import numpy as np

from .analyzer import TrackAnalysis, align_and_stretch_audio, analyze_track, detect_root_key
from .audio_utils import load_audio_mono
from .config import BEATS_PER_BAR, SAMPLE_RATE, YAMAHA_DRUM_MAP, YAMAHA_STYLE_SLOTS_15
from .drum_processor import DrumClusterInfo, DrumHitEvent, DrumProcessResult, process_drum_stem, rerender_cluster_oneshots
from .melodic_transcriber import transcribe_all_melodic_stems
from .midi_exporter import export_multi_section_style_midi
from .pipeline import _build_kit_zip
from .preview_renderer import render_candidate_midi_preview, render_candidate_stems_preview
from .section_detector import SectionCandidate, curate_and_fill_slots, extract_candidates_for_track
from .stem_separator import load_stem_arrays, separate_6_stems
from .yem_guide import write_yem_mapping_guide


INSTRUMENT_NAMES = ("drums", "bass", "guitar", "piano", "other", "vocals")
_INSTRUMENT_PATTERNS = {
    "drums": re.compile(r"(?:^|[^a-z])(?:drums?|percussion|perc|rhythm)(?:$|[^a-z])", re.I),
    "bass": re.compile(r"(?:^|[^a-z])bass(?:$|[^a-z])", re.I),
    "guitar": re.compile(r"(?:^|[^a-z])(?:guitar|gtr)(?:$|[^a-z])", re.I),
    "piano": re.compile(r"(?:^|[^a-z])(?:piano|keys?|keyboard)(?:$|[^a-z])", re.I),
    "vocals": re.compile(r"(?:^|[^a-z])(?:vocals?|voice)(?:$|[^a-z])", re.I),
    "other": re.compile(r"(?:^|[^a-z])(?:other|pad|strings?|synth)(?:$|[^a-z])", re.I),
}


def infer_instrument_from_filename(filename: str) -> str | None:
    """Infer a stem label from common filename tokens such as '(Bass)'."""
    matches = [name for name, pattern in _INSTRUMENT_PATTERNS.items() if pattern.search(Path(filename).stem)]
    return matches[0] if len(matches) == 1 else None


def estimate_audio_bars(sample_count: int, bpm: float, sr: int = SAMPLE_RATE) -> int:
    """Estimate a stem's nearest whole bar count from its duration and tempo."""
    if sample_count <= 0 or bpm <= 0:
        raise ValueError("Audio length and BPM must be greater than zero.")
    bar_samples = BEATS_PER_BAR * 60.0 / bpm * sr
    return max(1, int(round(sample_count / bar_samples)))


def _repeat_audio_to_bars(
    audio: np.ndarray,
    bars: int,
    bpm: float,
    sr: int = SAMPLE_RATE,
    source_bars: int | None = None,
) -> np.ndarray:
    """Repeat a stem from its beginning and trim it to an exact bar boundary."""
    if len(audio) == 0 or bars < 1:
        raise ValueError("Cannot loop an empty stem or a section shorter than one bar.")
    bar_samples = BEATS_PER_BAR * 60.0 / bpm * sr
    target_samples = int(round(bars * bar_samples))
    unit = audio
    if source_bars is not None and source_bars >= 1 and source_bars < bars:
        unit_samples = max(1, int(round(source_bars * bar_samples)))
        if len(audio) >= unit_samples:
            unit = audio[:unit_samples]
        else:
            unit = np.pad(audio, (0, unit_samples - len(audio)))
    repeats = (target_samples + len(unit) - 1) // len(unit)
    return np.tile(unit, repeats)[:target_samples].astype(np.float32, copy=False)


@dataclass
class TrackStemsBundle:
    """Normalized stems and analysis for one imported theme track."""

    track_index: int
    track_name: str
    analysis: TrackAnalysis
    stems: dict[str, np.ndarray]
    full_mix: np.ndarray
    source_bars: dict[str, int] = field(default_factory=dict)


@dataclass
class StudioSession:
    """In-memory state for an active Stem2YamahaSX Studio project."""

    session_id: str
    output_dir: Path
    export_kit_dir: Path
    kit_zip_path: Path
    midi_path: Path
    guide_path: Path
    bar_map_path: Path
    target_bpm: float
    section_key_label: str
    transpose_semitones: int
    tracks: list[TrackStemsBundle]
    drum_result: DrumProcessResult
    candidates: list[SectionCandidate]
    slot_assignments: dict[str, str]
    guide_text: str = ""
    bar_map_text: str = ""
    audition_cache: dict[str, Path] = field(default_factory=dict)
    main_previews: dict[str, Path] = field(default_factory=dict)


def run_studio_pipeline(
    session_id: str,
    track_paths: list[str],
    preseparated_stems: dict[str, str] | None = None,
    override_bpm: float = 0.0,
    override_transpose: int | None = None,
    n_clusters: int = 6,
    clustering_method: str = "Agglomerative",
    max_decay_ms: float = 500.0,
    tail_release_ms: float = 250.0,
    decay_curve: str = "Cosine",
    quantize_grid: str = "1/16",
    main_bars: int = 4,
    output_dir: str | Path = "./output_studio",
    progress_cb: Callable[[str, float], None] | None = None,
) -> StudioSession:
    """Run the full 6-stage Stem2YamahaSX Studio pipeline."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    export_kit_dir = out_root / "export_kit"
    kit_zip_path = out_root / "export_kit.zip"
    midi_path = out_root / "output_style.mid"
    guide_path = out_root / "YEM_mapping_guide.txt"
    bar_map_path = out_root / "MIDI_to_Style_Bar_Map.txt"

    def report(msg: str, pct: float) -> None:
        if progress_cb:
            progress_cb(msg, pct)

    tracks_bundle: list[TrackStemsBundle] = []

    if preseparated_stems and preseparated_stems.get("drums"):
        report("Loading pre-separated stems...", 0.15)
        stems = load_stem_arrays(preseparated_stems)
        # Evaluate instrumental backing only (exclude vocals from section/tempo/key analysis)
        inst_arrays = [arr for name, arr in stems.items() if name != "vocals"]
        full_mix = np.sum(inst_arrays, axis=0) if inst_arrays else stems["drums"]
        analysis = analyze_track(full_mix, sr=SAMPLE_RATE, override_bpm=override_bpm if override_bpm > 0 else None)
        target_bpm = analysis.bpm
        tracks_bundle.append(
            TrackStemsBundle(
                track_index=0,
                track_name="PreSeparated_Stems",
                analysis=analysis,
                stems=stems,
                full_mix=full_mix,
            )
        )
    else:
        if not track_paths:
            raise ValueError("Please upload at least one audio track or pre-separated drum stem.")

        target_bpm = float(override_bpm) if override_bpm > 0 else 0.0
        for idx, t_path in enumerate(track_paths):
            name = Path(t_path).stem
            report(f"Analyzing tempo & key for {name}...", 0.05 + 0.1 * idx)
            raw_mix = load_audio_mono(t_path, sr=SAMPLE_RATE)
            analysis = analyze_track(raw_mix, sr=SAMPLE_RATE, override_bpm=target_bpm if idx == 0 and target_bpm > 0 else None)
            if idx == 0 and target_bpm <= 0:
                target_bpm = analysis.bpm

            stem_paths = separate_6_stems(
                t_path,
                cache_root=out_root / ".cache" / "stems",
                progress_cb=lambda m, p: report(m, 0.15 + 0.35 * ((idx + p) / max(1, len(track_paths)))),
            )
            stems = load_stem_arrays(stem_paths)
            # Align to downbeat and stretch secondary tracks to match target_bpm
            aligned_stems: dict[str, np.ndarray] = {}
            for s_name, s_arr in stems.items():
                aligned_stems[s_name] = align_and_stretch_audio(
                    s_arr,
                    downbeat_sec=analysis.downbeat_sec,
                    src_bpm=analysis.bpm,
                    target_bpm=target_bpm,
                    sr=SAMPLE_RATE,
                )
            # Evaluate instrumental backing only (exclude vocals from section detection)
            inst_arrays = [arr for s_name, arr in aligned_stems.items() if s_name != "vocals"]
            aligned_mix = (
                np.sum(inst_arrays, axis=0).astype(np.float32)
                if inst_arrays
                else align_and_stretch_audio(
                    raw_mix,
                    downbeat_sec=analysis.downbeat_sec,
                    src_bpm=analysis.bpm,
                    target_bpm=target_bpm,
                    sr=SAMPLE_RATE,
                )
            )
            tracks_bundle.append(
                TrackStemsBundle(
                    track_index=idx,
                    track_name=name,
                    analysis=analysis,
                    stems=aligned_stems,
                    full_mix=aligned_mix,
                )
            )

    primary = tracks_bundle[0]
    transpose_semitones = (
        int(override_transpose) if override_transpose is not None else primary.analysis.semitones_to_c
    )
    section_key_label = "Cmaj" if primary.analysis.mode == "major" else "Cmin"

    # Stage 2: Extract custom drum one-shot kit from primary drum stem
    report("Extracting custom YEM drum one-shot kit...", 0.55)
    primary_drum_wav = out_root / "_tmp_primary_drums.wav"
    import soundfile as sf

    sf.write(str(primary_drum_wav), primary.stems["drums"], SAMPLE_RATE, subtype="PCM_16")
    total_bars_primary = max(1, int(round(len(primary.stems["drums"]) / (SAMPLE_RATE * 4 * 60.0 / target_bpm))))
    drum_res = process_drum_stem(
        drum_wav_path=str(primary_drum_wav),
        bpm=target_bpm,
        target_bars=total_bars_primary,
        export_kit_dir=export_kit_dir,
        n_clusters=n_clusters,
        clustering_method=clustering_method,
        max_decay_ms=max_decay_ms,
        tail_release_ms=tail_release_ms,
        decay_curve=decay_curve,
        quantize_grid=quantize_grid,
    )
    primary_drum_wav.unlink(missing_ok=True)
    _build_kit_zip(export_kit_dir, kit_zip_path)

    # Stage 3 & 4: Transcribe melodic stems & extract section candidates across all tracks
    all_candidates: list[SectionCandidate] = []
    for idx, tb in enumerate(tracks_bundle):
        report(f"Transcribing melodic stems & detecting sections for {tb.track_name}...", 0.65 + 0.2 * (idx / max(1, len(tracks_bundle))))
        melodic = transcribe_all_melodic_stems(
            tb.stems,
            bpm=target_bpm,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
        )
        # Use primary drum events for track 0, or re-detect for secondary tracks
        if idx == 0:
            t_drum_events = drum_res.events
        else:
            tmp_d = out_root / f"_tmp_drums_{idx}.wav"
            sf.write(str(tmp_d), tb.stems["drums"], SAMPLE_RATE, subtype="PCM_16")
            t_bars = max(1, int(round(len(tb.stems["drums"]) / (SAMPLE_RATE * 4 * 60.0 / target_bpm))))
            t_d_res = process_drum_stem(
                drum_wav_path=str(tmp_d),
                bpm=target_bpm,
                target_bars=t_bars,
                export_kit_dir=out_root / f"_tmp_kit_{idx}",
                n_clusters=n_clusters,
                clustering_method=clustering_method,
                max_decay_ms=max_decay_ms,
                tail_release_ms=tail_release_ms,
                decay_curve=decay_curve,
                quantize_grid=quantize_grid,
            )
            tmp_d.unlink(missing_ok=True)
            t_drum_events = t_d_res.events

        cands = extract_candidates_for_track(
            track_index=idx,
            track_name=tb.track_name,
            drum_audio=tb.stems["drums"],
            full_audio=tb.full_mix,
            drum_events=t_drum_events,
            melodic_events=melodic,
            bpm=target_bpm,
            main_bars=main_bars,
        )
        all_candidates.extend(cands)

    report("Curating 15 Yamaha Style slots & AI gap-filling...", 0.88)
    curated_cands, slot_assignments = curate_and_fill_slots(all_candidates, bpm=target_bpm, clusters=drum_res.clusters)

    _, guide_text = write_yem_mapping_guide(
        output_path=guide_path,
        clusters=drum_res.clusters,
        bpm=target_bpm,
        target_bars=main_bars,
        has_bass=True,
        transpose_semitones=transpose_semitones,
    )

    session = StudioSession(
        session_id=session_id,
        output_dir=out_root,
        export_kit_dir=export_kit_dir,
        kit_zip_path=kit_zip_path,
        midi_path=midi_path,
        guide_path=guide_path,
        bar_map_path=bar_map_path,
        target_bpm=target_bpm,
        section_key_label=section_key_label,
        transpose_semitones=transpose_semitones,
        tracks=tracks_bundle,
        drum_result=drum_res,
        candidates=curated_cands,
        slot_assignments=slot_assignments,
        guide_text=guide_text,
    )

    export_session_midi(session)
    report("Complete!", 1.0)
    return session


def run_manual_slot_pipeline(
    session_id: str,
    slot_files: dict[str, dict[str, str | Path]],
    bar_overrides: dict[str, dict[str, int | None]] | None = None,
    transpose_overrides: dict[str, dict[str, int | None]] | None = None,
    override_bpm: float = 0.0,
    override_transpose: int | None = None,
    n_clusters: int = 6,
    clustering_method: str = "Agglomerative",
    max_decay_ms: float = 500.0,
    tail_release_ms: float = 250.0,
    decay_curve: str = "Cosine",
    quantize_grid: str = "1/16",
    output_dir: str | Path = "./output_studio",
    progress_cb: Callable[[str, float], None] | None = None,
) -> StudioSession:
    """Build style candidates only from manually supplied slot stems; never infer or synthesize sections."""
    import soundfile as sf

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    export_kit_dir = out_root / "export_kit"
    kit_zip_path = out_root / "export_kit.zip"
    midi_path = out_root / "output_style.mid"
    guide_path = out_root / "YEM_mapping_guide.txt"
    bar_map_path = out_root / "MIDI_to_Style_Bar_Map.txt"
    overrides = bar_overrides or {}
    semi_overrides = transpose_overrides or {}

    def report(message: str, fraction: float) -> None:
        if progress_cb:
            progress_cb(message, fraction)

    unknown_slots = set(slot_files) - set(YAMAHA_STYLE_SLOTS_15)
    if unknown_slots:
        raise ValueError(f"Unsupported style slot(s): {', '.join(sorted(unknown_slots))}")

    raw_slots: dict[str, dict[str, np.ndarray]] = {}
    for slot in YAMAHA_STYLE_SLOTS_15:
        files = slot_files.get(slot, {})
        unknown_instruments = set(files) - set(INSTRUMENT_NAMES)
        if unknown_instruments:
            raise ValueError(f"Unsupported instrument(s) for {slot}: {', '.join(sorted(unknown_instruments))}")
        if files:
            raw_slots[slot] = {
                instrument: load_audio_mono(str(path), sr=SAMPLE_RATE)
                for instrument, path in files.items()
            }
    if not raw_slots:
        raise ValueError("Import at least one audio stem into a Yamaha style slot.")

    analysis_stems = next(
        ([audio for name, audio in stems.items() if name != "vocals"] for stems in raw_slots.values()
         if any(name != "vocals" for name in stems)),
        [],
    )
    if not analysis_stems:
        raise ValueError("At least one imported slot must include a non-vocal stem.")
    analysis_length = max(len(audio) for audio in analysis_stems)
    analysis_mix = np.zeros(analysis_length, dtype=np.float32)
    for audio in analysis_stems:
        analysis_mix[:len(audio)] += audio
    analysis = analyze_track(
        analysis_mix,
        sr=SAMPLE_RATE,
        override_bpm=override_bpm if override_bpm > 0 else None,
    )
    target_bpm = float(analysis.bpm)
    transpose_semitones = int(override_transpose) if override_transpose is not None else analysis.semitones_to_c
    section_key_label = "Cmaj" if analysis.mode == "major" else "Cmin"

    slot_bars: dict[str, int] = {}
    stem_bars: dict[str, dict[str, int]] = {}
    for slot, stems in raw_slots.items():
        counts: dict[str, int] = {}
        for instrument, audio in stems.items():
            override = overrides.get(slot, {}).get(instrument)
            if override is not None and int(override) > 0:
                if int(override) > 64:
                    raise ValueError(f"{slot} {instrument} bar override must not exceed 64.")
                counts[instrument] = int(override)
            else:
                counts[instrument] = estimate_audio_bars(len(audio), target_bpm)
        stem_bars[slot] = counts
        slot_bars[slot] = max(counts.values())

    report("Looping stems and pooling drums across all slots...", 0.12)
    bundles: list[TrackStemsBundle] = []
    slot_melodic: dict[str, dict[int, list]] = {}
    populated_slots = list(raw_slots)
    bar_sec = BEATS_PER_BAR * 60.0 / target_bpm

    drum_slot_windows: dict[str, tuple[float, float]] = {}
    pooled_drum_chunks: list[np.ndarray] = []
    pooled_bars = 0

    for index, slot in enumerate(populated_slots):
        bars = slot_bars[slot]
        normalized = {
            name: _repeat_audio_to_bars(audio, bars, target_bpm, source_bars=stem_bars[slot][name])
            for name, audio in raw_slots[slot].items()
        }
        mix_stems = [audio for name, audio in normalized.items() if name != "vocals"]
        full_mix = np.sum(mix_stems, axis=0).astype(np.float32) if mix_stems else next(iter(normalized.values()))
        bundles.append(
            TrackStemsBundle(
                track_index=index,
                track_name=slot,
                analysis=analysis,
                stems=normalized,
                full_mix=full_mix,
                source_bars=stem_bars[slot],
            )
        )
        slot_semi_map = semi_overrides.get(slot, {})
        if slot_semi_map or override_transpose is None:
            # Transcribe each melodic stem with its own semitone override or auto-detected root key
            melodic_by_ch: dict[int, list] = {}
            for inst_name, ch_list in [("bass", [10]), ("guitar", [11]), ("piano", [12]), ("other", [13, 14])]:
                if inst_name not in normalized:
                    continue
                if slot_semi_map.get(inst_name) is not None:
                    inst_shift = int(slot_semi_map[inst_name])  # type: ignore[arg-type]
                elif override_transpose is not None:
                    inst_shift = int(override_transpose)
                else:
                    _, _, inst_shift = detect_root_key(normalized[inst_name], sr=SAMPLE_RATE)
                sub = transcribe_all_melodic_stems(
                    {inst_name: normalized[inst_name]},
                    bpm=target_bpm,
                    quantize_grid=quantize_grid,
                    transpose_semitones=inst_shift,
                )
                for ch_id in ch_list:
                    if sub.get(ch_id):
                        melodic_by_ch[ch_id] = sub[ch_id]
            slot_melodic[slot] = melodic_by_ch
        else:
            slot_melodic[slot] = transcribe_all_melodic_stems(
                normalized,
                bpm=target_bpm,
                quantize_grid=quantize_grid,
                transpose_semitones=transpose_semitones,
            )

        if "drums" in normalized:
            s_sec = pooled_bars * bar_sec
            e_sec = (pooled_bars + bars) * bar_sec
            drum_slot_windows[slot] = (s_sec, e_sec)
            pooled_drum_chunks.append(normalized["drums"])
            pooled_bars += bars

        report(f"Prepared {slot} ({bars} bars)", 0.15 + 0.45 * ((index + 1) / len(populated_slots)))

    if not pooled_drum_chunks:
        raise ValueError("At least one slot must include a drum stem to build the YEM kit.")

    report("Clustering all drum hits across every imported slot...", 0.65)
    pooled_drums = np.concatenate(pooled_drum_chunks) if len(pooled_drum_chunks) > 1 else pooled_drum_chunks[0]
    with tempfile.TemporaryDirectory(dir=out_root, prefix="manual_pooled_") as temp_dir:
        drum_path = Path(temp_dir) / "pooled_drums.wav"
        sf.write(str(drum_path), pooled_drums, SAMPLE_RATE, subtype="PCM_16")
        canonical_drum_result = process_drum_stem(
            drum_wav_path=str(drum_path),
            bpm=target_bpm,
            target_bars=pooled_bars,
            export_kit_dir=export_kit_dir,
            n_clusters=n_clusters,
            clustering_method=clustering_method,
            max_decay_ms=max_decay_ms,
            tail_release_ms=tail_release_ms,
            decay_curve=decay_curve,
            quantize_grid=quantize_grid,
        )
    _build_kit_zip(export_kit_dir, kit_zip_path)

    candidates: list[SectionCandidate] = []
    slot_assignments: dict[str, str] = {}
    category_names = {
        "INTRO": "Intro",
        "MAIN": "Main",
        "FILL IN": "Fill",
        "ENDING": "Ending",
        "BREAK": "Break",
    }
    for index, slot in enumerate(populated_slots):
        bundle = bundles[index]
        bars = slot_bars[slot]
        drum_events: list[DrumHitEvent] = []
        if slot in drum_slot_windows:
            w_start, w_end = drum_slot_windows[slot]
            drum_events = [
                DrumHitEvent(
                    time_sec=max(0.0, event.time_sec - w_start),
                    midi_note=event.midi_note,
                    velocity=event.velocity,
                    cluster_id=event.cluster_id,
                )
                for event in canonical_drum_result.events
                if w_start - 1e-4 <= event.time_sec < w_end - 1e-4
            ]

        total_events = len(drum_events) + sum(len(events) for events in slot_melodic[slot].values())
        rms = float(np.sqrt(np.mean(bundle.full_mix ** 2))) if len(bundle.full_mix) else 0.0
        candidate = SectionCandidate(
            candidate_id=uuid.uuid4().hex[:10],
            category=next((value for prefix, value in category_names.items() if slot.startswith(prefix)), "Break"),
            suggested_slot=slot,
            track_index=index,
            track_name=slot,
            start_bar=0,
            bars=bars,
            start_sec=0.0,
            end_sec=bars * BEATS_PER_BAR * 60.0 / target_bpm,
            energy_score=float(np.clip(rms, 0.0, 1.0)),
            density_score=float(np.clip(total_events / max(1, bars * 16), 0.0, 1.0)),
            ai_generated=False,
            source_label="Manual stems",
            drum_events=drum_events,
            melodic_events=slot_melodic[slot],
        )
        candidates.append(candidate)
        slot_assignments[slot] = candidate.candidate_id

    _, guide_text = write_yem_mapping_guide(
        output_path=guide_path,
        clusters=canonical_drum_result.clusters,
        bpm=target_bpm,
        target_bars=max(slot_bars.values()),
        has_bass=any("bass" in stems for stems in raw_slots.values()),
        transpose_semitones=transpose_semitones,
    )
    session = StudioSession(
        session_id=session_id,
        output_dir=out_root,
        export_kit_dir=export_kit_dir,
        kit_zip_path=kit_zip_path,
        midi_path=midi_path,
        guide_path=guide_path,
        bar_map_path=bar_map_path,
        target_bpm=target_bpm,
        section_key_label=section_key_label,
        transpose_semitones=transpose_semitones,
        tracks=bundles,
        drum_result=canonical_drum_result,
        candidates=candidates,
        slot_assignments=slot_assignments,
        guide_text=guide_text,
    )
    export_session_midi(session)
    report("Manual slots exported. No sections were generated.", 1.0)
    return session


def render_main_previews(session: StudioSession) -> dict[str, Path]:
    """Render reconstructed MIDI beat previews for assigned MAIN A, B, C, and D slots."""
    cand_by_id = {c.candidate_id: c for c in session.candidates}
    aud_dir = session.output_dir / "auditions"
    aud_dir.mkdir(parents=True, exist_ok=True)
    previews: dict[str, Path] = {}
    for slot in ("MAIN A", "MAIN B", "MAIN C", "MAIN D"):
        cid = session.slot_assignments.get(slot)
        cand = cand_by_id.get(cid) if cid else None
        if cand is None:
            continue
        slug = slot.lower().replace(" ", "_")
        out_wav = aud_dir / f"preview_{slug}.wav"
        render_candidate_midi_preview(
            output_wav_path=out_wav,
            duration_sec=max(0.5, cand.end_sec - cand.start_sec),
            clusters=session.drum_result.clusters,
            drum_events=cand.drum_events,
            melodic_events=cand.melodic_events,
            active_channels=None,
        )
        previews[slot] = out_wav
    session.main_previews = previews
    return previews


def export_session_midi(session: StudioSession, slot_overrides: dict[str, str] | None = None) -> tuple[Path, str]:
    """Export sequential output_style.mid and MIDI_to_Style_Bar_Map.txt for current slot assignments."""
    if slot_overrides:
        session.slot_assignments.update(slot_overrides)

    cand_by_id = {c.candidate_id: c for c in session.candidates}
    slot_to_cand = {
        slot: cand_by_id[cid]
        for slot, cid in session.slot_assignments.items()
        if cid in cand_by_id
    }
    mid_path, bar_map_text = export_multi_section_style_midi(
        output_midi_path=session.midi_path,
        bar_map_path=session.bar_map_path,
        bpm=session.target_bpm,
        slot_to_candidate=slot_to_cand,
        section_key_label=session.section_key_label,
    )
    session.bar_map_text = bar_map_text
    render_main_previews(session)
    return mid_path, bar_map_text


def rerender_session_decay(
    session: StudioSession,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str,
) -> list[DrumClusterInfo]:
    """Instantly re-render drum one-shots, export_kit.zip, and Main A-D previews."""
    rerender_cluster_oneshots(
        trimmed_audio=session.drum_result.trimmed_audio,
        clusters=session.drum_result.clusters,
        export_kit_dir=session.export_kit_dir,
        max_decay_ms=max_decay_ms,
        tail_release_ms=tail_release_ms,
        decay_curve=decay_curve,
    )
    _build_kit_zip(session.export_kit_dir, session.kit_zip_path)
    render_main_previews(session)
    return session.drum_result.clusters


def render_candidate_audition(
    session: StudioSession,
    candidate_id: str,
    mode: str = "midi",
    active_channels: set[int] | None = None,
) -> Path:
    """Render either Reconstructed MIDI or Original Stems audition WAV for a candidate."""
    cand = next((c for c in session.candidates if c.candidate_id == candidate_id), None)
    if cand is None:
        raise ValueError(f"Unknown candidate_id: {candidate_id}")

    aud_dir = session.output_dir / "auditions"
    aud_dir.mkdir(parents=True, exist_ok=True)
    ch_tag = "all" if active_channels is None else "_".join(str(c) for c in sorted(active_channels))
    out_wav = aud_dir / f"{candidate_id}_{mode}_{ch_tag}.wav"

    if mode == "stems" and not cand.ai_generated and 0 <= cand.track_index < len(session.tracks):
        tb = session.tracks[cand.track_index]
        return render_candidate_stems_preview(
            output_wav_path=out_wav,
            stems=tb.stems,
            start_sec=cand.start_sec,
            end_sec=cand.end_sec,
            active_channels=active_channels,
        )

    return render_candidate_midi_preview(
        output_wav_path=out_wav,
        duration_sec=max(0.5, cand.end_sec - cand.start_sec),
        clusters=session.drum_result.clusters,
        drum_events=cand.drum_events,
        melodic_events=cand.melodic_events,
        active_channels=active_channels,
    )
