"""End-to-end orchestration pipeline for Stem2YamahaSX."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from .bass_processor import BassProcessResult, process_bass_stem
from .drum_processor import DrumProcessResult, process_drum_stem, rerender_cluster_oneshots
from .midi_exporter import export_style_midi
from .preview_renderer import render_beat_preview
from .yem_guide import write_yem_mapping_guide


@dataclass
class PipelineOutput:
    """Paths and summaries produced by the full Stem2YamahaSX run."""

    output_dir: Path
    export_kit_dir: Path
    kit_zip_path: Path
    midi_path: Path
    guide_path: Path
    preview_wav_path: Path
    guide_text: str
    drum_result: DrumProcessResult
    bass_result: BassProcessResult | None


def _build_kit_zip(export_kit_dir: Path, zip_path: Path) -> Path:
    """Package all mastered one-shot WAVs into export_kit.zip."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for wav_file in sorted(export_kit_dir.glob("*.wav")):
            zf.write(wav_file, arcname=f"export_kit/{wav_file.name}")
    return zip_path


def run_pipeline(
    drum_wav_path: str,
    bpm: float,
    target_bars: int = 2,
    bass_wav_path: str | None = None,
    n_clusters: int = 6,
    clustering_method: str = "Agglomerative",
    max_decay_ms: float = 500.0,
    tail_release_ms: float = 200.0,
    decay_curve: str = "Cosine",
    quantize_grid: str = "1/16",
    transpose_semitones: int = 0,
    start_bar: int = 0,
    end_bar: int = 0,
    output_dir: str | Path = "./output",
) -> PipelineOutput:
    """Run drum + optional bass extraction, MIDI export, YEM guide, zip, and beat preview."""
    if not drum_wav_path:
        raise ValueError("A drum stem (.wav) file is required.")
    if bpm <= 0:
        raise ValueError("BPM must be greater than 0.")
    if target_bars < 1:
        raise ValueError("Target loop length must be at least 1 bar.")

    out_root = Path(output_dir).expanduser().resolve()
    export_kit_dir = out_root / "export_kit"
    kit_zip_path = out_root / "export_kit.zip"
    midi_path = out_root / "output_style.mid"
    guide_path = out_root / "YEM_mapping_guide.txt"
    preview_wav_path = out_root / "preview_beat.wav"

    drum_res = process_drum_stem(
        drum_wav_path=drum_wav_path,
        bpm=float(bpm),
        target_bars=int(target_bars),
        export_kit_dir=export_kit_dir,
        n_clusters=int(n_clusters),
        clustering_method=clustering_method,
        max_decay_ms=float(max_decay_ms),
        tail_release_ms=float(tail_release_ms),
        decay_curve=decay_curve,
        quantize_grid=quantize_grid,
        start_bar=int(start_bar),
        end_bar=int(end_bar),
    )

    bass_res: BassProcessResult | None = None
    if bass_wav_path:
        bass_res = process_bass_stem(
            bass_wav_path=bass_wav_path,
            bpm=float(bpm),
            target_bars=int(target_bars),
            quantize_grid=quantize_grid,
            transpose_semitones=int(transpose_semitones),
            start_bar=int(start_bar),
            end_bar=int(end_bar),
        )

    export_style_midi(
        output_midi_path=midi_path,
        bpm=float(bpm),
        target_bars=int(target_bars),
        drum_events=drum_res.events,
        bass_events=bass_res.events if bass_res else None,
    )

    _, guide_text = write_yem_mapping_guide(
        output_path=guide_path,
        clusters=drum_res.clusters,
        bpm=float(bpm),
        target_bars=int(target_bars),
        has_bass=bass_res is not None,
        transpose_semitones=int(transpose_semitones),
    )

    _build_kit_zip(export_kit_dir, kit_zip_path)

    render_beat_preview(
        output_wav_path=preview_wav_path,
        loop_duration_sec=drum_res.loop_duration_sec,
        clusters=drum_res.clusters,
        drum_events=drum_res.events,
        bass_events=bass_res.events if bass_res else None,
    )

    return PipelineOutput(
        output_dir=out_root,
        export_kit_dir=export_kit_dir,
        kit_zip_path=kit_zip_path,
        midi_path=midi_path,
        guide_path=guide_path,
        preview_wav_path=preview_wav_path,
        guide_text=guide_text,
        drum_result=drum_res,
        bass_result=bass_res,
    )


def rerender_decay_and_preview(
    prev: PipelineOutput,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str,
) -> PipelineOutput:
    """Instantly re-render one-shot WAVs, export_kit.zip, and preview_beat.wav."""
    rerender_cluster_oneshots(
        trimmed_audio=prev.drum_result.trimmed_audio,
        clusters=prev.drum_result.clusters,
        export_kit_dir=prev.export_kit_dir,
        max_decay_ms=float(max_decay_ms),
        tail_release_ms=float(tail_release_ms),
        decay_curve=decay_curve,
    )
    _build_kit_zip(prev.export_kit_dir, prev.kit_zip_path)
    render_beat_preview(
        output_wav_path=prev.preview_wav_path,
        loop_duration_sec=prev.drum_result.loop_duration_sec,
        clusters=prev.drum_result.clusters,
        drum_events=prev.drum_result.events,
        bass_events=prev.bass_result.events if prev.bass_result else None,
    )
    return prev
