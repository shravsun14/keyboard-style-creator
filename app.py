"""Stem2YamahaSX — Gradio local web UI for macOS."""

from __future__ import annotations

from pathlib import Path

import gradio as gr  # type: ignore[import-not-found]

from stem2yamahasx.config import (
    CLUSTERING_METHODS,
    DECAY_CURVES,
    MAX_CLUSTERS,
    QUANTIZE_OPTIONS,
)
from stem2yamahasx.pipeline import PipelineOutput, rerender_decay_and_preview, run_pipeline
from stem2yamahasx.stem_separator import separate_6_stems


def _format_outputs(result: PipelineOutput, note_prefix: str = "Done!"):
    bass_summary = (
        f" | Bass Notes: {len(result.bass_result.events)} "
        f"(tiled {result.bass_result.source_bars} -> {result.bass_result.target_bars} bars)"
        if result.bass_result
        else " | Bass: None"
    )
    status = (
        f"{note_prefix} Extracted {len(result.drum_result.clusters)} drum clusters "
        f"({result.drum_result.total_detected_hits} raw hits -> "
        f"{len(result.drum_result.events)} quantized MIDI events){bass_summary}.\n\n"
        f"- One-shots folder: `{result.export_kit_dir}`\n"
        f"- Kit ZIP: `{result.kit_zip_path}`\n"
        f"- Style MIDI: `{result.midi_path}`\n"
        f"- YEM Guide: `{result.guide_path}`"
    )

    sample_files = [cl.filepath for cl in result.drum_result.clusters]
    player_updates = []
    for i in range(MAX_CLUSTERS):
        if i < len(result.drum_result.clusters):
            cl = result.drum_result.clusters[i]
            player_updates.append(
                gr.update(
                    value=cl.filepath,
                    label=f"{cl.filename} ({cl.hit_count} hits, {cl.clean_gap_ms:.0f}ms clean gap)",
                    visible=True,
                )
            )
        else:
            player_updates.append(gr.update(value=None, visible=False))

    return (
        result,
        status,
        str(result.preview_wav_path),
        str(result.midi_path),
        str(result.kit_zip_path),
        sample_files,
        result.guide_text,
        *player_updates,
    )


def _convert_stems(
    drum_file: str | None,
    mix_file: str | None,
    bass_file: str | None,
    bpm: float,
    target_bars: int,
    start_bar: int,
    end_bar: int,
    n_clusters: int,
    clustering_method: str,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str,
    quantize_grid: str,
    transpose_semitones: int,
    output_dir: str,
    progress=gr.Progress(),
):
    if not drum_file and not mix_file:
        raise gr.Error("Upload a full song for automatic separation, or an isolated drum stem (.wav).")

    try:
        if not drum_file:
            progress(0.05, desc="Starting six-stem separation")
            stems = separate_6_stems(
                mix_file,
                cache_root=Path(output_dir or "./output") / "stem_cache",
                progress_cb=lambda message, fraction: progress(fraction, desc=message),
            )
            drum_file = str(stems["drums"])
            if not bass_file:
                bass_file = str(stems["bass"])

        result = run_pipeline(
            drum_wav_path=drum_file,
            bpm=bpm,
            target_bars=target_bars,
            bass_wav_path=bass_file,
            n_clusters=n_clusters,
            clustering_method=clustering_method,
            max_decay_ms=max_decay_ms,
            tail_release_ms=tail_release_ms,
            decay_curve=decay_curve,
            quantize_grid=quantize_grid,
            transpose_semitones=transpose_semitones,
            start_bar=start_bar,
            end_bar=end_bar,
            output_dir=output_dir or "./output",
        )
    except Exception as exc:
        raise gr.Error(f"Processing failed: {exc}") from exc

    return _format_outputs(result, note_prefix="Done!")


def _rerender_only(
    prev_result: PipelineOutput | None,
    max_decay_ms: float,
    tail_release_ms: float,
    decay_curve: str,
):
    if prev_result is None:
        raise gr.Error("Run 'Convert to Yamaha PSR-SX700 Kit + MIDI' first before re-rendering decay.")

    try:
        updated = rerender_decay_and_preview(
            prev=prev_result,
            max_decay_ms=max_decay_ms,
            tail_release_ms=tail_release_ms,
            decay_curve=decay_curve,
        )
    except Exception as exc:
        raise gr.Error(f"Re-render failed: {exc}") from exc

    return _format_outputs(
        updated,
        note_prefix=f"Re-rendered decay ({max_decay_ms:.0f}ms max, {tail_release_ms:.0f}ms {decay_curve} release)!",
    )


def build_ui() -> gr.Blocks:
    """Create the Stem2YamahaSX Gradio interface."""
    dark_css = """
    .gradio-container { background: #020617 !important; color: #e2e8f0 !important; }
    .block, .form, .panel { background: rgba(15, 23, 42, .94) !important; border-color: rgba(30, 58, 138, .5) !important; }
    button.primary { background: #2563eb !important; border-color: #2563eb !important; }
    button.primary:hover { background: #3b82f6 !important; }
    h1, h2, h3 { color: #f8fafc !important; }
    label, .prose { color: #cbd5e1 !important; }
    """
    with gr.Blocks(
        title="Stem2YamahaSX Studio — PSR-SX700 Kit & Style Builder",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="cyan", neutral_hue="slate"),
        css=dark_css,
    ) as demo:
        pipeline_state = gr.State(value=None)

        gr.Markdown(
            "# Stem2YamahaSX Studio\n"
            "Separate a full song locally with Demucs, or upload pre-separated stems, then build a Yamaha Expansion Manager (YEM) "
            "one-shot kit and Format 1 style MIDI for the **Yamaha PSR-SX700**."
        )

        with gr.Row():
            with gr.Column(scale=1):
                mix_input = gr.Audio(label="Full Song (.mp3/.wav, Demucs 6-stem separation)", type="filepath")
                drum_input = gr.Audio(label="Or Isolated Drum Stem (.wav)", type="filepath")
                bass_input = gr.Audio(label="Optional Isolated Bass Stem (.wav)", type="filepath")

                with gr.Row():
                    bpm_input = gr.Number(label="Target BPM", value=102.0, precision=2)
                    bars_input = gr.Number(label="Target Loop Length (Bars)", value=2, precision=0, minimum=1, maximum=32)

                with gr.Row():
                    start_bar_input = gr.Number(label="Trim Start Bar (0 = Full)", value=0, precision=0, minimum=0)
                    end_bar_input = gr.Number(label="Trim End Bar (0 = Full)", value=0, precision=0, minimum=0)

                clusters_slider = gr.Slider(
                    label="Number of Drum Clusters (N)",
                    minimum=4,
                    maximum=MAX_CLUSTERS,
                    step=1,
                    value=6,
                )
                with gr.Row():
                    cluster_method_dd = gr.Dropdown(
                        label="Clustering Method",
                        choices=list(CLUSTERING_METHODS),
                        value="Agglomerative",
                    )
                    quantize_dd = gr.Dropdown(
                        label="Quantize Grid",
                        choices=list(QUANTIZE_OPTIONS),
                        value="1/16",
                    )

                with gr.Row():
                    max_decay_slider = gr.Slider(
                        label="Max One-Shot Decay (ms)",
                        minimum=150,
                        maximum=1200,
                        step=25,
                        value=500,
                    )
                    tail_release_slider = gr.Slider(
                        label="Tail Release / Fade-Out (ms)",
                        minimum=50,
                        maximum=600,
                        step=10,
                        value=200,
                    )

                with gr.Row():
                    decay_curve_dd = gr.Dropdown(
                        label="Decay / Release Curve",
                        choices=list(DECAY_CURVES),
                        value="Cosine",
                    )
                    transpose_input = gr.Number(
                        label="Bass Transpose (Semitones)",
                        value=0,
                        precision=0,
                        minimum=-24,
                        maximum=24,
                    )

                output_dir_input = gr.Textbox(label="Output Folder", value="./output")
                with gr.Row():
                    run_btn = gr.Button("Convert to Yamaha PSR-SX700 Kit + MIDI", variant="primary")
                    rerender_btn = gr.Button("Re-render Decay & Preview (Instant)")

            with gr.Column(scale=1):
                status_md = gr.Markdown("Upload a drum stem and click **Convert** to begin.")
                preview_audio = gr.Audio(
                    label="Preview Reconstructed Beat (Extracted One-Shots + Synth Bass)",
                    type="filepath",
                )

                gr.Markdown("### Individual One-Shot Audition")
                oneshot_players = [
                    gr.Audio(label=f"Hit {i + 1}", type="filepath", visible=False)
                    for i in range(MAX_CLUSTERS)
                ]

                with gr.Row():
                    midi_download = gr.File(label="Download output_style.mid")
                    zip_download = gr.File(label="Download export_kit.zip")
                kit_downloads = gr.File(label="Extracted YEM Drum One-Shots (export_kit/)", file_count="multiple")
                guide_box = gr.Textbox(label="YEM_mapping_guide.txt", lines=16)

        all_outputs = [
            pipeline_state,
            status_md,
            preview_audio,
            midi_download,
            zip_download,
            kit_downloads,
            guide_box,
            *oneshot_players,
        ]

        run_btn.click(
            fn=_convert_stems,
            inputs=[
                drum_input,
                mix_input,
                bass_input,
                bpm_input,
                bars_input,
                start_bar_input,
                end_bar_input,
                clusters_slider,
                cluster_method_dd,
                max_decay_slider,
                tail_release_slider,
                decay_curve_dd,
                quantize_dd,
                transpose_input,
                output_dir_input,
            ],
            outputs=all_outputs,
        )

        rerender_btn.click(
            fn=_rerender_only,
            inputs=[
                pipeline_state,
                max_decay_slider,
                tail_release_slider,
                decay_curve_dd,
            ],
            outputs=all_outputs,
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(inbrowser=True)
