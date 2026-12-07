"""Generate the YEM_mapping_guide.txt file for Yamaha Expansion Manager & PSR-SX700."""

from __future__ import annotations

from pathlib import Path

from .drum_processor import DrumClusterInfo


def write_yem_mapping_guide(
    output_path: str | Path,
    clusters: list[DrumClusterInfo],
    bpm: float,
    target_bars: int,
    has_bass: bool,
    transpose_semitones: int,
) -> tuple[Path, str]:
    """Write YEM_mapping_guide.txt and return (path, content)."""
    lines = [
        "======================================================================",
        "Stem2YamahaSX — Yamaha Expansion Manager (YEM) & PSR-SX700 Guide",
        "======================================================================",
        f"BPM: {bpm:.2f} | Loop Length: {target_bars} bars (4/4)",
        f"Bass Track Included: {'Yes (MIDI Ch 11 / 0-indexed Ch 10)' if has_bass else 'No'}",
    ]
    if has_bass:
        lines.append(f"Bass Transposition Applied: {transpose_semitones:+d} semitones")

    lines.extend([
        "",
        "----------------------------------------------------------------------",
        "1. DRUM ONE-SHOT KEY MAPPING (export_kit/)",
        "   Format: 16-bit, 44.1 kHz PCM WAV | Peak: -0.3 dBFS",
        "----------------------------------------------------------------------",
        f"{'Filename':<22} | {'MIDI':<4} | {'Key':<4} | {'Centroid':<10} | {'Hits'}",
        "-" * 64,
    ])

    for cl in clusters:
        lines.append(
            f"{cl.filename:<22} | {cl.midi_note:<4} | {cl.note_name:<4} | "
            f"{cl.centroid_hz:>7.1f} Hz | {cl.hit_count}"
        )

    lines.extend([
        "",
        "----------------------------------------------------------------------",
        "2. HOW TO IMPORT INTO YAMAHA EXPANSION MANAGER (YEM)",
        "----------------------------------------------------------------------",
        "1. Open YEM -> Create or select your Custom Pack -> Create a New Drum Kit.",
        "2. Drag each WAV from `export_kit/` onto its exact matching key",
        "   (e.g., `36_C1_Hit1.wav` -> C1 / Note 36, `38_D1_Hit2.wav` -> D1 / Note 38).",
        "3. Set each key's Receive Note Off = Off (One-Shot) for natural decay.",
        "4. Export/Install the Expansion Pack (.ppi/.ppf) to your PSR-SX700 via USB.",
        "",
        "----------------------------------------------------------------------",
        "3. HOW TO USE `output_style.mid` ON THE PSR-SX700",
        "----------------------------------------------------------------------",
        "1. Copy `output_style.mid` to a USB drive.",
        "2. On PSR-SX700: Menu -> Style Creator -> Basic -> Rec/Edit -> Import SMF",
        "   (or load via Song/Style Creator Assembly).",
        "   - MIDI Channel 10 (Rhythm 2) is pre-mapped to your C1.. keys.",
        "   - MIDI Channel 11 (Bass) is ready for Yamaha's chord recognition engine.",
        "   - Note: `output_style.mid` omits GM System On & MSB 127 bank locks so",
        "     you can freely assign your custom User/Expansion Drum Kit on Ch 10.",
        "3. Combine with copied Guitar/Pad/Phrase tracks in the Assembly tab.",
        "======================================================================",
    ])

    content = "\n".join(lines) + "\n"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return out, content
