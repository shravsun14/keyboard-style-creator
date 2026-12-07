"""Yamaha PSR-SX700 compatible Standard MIDI File (Format 1) & Bar-Map exporter."""

from __future__ import annotations

from pathlib import Path

import mido

from .bass_processor import BassNoteEvent
from .config import (
    BASS_MIDI_CHANNEL,
    BEATS_PER_BAR,
    CH_BASS,
    CH_CHD1,
    CH_CHD2,
    CH_PAD,
    CH_PHR1,
    CH_PHR2,
    CH_RHY1,
    CH_RHY2,
    DRUM_MIDI_CHANNEL,
    TICKS_PER_BEAT,
    YAMAHA_STYLE_SLOTS_15,
)
from .drum_processor import DrumHitEvent
from .section_detector import SectionCandidate


def _sec_to_ticks(time_sec: float, bpm: float, ticks_per_beat: int = TICKS_PER_BEAT) -> int:
    """Convert seconds to integer MIDI ticks."""
    return max(0, int(round(time_sec * (bpm / 60.0) * ticks_per_beat)))


def _build_track_from_abs_events(
    track_name: str,
    abs_messages: list[tuple[int, int, mido.Message | mido.MetaMessage]],
    loop_end_ticks: int,
) -> mido.MidiTrack:
    """Sort absolute-tick MIDI messages and convert to delta-time MidiTrack."""
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("track_name", name=track_name, time=0))

    abs_messages.sort(key=lambda item: (item[0], item[1]))

    current_tick = 0
    for tick, _, msg in abs_messages:
        delta = max(0, tick - current_tick)
        track.append(msg.copy(time=delta))
        current_tick = max(current_tick, tick)

    eot_delta = max(0, loop_end_ticks - current_tick)
    track.append(mido.MetaMessage("end_of_track", time=eot_delta))
    return track


def _append_drum_events_to_msgs(
    drum_events: list[DrumHitEvent],
    offset_ticks: int,
    section_end_ticks: int,
    bpm: float,
    channel: int,
    out_msgs: list[tuple[int, int, mido.Message | mido.MetaMessage]],
) -> None:
    """Append drum note_on/note_off pairs with clean hold duration >= 120 ticks."""
    drum_ticks_by_note: dict[int, list[int]] = {}
    drum_onsets: list[tuple[int, int, int]] = []
    for ev in drum_events:
        on_tick = offset_ticks + _sec_to_ticks(ev.time_sec, bpm)
        if on_tick >= section_end_ticks:
            continue
        drum_ticks_by_note.setdefault(ev.midi_note, []).append(on_tick)
        drum_onsets.append((on_tick, ev.midi_note, ev.velocity))

    for ticks_list in drum_ticks_by_note.values():
        ticks_list.sort()

    min_gate_ticks = max(120, TICKS_PER_BEAT // 4)
    for on_tick, midi_note, velocity in drum_onsets:
        note_ticks = drum_ticks_by_note[midi_note]
        later_ticks = [t for t in note_ticks if t > on_tick]
        if later_ticks:
            next_same_tick = later_ticks[0]
            hold_ticks = max(min_gate_ticks, next_same_tick - on_tick - 10)
            off_tick = min(section_end_ticks, next_same_tick - 10, on_tick + hold_ticks)
        else:
            off_tick = min(section_end_ticks, max(on_tick + min_gate_ticks, section_end_ticks - 10))

        if off_tick <= on_tick:
            off_tick = min(section_end_ticks, on_tick + 60)

        out_msgs.append((on_tick, 1, mido.Message("note_on", channel=channel, note=midi_note, velocity=velocity)))
        out_msgs.append((off_tick, 0, mido.Message("note_off", channel=channel, note=midi_note, velocity=0)))


def export_style_midi(
    output_midi_path: str | Path,
    bpm: float,
    target_bars: int,
    drum_events: list[DrumHitEvent],
    bass_events: list[BassNoteEvent] | None = None,
) -> Path:
    """Export a clean single-section Format 1 MIDI file without GM System On or MSB 127."""
    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    loop_end_ticks = target_bars * BEATS_PER_BAR * TICKS_PER_BEAT

    conductor = mido.MidiTrack()
    conductor.append(mido.MetaMessage("track_name", name="Tempo_Conductor", time=0))
    conductor.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    conductor.append(mido.MetaMessage("end_of_track", time=loop_end_ticks))
    mid.tracks.append(conductor)

    drum_msgs: list[tuple[int, int, mido.Message | mido.MetaMessage]] = []
    _append_drum_events_to_msgs(drum_events, 0, loop_end_ticks, bpm, DRUM_MIDI_CHANNEL, drum_msgs)
    mid.tracks.append(_build_track_from_abs_events("Drums_Ch10", drum_msgs, loop_end_ticks))

    if bass_events:
        bass_msgs: list[tuple[int, int, mido.Message | mido.MetaMessage]] = []
        for bev in bass_events:
            on_tick = _sec_to_ticks(bev.start_sec, bpm)
            dur_ticks = max(30, _sec_to_ticks(bev.duration_sec, bpm))
            off_tick = min(loop_end_ticks, on_tick + dur_ticks)
            if off_tick <= on_tick:
                off_tick = on_tick + 30
            bass_msgs.append((on_tick, 1, mido.Message("note_on", channel=BASS_MIDI_CHANNEL, note=bev.midi_note, velocity=bev.velocity)))
            bass_msgs.append((off_tick, 0, mido.Message("note_off", channel=BASS_MIDI_CHANNEL, note=bev.midi_note, velocity=0)))
        mid.tracks.append(_build_track_from_abs_events("Bass_Ch11", bass_msgs, loop_end_ticks))

    out_path = Path(output_midi_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_path))
    return out_path


def export_multi_section_style_midi(
    output_midi_path: str | Path,
    bar_map_path: str | Path,
    bpm: float,
    slot_to_candidate: dict[str, SectionCandidate],
    section_key_label: str = "Cmin",
) -> tuple[Path, str]:
    """Export sequential multi-section Format 1 MIDI (Ch 9-16) + MIDI_to_Style_Bar_Map.txt."""
    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    ticks_per_bar = BEATS_PER_BAR * TICKS_PER_BEAT

    conductor_msgs: list[tuple[int, int, mido.Message | mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8)),
        (0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))),
    ]

    channel_msgs: dict[int, list[tuple[int, int, mido.Message | mido.MetaMessage]]] = {
        ch: [] for ch in (CH_RHY1, CH_RHY2, CH_BASS, CH_CHD1, CH_CHD2, CH_PAD, CH_PHR1, CH_PHR2)
    }

    bar_map_lines = [
        "======================================================================",
        "Stem2YamahaSX Studio — MIDI Song to Style Bar-Map Cheat Sheet",
        "======================================================================",
        f"BPM: {bpm:.2f} | Time Sig: 4/4 | Section Key: {section_key_label}",
        "Format: Standard MIDI File Format 1 (480 TPB) — No GM Reset / No MSB 127",
        "",
        f"{'Slot':<14} | {'Bars':<11} | {'Len':<5} | {'Source'}",
        "-" * 68,
    ]

    current_bar = 1
    current_tick = 0

    for slot in YAMAHA_STYLE_SLOTS_15:
        cand = slot_to_candidate.get(slot)
        if cand is None:
            continue

        sec_ticks = cand.bars * ticks_per_bar
        end_tick = current_tick + sec_ticks
        conductor_msgs.append((current_tick, 0, mido.MetaMessage("marker", text=slot)))

        # Drums on Ch 10 (0-indexed 9)
        _append_drum_events_to_msgs(cand.drum_events, current_tick, end_tick, bpm, CH_RHY2, channel_msgs[CH_RHY2])

        # Melodic channels 11..16 (0-indexed 10..15)
        for ch, evs in cand.melodic_events.items():
            if ch not in channel_msgs:
                continue
            for ev in evs:
                on_tick = current_tick + _sec_to_ticks(ev.start_sec, bpm)
                if on_tick >= end_tick:
                    continue
                dur_ticks = max(30, _sec_to_ticks(ev.duration_sec, bpm))
                off_tick = min(end_tick, on_tick + dur_ticks)
                if off_tick <= on_tick:
                    off_tick = min(end_tick, on_tick + 30)
                channel_msgs[ch].append((on_tick, 1, mido.Message("note_on", channel=ch, note=ev.midi_note, velocity=ev.velocity)))
                channel_msgs[ch].append((off_tick, 0, mido.Message("note_off", channel=ch, note=ev.midi_note, velocity=0)))

        end_bar = current_bar + cand.bars - 1
        bar_span = f"Bar {current_bar}" if cand.bars == 1 else f"Bars {current_bar}-{end_bar}"
        src_badge = "AI-Generated Variation" if cand.ai_generated else f"{cand.source_label} ({cand.track_name} {cand.timestamp_label})"
        bar_map_lines.append(f"{slot:<14} | {bar_span:<11} | {cand.bars:<5} | {src_badge}")

        current_bar += cand.bars
        current_tick = end_tick

    total_ticks = max(ticks_per_bar, current_tick)
    mid.tracks.append(_build_track_from_abs_events("Conductor_Markers", conductor_msgs, total_ticks))

    channel_track_names = [
        (CH_RHY1, "Rhy1_Ch09"),
        (CH_RHY2, "Rhy2_Drums_Ch10"),
        (CH_BASS, "Bass_Ch11"),
        (CH_CHD1, "Chd1_Guitar_Ch12"),
        (CH_CHD2, "Chd2_Piano_Ch13"),
        (CH_PAD, "Pad_Ch14"),
        (CH_PHR1, "Phr1_Ch15"),
        (CH_PHR2, "Phr2_Ch16"),
    ]
    for ch, name in channel_track_names:
        if channel_msgs[ch] or ch == CH_RHY2:
            mid.tracks.append(_build_track_from_abs_events(name, channel_msgs[ch], total_ticks))

    out_mid = Path(output_midi_path)
    out_mid.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_mid))

    bar_map_lines.extend([
        "",
        "----------------------------------------------------------------------",
        "PSR-SX700 MIDI SONG TO STYLE IMPORT NOTES:",
        "1. Load output_style.mid in Style Creator -> Assembly / MIDI Song to Style.",
        "2. Assign your custom YEM Expansion Drum Kit to Rhythm 2 (Channel 10).",
        "3. Channels 11-16 are transposed to C root for Yamaha chord recognition.",
        "======================================================================",
    ])
    bar_map_text = "\n".join(bar_map_lines) + "\n"
    out_map = Path(bar_map_path)
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_map.write_text(bar_map_text, encoding="utf-8")

    return out_mid, bar_map_text
