"""Stage 4: Intelligent section detection, candidate extraction, and AI gap-filling."""

from __future__ import annotations

from dataclasses import dataclass, field
import uuid

import librosa
import numpy as np

from .config import (
    BEATS_PER_BAR,
    CH_BASS,
    CH_CHD1,
    CH_CHD2,
    CH_PAD,
    CH_PHR1,
    CH_PHR2,
    CH_RHY1,
    CH_RHY2,
    SAMPLE_RATE,
    STYLE_VEL_MAX,
    STYLE_VEL_MIN,
    YAMAHA_STYLE_SLOTS_15,
)
from .drum_processor import DrumClusterInfo, DrumHitEvent
from .melodic_transcriber import MidiNoteEvent


@dataclass
class SectionCandidate:
    """A candidate musical section (extracted from audio or AI-generated variation)."""

    candidate_id: str
    category: str          # "Intro", "Main", "Fill", "Ending"
    suggested_slot: str    # e.g. "MAIN A", "FILL IN AA", "INTRO 1", "ENDING 1"
    track_index: int
    track_name: str
    start_bar: int
    bars: int
    start_sec: float
    end_sec: float
    energy_score: float    # 0.0 .. 1.0
    density_score: float   # 0.0 .. 1.0
    ai_generated: bool = False
    source_label: str = "Extracted from Audio"
    drum_events: list[DrumHitEvent] = field(default_factory=list)
    melodic_events: dict[int, list[MidiNoteEvent]] = field(default_factory=dict)

    @property
    def timestamp_label(self) -> str:
        if self.ai_generated:
            return "Synthesized Variation"
        s_m, s_s = divmod(int(round(self.start_sec)), 60)
        e_m, e_s = divmod(int(round(self.end_sec)), 60)
        return f"{s_m}:{s_s:02d}–{e_m}:{e_s:02d}"


def _slice_events_for_window(
    drum_events: list[DrumHitEvent],
    melodic_events: dict[int, list[MidiNoteEvent]],
    start_sec: float,
    end_sec: float,
) -> tuple[list[DrumHitEvent], dict[int, list[MidiNoteEvent]]]:
    """Slice and time-rebase drum & melodic MIDI events to [0, end_sec - start_sec)."""
    dur = end_sec - start_sec
    d_out = [
        DrumHitEvent(
            time_sec=ev.time_sec - start_sec,
            midi_note=ev.midi_note,
            velocity=ev.velocity,
            cluster_id=ev.cluster_id,
        )
        for ev in drum_events
        if start_sec - 1e-4 <= ev.time_sec < end_sec - 1e-4
    ]
    m_out: dict[int, list[MidiNoteEvent]] = {}
    for ch, evs in melodic_events.items():
        ch_list = []
        for mev in evs:
            if start_sec - 1e-4 <= mev.start_sec < end_sec - 1e-4:
                rel_start = max(0.0, mev.start_sec - start_sec)
                rel_dur = min(mev.duration_sec, dur - rel_start)
                if rel_dur > 0.02:
                    ch_list.append(
                        MidiNoteEvent(
                            channel=ch,
                            start_sec=rel_start,
                            duration_sec=rel_dur,
                            midi_note=mev.midi_note,
                            velocity=mev.velocity,
                        )
                    )
        m_out[ch] = ch_list
    return d_out, m_out


def _compute_bar_metrics(
    drum_audio: np.ndarray,
    full_audio: np.ndarray,
    bpm: float,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-bar RMS energy, drum onset density, and spectral novelty."""
    bar_sec = BEATS_PER_BAR * 60.0 / bpm
    bar_samples = max(1, int(round(bar_sec * sr)))
    n_bars = max(1, len(full_audio) // bar_samples)

    rms_vals = np.zeros(n_bars, dtype=np.float64)
    onset_vals = np.zeros(n_bars, dtype=np.float64)

    onset_samples = librosa.onset.onset_detect(y=drum_audio, sr=sr, backtrack=True, units="samples")
    for b in range(n_bars):
        s0 = b * bar_samples
        s1 = min(len(full_audio), (b + 1) * bar_samples)
        seg = full_audio[s0:s1]
        rms_vals[b] = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0
        onset_vals[b] = float(np.sum((onset_samples >= s0) & (onset_samples < s1)))

    if float(np.max(rms_vals)) > 0:
        rms_vals /= float(np.max(rms_vals))
    if float(np.max(onset_vals)) > 0:
        onset_vals /= float(np.max(onset_vals))

    novelty = np.abs(np.diff(rms_vals, prepend=rms_vals[0])) + np.abs(np.diff(onset_vals, prepend=onset_vals[0]))
    if float(np.max(novelty)) > 0:
        novelty /= float(np.max(novelty))

    return rms_vals, onset_vals, novelty


def extract_candidates_for_track(
    track_index: int,
    track_name: str,
    drum_audio: np.ndarray,
    full_audio: np.ndarray,
    drum_events: list[DrumHitEvent],
    melodic_events: dict[int, list[MidiNoteEvent]],
    bpm: float,
    main_bars: int = 4,
) -> list[SectionCandidate]:
    """Analyze a single track and extract Intro, Main, Fill, and Ending candidates."""
    bar_sec = BEATS_PER_BAR * 60.0 / bpm
    rms_vals, onset_vals, novelty = _compute_bar_metrics(drum_audio, full_audio, bpm=bpm)
    n_bars = len(rms_vals)
    candidates: list[SectionCandidate] = []

    def make_cand(cat: str, slot: str, s_bar: int, bars: int, e_score: float, d_score: float) -> SectionCandidate:
        s_sec = s_bar * bar_sec
        e_sec = (s_bar + bars) * bar_sec
        d_evs, m_evs = _slice_events_for_window(drum_events, melodic_events, s_sec, e_sec)
        return SectionCandidate(
            candidate_id=uuid.uuid4().hex[:10],
            category=cat,
            suggested_slot=slot,
            track_index=track_index,
            track_name=track_name,
            start_bar=s_bar,
            bars=bars,
            start_sec=s_sec,
            end_sec=e_sec,
            energy_score=float(np.clip(e_score, 0.0, 1.0)),
            density_score=float(np.clip(d_score, 0.0, 1.0)),
            ai_generated=False,
            drum_events=d_evs,
            melodic_events=m_evs,
        )

    # 1. Intro candidate (opening 1-4 bars)
    intro_bars = min(main_bars, max(1, min(4, n_bars)))
    candidates.append(
        make_cand(
            "Intro",
            "INTRO 1",
            0,
            intro_bars,
            float(np.mean(rms_vals[:intro_bars])),
            float(np.mean(onset_vals[:intro_bars])),
        )
    )

    # 2. Ending candidate (final 1-4 bars)
    ending_bars = min(main_bars, max(1, min(4, n_bars)))
    end_start_bar = max(0, n_bars - ending_bars)
    candidates.append(
        make_cand(
            "Ending",
            "ENDING 1",
            end_start_bar,
            ending_bars,
            float(np.mean(rms_vals[end_start_bar:])),
            float(np.mean(onset_vals[end_start_bar:])),
        )
    )

    # 3. Main groove candidates (sliding window of `main_bars`, or full clip if short)
    eff_main_bars = min(main_bars, n_bars)
    step = max(1, eff_main_bars // 2)
    scored_mains: list[tuple[float, int, float, float]] = []
    for b in range(0, max(1, n_bars - eff_main_bars + 1), step):
        e_mean = float(np.mean(rms_vals[b : b + eff_main_bars]))
        d_mean = float(np.mean(onset_vals[b : b + eff_main_bars]))
        if e_mean > 0.05 or n_bars <= eff_main_bars:
            scored_mains.append((0.6 * e_mean + 0.4 * d_mean, b, e_mean, d_mean))

    scored_mains.sort(key=lambda x: x[0])
    # Pick up to 4 representative energy tiers from this track
    if scored_mains:
        idxs = sorted(set(np.linspace(0, len(scored_mains) - 1, min(4, len(scored_mains)), dtype=int)))
        for idx in idxs:
            _, b, e_m, d_m = scored_mains[idx]
            candidates.append(make_cand("Main", "MAIN B", b, eff_main_bars, e_m, d_m))

    # 4. Fill-In candidates (1-bar regions with high novelty / drum onset spikes)
    if n_bars >= 2:
        fill_scores = [
            (0.65 * novelty[b] + 0.35 * onset_vals[b], b, rms_vals[b], onset_vals[b])
            for b in range(1, n_bars - 1)
        ]
        fill_scores.sort(key=lambda x: x[0], reverse=True)
        for _, b, e_v, d_v in fill_scores[:3]:
            candidates.append(make_cand("Fill", "FILL IN AA", b, 1, e_v, d_v))
    else:
        candidates.append(make_cand("Fill", "FILL IN AA", 0, 1, rms_vals[0], onset_vals[0]))

    return candidates


def _build_ai_fill(
    slot: str,
    bpm: float,
    clusters: list[DrumClusterInfo],
    intensity: float = 0.7,
) -> SectionCandidate:
    """Synthesize a clean 1-bar snare/tom/kick build fill using the extracted drum kit."""
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0  # 1/16th
    notes = [cl.midi_note for cl in clusters] or [36, 38, 40, 42]
    kick = notes[0]
    snare = notes[min(1, len(notes) - 1)]
    tom_or_perc = notes[min(2, len(notes) - 1)]
    hat = notes[-1]

    d_evs: list[DrumHitEvent] = []
    for step in range(16):
        t = step * step_sec
        if step in (0, 8):
            d_evs.append(DrumHitEvent(time_sec=t, midi_note=kick, velocity=100, cluster_id=0))
        if step % 2 == 0 and step < 8:
            d_evs.append(DrumHitEvent(time_sec=t, midi_note=hat, velocity=82, cluster_id=len(notes) - 1))
        if step in (4, 10, 12, 13, 14, 15):
            vel = int(75 + intensity * 35 * (step / 15.0))
            note = snare if step in (4, 12, 14) else tom_or_perc
            d_evs.append(DrumHitEvent(time_sec=t, midi_note=note, velocity=min(115, vel), cluster_id=1))

    return SectionCandidate(
        candidate_id=uuid.uuid4().hex[:10],
        category="Fill",
        suggested_slot=slot,
        track_index=-1,
        track_name="AI Generator",
        start_bar=0,
        bars=1,
        start_sec=0.0,
        end_sec=4.0 * beat_sec,
        energy_score=intensity,
        density_score=0.85,
        ai_generated=True,
        drum_events=d_evs,
        melodic_events={},
    )


def _derive_thinned_variation(
    base: SectionCandidate,
    slot: str,
    category: str,
    keep_channels: set[int],
    energy_scale: float,
) -> SectionCandidate:
    """Create an AI-generated variation by thinning or reshaping a base groove."""
    new_melodic = {
        ch: [
            MidiNoteEvent(
                channel=ev.channel,
                start_sec=ev.start_sec,
                duration_sec=ev.duration_sec,
                midi_note=ev.midi_note,
                velocity=int(np.clip(round(ev.velocity * energy_scale), STYLE_VEL_MIN, STYLE_VEL_MAX)),
            )
            for ev in evs
        ]
        for ch, evs in base.melodic_events.items()
        if ch in keep_channels
    }
    new_drums = [
        DrumHitEvent(
            time_sec=ev.time_sec,
            midi_note=ev.midi_note,
            velocity=int(np.clip(round(ev.velocity * energy_scale), 70, 115)),
            cluster_id=ev.cluster_id,
        )
        for ev in base.drum_events
        if (CH_RHY2 in keep_channels or ev.cluster_id == 0)
    ]
    return SectionCandidate(
        candidate_id=uuid.uuid4().hex[:10],
        category=category,
        suggested_slot=slot,
        track_index=base.track_index,
        track_name="AI Generator",
        start_bar=base.start_bar,
        bars=base.bars,
        start_sec=base.start_sec,
        end_sec=base.end_sec,
        energy_score=float(np.clip(base.energy_score * energy_scale, 0.1, 1.0)),
        density_score=float(np.clip(base.density_score * energy_scale, 0.1, 1.0)),
        ai_generated=True,
        drum_events=new_drums,
        melodic_events=new_melodic,
    )


def curate_and_fill_slots(
    candidates: list[SectionCandidate],
    bpm: float,
    clusters: list[DrumClusterInfo],
) -> tuple[list[SectionCandidate], dict[str, str]]:
    """Rank candidates, auto-assign the 15 Yamaha slots, and generate AI fallbacks for gaps."""
    mains = sorted([c for c in candidates if c.category == "Main"], key=lambda c: c.energy_score)
    fills = sorted([c for c in candidates if c.category == "Fill"], key=lambda c: c.density_score, reverse=True)
    intros = [c for c in candidates if c.category == "Intro"]
    endings = [c for c in candidates if c.category == "Ending"]

    slot_map: dict[str, str] = {}
    all_cands = list(candidates)

    # Assign Main A..D by ascending energy
    main_slots = ["MAIN A", "MAIN B", "MAIN C", "MAIN D"]
    if mains:
        for i, slot in enumerate(main_slots):
            if i < len(mains):
                mains[i].suggested_slot = slot
                slot_map[slot] = mains[i].candidate_id
            else:
                keep = {CH_RHY2, CH_BASS} if i == 0 else {CH_RHY2, CH_BASS, CH_CHD1, CH_CHD2, CH_PAD, CH_PHR1}
                ai_main = _derive_thinned_variation(
                    mains[min(i, len(mains) - 1)],
                    slot=slot,
                    category="Main",
                    keep_channels=keep,
                    energy_scale=0.82 + 0.06 * i,
                )
                all_cands.append(ai_main)
                slot_map[slot] = ai_main.candidate_id
    else:
        for slot in main_slots:
            ai_m = _build_ai_fill(slot, bpm, clusters, intensity=0.65)
            ai_m.category = "Main"
            all_cands.append(ai_m)
            slot_map[slot] = ai_m.candidate_id

    # Assign Fill AA..DD + BREAK
    fill_slots = ["FILL IN AA", "FILL IN BB", "FILL IN CC", "FILL IN DD", "BREAK"]
    for i, slot in enumerate(fill_slots):
        if i < len(fills):
            fills[i].suggested_slot = slot
            slot_map[slot] = fills[i].candidate_id
        else:
            ai_f = _build_ai_fill(slot, bpm, clusters, intensity=min(1.0, 0.55 + 0.1 * i))
            all_cands.append(ai_f)
            slot_map[slot] = ai_f.candidate_id

    # Assign Intro 1..3
    intro_slots = ["INTRO 1", "INTRO 2", "INTRO 3"]
    for i, slot in enumerate(intro_slots):
        if i < len(intros):
            intros[i].suggested_slot = slot
            slot_map[slot] = intros[i].candidate_id
        else:
            base = intros[0] if intros else mains[0]
            ai_in = _derive_thinned_variation(
                base,
                slot=slot,
                category="Intro",
                keep_channels={CH_RHY2, CH_PAD, CH_PHR1},
                energy_scale=0.85,
            )
            all_cands.append(ai_in)
            slot_map[slot] = ai_in.candidate_id

    # Assign Ending 1..3
    ending_slots = ["ENDING 1", "ENDING 2", "ENDING 3"]
    for i, slot in enumerate(ending_slots):
        if i < len(endings):
            endings[i].suggested_slot = slot
            slot_map[slot] = endings[i].candidate_id
        else:
            base = endings[0] if endings else mains[-1]
            ai_end = _derive_thinned_variation(
                base,
                slot=slot,
                category="Ending",
                keep_channels={CH_RHY2, CH_BASS, CH_CHD1, CH_PAD},
                energy_scale=0.8,
            )
            all_cands.append(ai_end)
            slot_map[slot] = ai_end.candidate_id

    # Ensure every slot in YAMAHA_STYLE_SLOTS_15 has a mapping
    for slot in YAMAHA_STYLE_SLOTS_15:
        if slot not in slot_map and all_cands:
            slot_map[slot] = all_cands[0].candidate_id

    return all_cands, slot_map
