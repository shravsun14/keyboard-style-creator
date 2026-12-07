"""Configuration constants, Yamaha PSR-SX700 channels, and 15 Style slots."""

from __future__ import annotations

SAMPLE_RATE = 44100
TICKS_PER_BEAT = 480
BEATS_PER_BAR = 4

TARGET_PEAK_DBFS = -0.3
TARGET_PEAK_LINEAR = 10 ** (TARGET_PEAK_DBFS / 20.0)
SILENCE_THRESHOLD_DB = -50.0
FADE_MS = 5.0

# Yamaha PSR-SX700 Style MIDI Channels (0-indexed)
CH_RHY1 = 8    # Channel 9:  Rhythm 1 (secondary high-freq perc)
CH_RHY2 = 9    # Channel 10: Rhythm 2 (Main Extracted Drum Kit)
CH_BASS = 10   # Channel 11: Bass
CH_CHD1 = 11   # Channel 12: Chord 1 (Guitar)
CH_CHD2 = 12   # Channel 13: Chord 2 (Piano)
CH_PAD = 13    # Channel 14: Pad (Sustained strings/chords)
CH_PHR1 = 14   # Channel 15: Phrase 1 (Lead riff / hook 1)
CH_PHR2 = 15   # Channel 16: Phrase 2 (Lead riff / hook 2)

# Keep legacy aliases for backward compatibility
DRUM_MIDI_CHANNEL = CH_RHY2
BASS_MIDI_CHANNEL = CH_BASS

YAMAHA_CHANNELS: dict[str, int] = {
    "Rhy1": CH_RHY1,
    "Rhy2": CH_RHY2,
    "Bass": CH_BASS,
    "Chd1": CH_CHD1,
    "Chd2": CH_CHD2,
    "Pad": CH_PAD,
    "Phr1": CH_PHR1,
    "Phr2": CH_PHR2,
}

# Velocity ranges
MIN_VELOCITY = 75
MAX_VELOCITY = 127
DRUM_VEL_MIN = 70
DRUM_VEL_MAX = 115
STYLE_VEL_MIN = 85
STYLE_VEL_MAX = 110

# Yamaha PSR-SX700 / GM Drum Map starting at C1 (MIDI 36) up to B3 (MIDI 71)
_BASE_YAMAHA_DRUM_MAP: list[tuple[int, str]] = [
    (36, "C1"),
    (38, "D1"),
    (40, "E1"),
    (41, "F1"),
    (42, "F#1"),
    (43, "G1"),
]
_NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
YAMAHA_DRUM_MAP: list[tuple[int, str]] = list(_BASE_YAMAHA_DRUM_MAP) + [
    (midi_n, f"{_NOTE_NAMES_SHARP[midi_n % 12]}{(midi_n // 12) - 2}")
    for midi_n in range(44, 72)
]

# Official 15 Yamaha PSR-SX700 Style Slots in standard sequential order
YAMAHA_STYLE_SLOTS: list[str] = [
    "INTRO 1",
    "INTRO 2",
    "INTRO 3",
    "MAIN A",
    "FILL IN AA",
    "MAIN B",
    "FILL IN BB",
    "MAIN C",
    "FILL IN CC",
    "MAIN D",
    "FILL IN DD",
    "ENDING 1",
    "ENDING 2",
    "ENDING 3",
]
# Note: Yamaha's 15th slot is BREAK (optional) or Intro/Main/Fill/Ending;
# let's include "BREAK" or keep the 14+1 = 15 slots:
# Intro 1-3 (3) + Main A-D (4) + Fill AA-DD (4) + Break (1) + Ending 1-3 (3) = 15!
YAMAHA_STYLE_SLOTS_15: list[str] = [
    "INTRO 1",
    "INTRO 2",
    "INTRO 3",
    "MAIN A",
    "FILL IN AA",
    "MAIN B",
    "FILL IN BB",
    "MAIN C",
    "FILL IN CC",
    "MAIN D",
    "FILL IN DD",
    "BREAK",
    "ENDING 1",
    "ENDING 2",
    "ENDING 3",
]

QUANTIZE_OPTIONS = ("Off", "1/16", "1/32")
CLUSTERING_METHODS = ("Agglomerative", "K-Means")
DECAY_CURVES = ("Cosine", "Exponential")
MAX_CLUSTERS = len(YAMAHA_DRUM_MAP)
