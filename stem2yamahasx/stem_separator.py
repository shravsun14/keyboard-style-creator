"""Stage 2: 6-stem separation via Demucs (htdemucs_6s on Apple Silicon MPS) with disk caching."""

from __future__ import annotations

import hashlib
from pathlib import Path
import platform
from typing import Any, Callable

import numpy as np
import soundfile as sf

from .audio_utils import load_audio_mono
from .config import SAMPLE_RATE

STEM_NAMES = ("drums", "bass", "guitar", "piano", "vocals", "other")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_preferred_device() -> str:
    """Return 'mps' on Apple Silicon when available, else 'cpu'."""
    try:
        import torch  # type: ignore[import-not-found]

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def get_hardware_capabilities() -> dict[str, Any]:
    """Detect Apple Silicon vs Intel architecture and available ML backends."""
    arch = platform.machine().lower()
    is_apple_silicon = arch in ("arm64", "aarch64")
    mps_available = False
    demucs_installed = False
    basic_pitch_installed = False

    try:
        import torch  # type: ignore[import-not-found]

        mps_available = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except ImportError:
        pass

    try:
        import demucs  # type: ignore[import-not-found] # noqa: F401

        demucs_installed = True
    except ImportError:
        pass

    try:
        import basic_pitch  # type: ignore[import-not-found] # noqa: F401

        basic_pitch_installed = True
    except ImportError:
        pass

    return {
        "arch": arch,
        "is_apple_silicon": is_apple_silicon,
        "mps_available": mps_available,
        "demucs_installed": demucs_installed,
        "basic_pitch_installed": basic_pitch_installed,
        "device": "mps" if (is_apple_silicon and mps_available) else "cpu",
        "full_mix_separation_enabled": is_apple_silicon and mps_available and demucs_installed,
    }


def separate_6_stems(
    audio_path: str | Path,
    cache_root: str | Path = ".cache/stems",
    progress_cb: Callable[[str, float], None] | None = None,
) -> dict[str, Path]:
    """Separate a full-mix track into 6 stems using htdemucs_6s with SHA256 disk caching."""
    src = Path(audio_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Audio file not found: {src}")

    file_hash = _file_sha256(src)
    stem_dir = Path(cache_root).expanduser().resolve() / file_hash
    stem_dir.mkdir(parents=True, exist_ok=True)

    cached = {name: stem_dir / f"{name}.wav" for name in STEM_NAMES}
    if all(p.exists() and p.stat().st_size > 1000 for p in cached.values()):
        if progress_cb:
            progress_cb(f"Loaded cached 6 stems for {src.name}", 1.0)
        return cached

    device = get_preferred_device()
    if progress_cb:
        progress_cb(f"Separating 6 stems for {src.name} via htdemucs_6s ({device})...", 0.1)

    try:
        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]
        from demucs.apply import apply_model  # type: ignore[import-not-found]
        from demucs.pretrained import get_model  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Demucs / PyTorch is required for full-mix 6-stem separation. "
            "Install requirements.txt or upload pre-separated stems."
        ) from exc

    model = get_model("htdemucs_6s")
    model.to(device)
    model.eval()

    wav, sr = torchaudio.load(str(src))
    if sr != model.samplerate:
        wav = torchaudio.functional.resample(wav, sr, model.samplerate)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    elif wav.shape[0] > 2:
        wav = wav[:2, :]

    mix = wav.unsqueeze(0).to(device)
    if progress_cb:
        progress_cb(f"Running htdemucs_6s inference on {device}...", 0.35)

    with torch.no_grad():
        sources = apply_model(model, mix, device=device, split=True, overlap=0.25, progress=False)

    sources_np = sources.squeeze(0).cpu().numpy()  # (n_sources, 2, samples)
    for idx, name in enumerate(model.sources):
        if name not in cached:
            continue
        stem_audio = sources_np[idx].T  # (samples, 2)
        if model.samplerate != SAMPLE_RATE:
            import librosa

            left = librosa.resample(stem_audio[:, 0], orig_sr=model.samplerate, target_sr=SAMPLE_RATE)
            right = librosa.resample(stem_audio[:, 1], orig_sr=model.samplerate, target_sr=SAMPLE_RATE)
            stem_audio = np.stack([left, right], axis=1)
        sf.write(str(cached[name]), stem_audio.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")

    if progress_cb:
        progress_cb(f"6-stem separation complete for {src.name}", 1.0)
    return cached


def load_stem_arrays(stem_paths: dict[str, Path | str | None]) -> dict[str, np.ndarray]:
    """Load available stem paths into 44.1 kHz mono float32 arrays."""
    out: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        p = stem_paths.get(name)
        if p and Path(p).exists():
            out[name] = load_audio_mono(str(p), sr=SAMPLE_RATE)
    return out
