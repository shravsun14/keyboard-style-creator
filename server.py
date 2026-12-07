"""FastAPI backend for Stem2YamahaSX Studio."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.datastructures import UploadFile as StarletteUploadFile

from stem2yamahasx.config import MAX_CLUSTERS, YAMAHA_CHANNELS, YAMAHA_STYLE_SLOTS_15
from stem2yamahasx.drum_processor import DrumHitEvent
from stem2yamahasx.melodic_transcriber import MidiNoteEvent
from stem2yamahasx.stem_separator import get_hardware_capabilities, get_preferred_device
from stem2yamahasx.studio_pipeline import (
    INSTRUMENT_NAMES,
    StudioSession,
    export_session_midi,
    render_candidate_audition,
    rerender_session_decay,
    run_manual_slot_pipeline,
    run_studio_pipeline,
)

app = FastAPI(title="Stem2YamahaSX Studio")

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

JOBS: dict[str, dict[str, Any]] = {}
SESSIONS: dict[str, StudioSession] = {}


def _serialize_session(s: StudioSession) -> dict[str, Any]:
    return {
        "session_id": s.session_id,
        "target_bpm": s.target_bpm,
        "section_key_label": s.section_key_label,
        "transpose_semitones": s.transpose_semitones,
        "device": get_preferred_device(),
        "slots": YAMAHA_STYLE_SLOTS_15,
        "slot_assignments": s.slot_assignments,
        "channels": YAMAHA_CHANNELS,
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "midi_note": c.midi_note,
                "note_name": c.note_name,
                "filename": c.filename,
                "centroid_hz": round(c.centroid_hz, 1),
                "hit_count": c.hit_count,
                "clean_gap_ms": round(c.clean_gap_ms, 0),
                "audio_url": f"/api/kit/{s.session_id}/{quote(c.filename)}?t={int(time.time() * 1000)}",
            }
            for c in s.drum_result.clusters
        ],
        "candidates": [
            {
                "candidate_id": c.candidate_id,
                "category": c.category,
                "suggested_slot": c.suggested_slot,
                "track_name": c.track_name,
                "timestamp_label": c.timestamp_label,
                "bars": c.bars,
                "energy_score": round(c.energy_score, 3),
                "density_score": round(c.density_score, 3),
                "ai_generated": c.ai_generated,
                "source_label": "AI-Generated Variation" if c.ai_generated else c.source_label,
                "stem_bars": s.tracks[c.track_index].source_bars if 0 <= c.track_index < len(s.tracks) else {},
            }
            for c in s.candidates
        ],
        "main_previews": [
            {
                "slot": slot,
                "audio_url": f"/api/audition-file/{s.session_id}/{path.name}?t={int(time.time() * 1000)}",
            }
            for slot, path in s.main_previews.items()
        ],
        "guide_text": s.guide_text,
        "bar_map_text": s.bar_map_text,
        "downloads": {
            "midi": f"/api/download/{s.session_id}/output_style.mid",
            "kit_zip": f"/api/download/{s.session_id}/export_kit.zip",
            "yem_guide": f"/api/download/{s.session_id}/YEM_mapping_guide.txt",
            "bar_map": f"/api/download/{s.session_id}/MIDI_to_Style_Bar_Map.txt",
        },
    }


@app.post("/api/process-manual")
async def start_manual_processing(request: Request) -> dict[str, str]:
    """Start a style build from explicitly assigned slot/instrument files only."""
    form = await request.form()
    slot_ids = {slot.lower().replace(" ", "_"): slot for slot in YAMAHA_STYLE_SLOTS_15}
    job_id = uuid.uuid4().hex[:12]
    work_dir = Path("./output_studio") / job_id
    upload_dir = work_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    slot_files: dict[str, dict[str, str]] = {}
    bar_overrides: dict[str, dict[str, int | None]] = {}
    transpose_overrides: dict[str, dict[str, int | None]] = {}
    for field_name, value in form.multi_items():
        parts = field_name.split("__")
        if len(parts) != 3 or parts[1] not in slot_ids:
            continue
        _, slot_id, instrument = parts
        slot = slot_ids[slot_id]
        if instrument not in INSTRUMENT_NAMES:
            raise HTTPException(status_code=400, detail=f"Unsupported instrument: {instrument}")
        if field_name.startswith("bars__"):
            raw_value = str(value).strip()
            if raw_value:
                try:
                    bars = int(raw_value)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=f"Bar count for {slot} {instrument} must be a whole number.") from exc
                if not 1 <= bars <= 64:
                    raise HTTPException(status_code=400, detail=f"Bar count for {slot} {instrument} must be between 1 and 64.")
                bar_overrides.setdefault(slot, {})[instrument] = bars
            continue
        if field_name.startswith("semitones__"):
            raw_semi = str(value).strip()
            if raw_semi:
                try:
                    semi = int(raw_semi)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=f"Semitones for {slot} {instrument} must be an integer.") from exc
                if not -24 <= semi <= 24:
                    raise HTTPException(status_code=400, detail=f"Semitones for {slot} {instrument} must be between -24 and 24.")
                transpose_overrides.setdefault(slot, {})[instrument] = semi
            continue
        if not field_name.startswith("stem__") or not isinstance(value, StarletteUploadFile) or not value.filename:
            continue
        suffix = Path(value.filename).suffix.lower()
        if suffix not in {".wav", ".mp3", ".m4a", ".flac"}:
            raise HTTPException(status_code=400, detail=f"Unsupported audio format for {value.filename}; use WAV, MP3, M4A, or FLAC.")
        saved_path = upload_dir / f"{slot_id}_{instrument}_{uuid.uuid4().hex[:8]}{suffix}"
        saved_path.write_bytes(await value.read())
        slot_files.setdefault(slot, {})[instrument] = str(saved_path)

    if not slot_files:
        raise HTTPException(status_code=400, detail="Add at least one audio stem to a style slot.")
    if not any("drums" in stems for stems in slot_files.values()):
        raise HTTPException(status_code=400, detail="At least one imported slot needs a drum stem for the shared YEM kit.")

    def parse_float(name: str, default: float) -> float:
        try:
            return float(form.get(name, default))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"{name} must be numeric.") from exc

    override_bpm = parse_float("override_bpm", 0.0)
    transpose: int | None = None
    song_key = str(form.get("song_key", "Auto"))
    if song_key and not song_key.lower().startswith("auto"):
        from stem2yamahasx.analyzer import parse_song_key_to_transpose

        parsed_key = parse_song_key_to_transpose(song_key)
        if parsed_key is not None:
            transpose = parsed_key[2]
    else:
        raw_transpose = str(form.get("override_transpose", "")).strip()
        if raw_transpose:
            try:
                transpose = int(raw_transpose)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Transpose override must be an integer.") from exc

    try:
        n_clusters = int(form.get("n_clusters", 6))
        max_decay_ms = parse_float("max_decay_ms", 500.0)
        tail_release_ms = parse_float("tail_release_ms", 250.0)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid drum kit settings.") from exc
    if not 1 <= n_clusters <= MAX_CLUSTERS:
        raise HTTPException(status_code=400, detail=f"Drum cluster count must be between 1 and {MAX_CLUSTERS}.")
    clustering_method = str(form.get("clustering_method", "Agglomerative"))
    decay_curve = str(form.get("decay_curve", "Cosine"))
    quantize_grid = str(form.get("quantize_grid", "1/16"))

    JOBS[job_id] = {"status": "running", "message": "Preparing manual slot stems...", "progress": 0.02, "error": None}

    def worker() -> None:
        try:
            def on_progress(message: str, fraction: float) -> None:
                JOBS[job_id]["message"] = message
                JOBS[job_id]["progress"] = round(float(fraction), 3)

            session = run_manual_slot_pipeline(
                session_id=job_id,
                slot_files=slot_files,
                bar_overrides=bar_overrides,
                transpose_overrides=transpose_overrides,
                override_bpm=override_bpm,
                override_transpose=transpose,
                n_clusters=n_clusters,
                clustering_method=clustering_method,
                max_decay_ms=max_decay_ms,
                tail_release_ms=tail_release_ms,
                decay_curve=decay_curve,
                quantize_grid=quantize_grid,
                output_dir=work_dir,
                progress_cb=on_progress,
            )
            SESSIONS[job_id] = session
            JOBS[job_id].update(status="done", progress=1.0, message="Manual slots exported.")
        except Exception as exc:
            JOBS[job_id].update(status="error", error=str(exc), message=f"Error: {exc}")

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(
        (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    caps = get_hardware_capabilities()
    return {"status": "ok", **caps}


@app.post("/api/process")
async def start_processing(
    tracks: list[UploadFile] = File(default=[]),
    stem_drums: UploadFile | None = File(default=None),
    stem_bass: UploadFile | None = File(default=None),
    stem_guitar: UploadFile | None = File(default=None),
    stem_piano: UploadFile | None = File(default=None),
    stem_other: UploadFile | None = File(default=None),
    stem_vocals: UploadFile | None = File(default=None),
    override_bpm: float = Form(default=0.0),
    song_key: str = Form(default="Auto"),
    override_transpose: str = Form(default=""),
    n_clusters: int = Form(default=6),
    clustering_method: str = Form(default="Agglomerative"),
    max_decay_ms: float = Form(default=500.0),
    tail_release_ms: float = Form(default=250.0),
    decay_curve: str = Form(default="Cosine"),
    quantize_grid: str = Form(default="1/16"),
    main_bars: int = Form(default=4),
) -> dict[str, str]:
    job_id = uuid.uuid4().hex[:12]
    work_dir = Path("./output_studio") / job_id
    upload_dir = work_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    track_paths: list[str] = []
    for up in tracks:
        if not up.filename:
            continue
        dest = upload_dir / Path(up.filename).name
        dest.write_bytes(await up.read())
        track_paths.append(str(dest))

    pre_stems: dict[str, str] = {}
    for s_name, s_up in [
        ("drums", stem_drums),
        ("bass", stem_bass),
        ("guitar", stem_guitar),
        ("piano", stem_piano),
        ("other", stem_other),
        ("vocals", stem_vocals),
    ]:
        if s_up and s_up.filename:
            dest = upload_dir / f"stem_{s_name}_{Path(s_up.filename).name}"
            dest.write_bytes(await s_up.read())
            pre_stems[s_name] = str(dest)

    if not track_paths and "drums" not in pre_stems:
        raise HTTPException(status_code=400, detail="Upload at least one audio track or a pre-separated drum stem.")

    if track_paths and "drums" not in pre_stems:
        caps = get_hardware_capabilities()
        if not caps["full_mix_separation_enabled"]:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Full-mix Demucs separation is only enabled on Apple Silicon (MPS). "
                    f"Detected {caps['arch']} ({caps['device']}). Please use Pre-Separated Stems or Manual Slots mode."
                ),
            )

    parsed_transpose: int | None = None
    if song_key and not song_key.lower().startswith("auto"):
        from stem2yamahasx.analyzer import parse_song_key_to_transpose

        parsed_key = parse_song_key_to_transpose(song_key)
        if parsed_key is not None:
            parsed_transpose = parsed_key[2]
    elif override_transpose.strip() != "":
        try:
            parsed_transpose = int(override_transpose.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Transpose override must be an integer.") from exc

    JOBS[job_id] = {"status": "running", "message": "Initializing pipeline...", "progress": 0.02, "error": None}

    def worker() -> None:
        try:
            def on_prog(msg: str, pct: float) -> None:
                JOBS[job_id]["message"] = msg
                JOBS[job_id]["progress"] = round(float(pct), 3)

            session = run_studio_pipeline(
                session_id=job_id,
                track_paths=track_paths,
                preseparated_stems=pre_stems if pre_stems else None,
                override_bpm=override_bpm,
                override_transpose=parsed_transpose,
                n_clusters=n_clusters,
                clustering_method=clustering_method,
                max_decay_ms=max_decay_ms,
                tail_release_ms=tail_release_ms,
                decay_curve=decay_curve,
                quantize_grid=quantize_grid,
                main_bars=main_bars,
                output_dir=work_dir,
                progress_cb=on_prog,
            )
            SESSIONS[job_id] = session
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["progress"] = 1.0
            JOBS[job_id]["message"] = "Ready!"
        except Exception as exc:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["message"] = f"Error: {exc}"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def get_status(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    resp = dict(job)
    if job["status"] == "done" and job_id in SESSIONS:
        resp["session"] = _serialize_session(SESSIONS[job_id])
    return resp


class RerenderReq(BaseModel):
    session_id: str
    max_decay_ms: float
    tail_release_ms: float
    decay_curve: str


@app.post("/api/rerender-decay")
def rerender_decay(req: RerenderReq) -> dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    rerender_session_decay(
        session=session,
        max_decay_ms=req.max_decay_ms,
        tail_release_ms=req.tail_release_ms,
        decay_curve=req.decay_curve,
    )
    return _serialize_session(session)


class AuditionReq(BaseModel):
    session_id: str
    candidate_id: str
    mode: str = "midi"
    active_channels: list[int] | None = None


@app.post("/api/audition")
def audition_candidate(req: AuditionReq) -> dict[str, str]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    ch_set = set(req.active_channels) if req.active_channels is not None else None
    wav_path = render_candidate_audition(
        session=session,
        candidate_id=req.candidate_id,
        mode=req.mode,
        active_channels=ch_set,
    )
    return {"audio_url": f"/api/audition-file/{req.session_id}/{wav_path.name}?t={int(time.time() * 1000)}"}


class ExportReq(BaseModel):
    session_id: str
    slot_assignments: dict[str, str]


@app.post("/api/export")
def export_curated(req: ExportReq) -> dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    export_session_midi(session, slot_overrides=req.slot_assignments)
    return _serialize_session(session)


@app.get("/api/notes/{session_id}/{candidate_id}")
def get_candidate_notes(session_id: str, candidate_id: str) -> dict[str, Any]:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    cand = next((c for c in session.candidates if c.candidate_id == candidate_id), None)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    beat_sec = 60.0 / max(1.0, session.target_bpm)
    by_channel: dict[str, list[dict[str, Any]]] = {
        "9": [
            {
                "time_sec": round(ev.time_sec, 4),
                "beat": round(ev.time_sec / beat_sec, 3),
                "midi_note": ev.midi_note,
                "velocity": ev.velocity,
                "duration_sec": 0.25,
            }
            for ev in sorted(cand.drum_events, key=lambda e: (e.time_sec, e.midi_note))
        ]
    }
    for ch, evs in cand.melodic_events.items():
        by_channel[str(ch)] = [
            {
                "time_sec": round(ev.start_sec, 4),
                "beat": round(ev.start_sec / beat_sec, 3),
                "midi_note": ev.midi_note,
                "velocity": ev.velocity,
                "duration_sec": round(ev.duration_sec, 4),
            }
            for ev in sorted(evs, key=lambda e: (e.start_sec, e.midi_note))
        ]
    return {"candidate_id": candidate_id, "bpm": session.target_bpm, "bars": cand.bars, "notes_by_channel": by_channel}


class NoteItem(BaseModel):
    time_sec: float
    midi_note: int
    velocity: int
    duration_sec: float = 0.25


class UpdateNotesReq(BaseModel):
    session_id: str
    candidate_id: str
    channel: int
    notes: list[NoteItem]


@app.post("/api/notes/update")
def update_candidate_notes(req: UpdateNotesReq) -> dict[str, Any]:
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    cand = next((c for c in session.candidates if c.candidate_id == req.candidate_id), None)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    note_to_cluster = {cl.midi_note: cl.cluster_id for cl in session.drum_result.clusters}
    if req.channel == 9:
        cand.drum_events = [
            DrumHitEvent(
                time_sec=max(0.0, float(n.time_sec)),
                midi_note=max(0, min(127, int(n.midi_note))),
                velocity=max(1, min(127, int(n.velocity))),
                cluster_id=note_to_cluster.get(int(n.midi_note), 0),
            )
            for n in sorted(req.notes, key=lambda x: (x.time_sec, x.midi_note))
        ]
    else:
        cand.melodic_events[req.channel] = [
            MidiNoteEvent(
                channel=req.channel,
                start_sec=max(0.0, float(n.time_sec)),
                duration_sec=max(0.03, float(n.duration_sec)),
                midi_note=max(0, min(127, int(n.midi_note))),
                velocity=max(1, min(127, int(n.velocity))),
            )
            for n in sorted(req.notes, key=lambda x: (x.time_sec, x.midi_note))
        ]

    export_session_midi(session)
    return _serialize_session(session)


@app.get("/api/kit/{session_id}/{filename}")
def get_kit_wav(session_id: str, filename: str) -> FileResponse:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    target = session.export_kit_dir / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample not found")
    return FileResponse(str(target), media_type="audio/wav")


@app.get("/api/audition-file/{session_id}/{filename}")
def get_audition_wav(session_id: str, filename: str) -> FileResponse:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    target = session.output_dir / "auditions" / Path(filename).name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Audition file not found")
    return FileResponse(str(target), media_type="audio/wav")


@app.get("/api/download/{session_id}/{filename}")
def download_artifact(session_id: str, filename: str) -> FileResponse:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    allowed = {"output_style.mid", "export_kit.zip", "YEM_mapping_guide.txt", "MIDI_to_Style_Bar_Map.txt"}
    if filename not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported artifact")
    target = session.output_dir / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(target), filename=filename)
