"""Library endpoints: browse, restore, rename and delete saved stems / MIDI."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.services import library
from backend.services.session_store import SessionStore, TrackState, get_user_session

router = APIRouter(prefix="/api/library", tags=["library"])


class RenameRequest(BaseModel):
    title: str


class SaveRequest(BaseModel):
    title: str | None = None


@router.get("")
def list_library(session: SessionStore = Depends(get_user_session)) -> dict:
    return {"entries": library.list_entries(session.user)}


@router.post("/save-current")
def save_current(req: SaveRequest, session: SessionStore = Depends(get_user_session)) -> dict:
    """Snapshot whatever stems (and MIDI) are in the live session."""
    try:
        entry_id = library.create_from_session(session, title=req.title)
        library.attach_midi(session)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"id": entry_id}


@router.post("/import-existing")
def import_existing(session: SessionStore = Depends(get_user_session)) -> dict:
    """Rescue stems already on disk in output/stems (e.g. after a crash)."""
    try:
        entry_id = library.import_orphans(session)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"id": entry_id}


@router.post("/{entry_id}/restore")
def restore_entry(entry_id: str, session: SessionStore = Depends(get_user_session)) -> dict:
    """Load a saved entry back into the live session."""
    from backend.api.midi import STEM_DEFAULT_PROGRAM, STEM_IS_DRUM

    try:
        data = library.load_entry(session.user, entry_id)
    except KeyError:
        raise HTTPException(404, "Library entry not found") from None
    except FileNotFoundError as exc:
        raise HTTPException(410, str(exc)) from exc

    stem_paths = data["stem_paths"]
    session.audio_path = data["source"]
    session.audio_info = data["audio_info"]
    session.stem_paths = stem_paths

    # Drop stale stem/MIDI mix tracks from whatever was loaded before.
    for t in session.mix_tracks:
        if t.track_id.startswith(("stem-", "midi-")):
            session.remove_track(t.track_id)
    for label, path in stem_paths.items():
        session.add_track(TrackState(
            track_id=f"stem-{label}",
            label=label.replace("_", " ").title(),
            source="audio",
            path=path,
        ))
    for label, md in data["stem_midi"].items():
        lower = label.lower()
        session.add_track(TrackState(
            track_id=f"midi-{label}",
            label=f"{label.replace('_', ' ').title()} (MIDI)",
            source="midi",
            midi_data=md,
            program=next((v for k, v in STEM_DEFAULT_PROGRAM.items() if k in lower), 0),
            is_drum=any(k.lower() in lower for k in STEM_IS_DRUM),
        ))
    session.stem_midi_data = data["stem_midi"]
    session.merged_midi_data = data["merged_midi"]
    session.library_id = entry_id

    has_midi = bool(data["stem_midi"]) or data["merged_midi"] is not None
    return {
        "id": entry_id,
        "title": data["title"],
        "audio_info": data["audio_info"],
        "stem_paths": {k: str(v) for k, v in stem_paths.items()},
        "midi": {
            "labels": list(data["stem_midi"].keys()),
            "stem_info": data["stem_info"],
            "has_merged": data["merged_midi"] is not None,
        } if has_midi else None,
    }


@router.post("/{entry_id}/rename")
def rename_entry(entry_id: str, req: RenameRequest, session: SessionStore = Depends(get_user_session)) -> dict:
    try:
        library.rename(session.user, entry_id, req.title)
    except KeyError:
        raise HTTPException(404, "Library entry not found") from None
    return {"ok": True}


@router.delete("/{entry_id}")
def delete_entry(entry_id: str, session: SessionStore = Depends(get_user_session)) -> dict:
    try:
        library.delete(session.user, entry_id, session)
    except KeyError:
        raise HTTPException(404, "Library entry not found") from None
    return {"ok": True}
