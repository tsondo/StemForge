"""Persistent library of separation / MIDI results.

Every finished separation is copied into
``LIBRARY_DIR/<user>/<id>/`` together with the source audio, and
every MIDI extraction is attached to the same entry as ``.mid`` files.  Entries
survive server restarts and crashes, can be restored into the live session, and
can be deleted (which removes the entry's folder).

Layout of one entry::

    <id>/meta.json
    <id>/source/<original file>
    <id>/stems/<label>.wav
    <id>/midi/<label>.mid  (+ merged.mid)

Files are *copied* (not hard-linked) because the separation pipelines overwrite
``output/stems/<user>/<label>.wav`` in place on the next run.
"""

from __future__ import annotations

import json
import logging
import pathlib
import re
import shutil
import threading
import time
import uuid
from typing import Any

from utils.paths import LIBRARY_DIR, STEMS_DIR, user_dir

log = logging.getLogger("stemforge.library")

_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_LABEL_RE = re.compile(r"[^a-zA-Z0-9_.\-]")
_lock = threading.RLock()


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _root(user: str) -> pathlib.Path:
    return user_dir(LIBRARY_DIR, user)


def _entry_dir(user: str, entry_id: str) -> pathlib.Path:
    if not _ID_RE.match(entry_id or ""):
        raise KeyError(entry_id)
    d = _root(user) / entry_id
    if not (d / "meta.json").is_file():
        raise KeyError(entry_id)
    return d


def _safe_label(label: str) -> str:
    return _LABEL_RE.sub("_", label)[:80] or "stem"


def _read_meta(d: pathlib.Path) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return meta


def _write_meta(d: pathlib.Path, meta: dict[str, Any]) -> None:
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp.replace(d / "meta.json")


def _dir_size(d: pathlib.Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file())


def _note_count(midi_data: Any) -> int:
    return sum(len(inst.notes) for inst in midi_data.instruments)


# ---------------------------------------------------------------------------
# create / update
# ---------------------------------------------------------------------------

def _new_entry(user: str, title: str, kind_extra: dict[str, Any]) -> tuple[str, pathlib.Path, dict[str, Any]]:
    entry_id = uuid.uuid4().hex[:12]
    d = _root(user) / entry_id
    d.mkdir(parents=True, exist_ok=False)
    meta: dict[str, Any] = {
        "id": entry_id,
        "title": title,
        "created": time.time(),
        "updated": time.time(),
        "audio_info": None,
        "source_file": None,
        "stems": {},
        "midi": None,
    }
    meta.update(kind_extra)
    return entry_id, d, meta


def create_from_session(
    session: Any,
    *,
    title: str | None = None,
    engine: str | None = None,
    model_id: str | None = None,
) -> str:
    """Snapshot the session's source audio and stems into a new library entry."""
    stem_paths = session.stem_paths
    if not stem_paths:
        raise ValueError("No stems in the current session to save")

    info = dict(session.audio_info or {})
    audio_path = session.audio_path
    default_title = (info.get("filename") or "Untitled").rsplit(".", 1)[0]
    title = title or default_title
    if model_id:
        title = f"{title} ({model_id})"

    with _lock:
        entry_id, d, meta = _new_entry(session.user, title, {"engine": engine, "model_id": model_id})
        try:
            stems_dir = d / "stems"
            stems_dir.mkdir()
            for label, src in stem_paths.items():
                src = pathlib.Path(src)
                if not src.is_file():
                    continue
                dest = stems_dir / f"{_safe_label(label)}{src.suffix or '.wav'}"
                shutil.copy2(src, dest)
                meta["stems"][label] = f"stems/{dest.name}"

            if audio_path and pathlib.Path(audio_path).is_file():
                src_dir = d / "source"
                src_dir.mkdir()
                sp = pathlib.Path(audio_path)
                dest = src_dir / sp.name
                shutil.copy2(sp, dest)
                meta["source_file"] = f"source/{dest.name}"
            meta["audio_info"] = {k: v for k, v in info.items() if k != "path"} or None

            if not meta["stems"]:
                raise ValueError("None of the session's stem files exist on disk")
            _write_meta(d, meta)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
    session.library_id = entry_id
    log.info("Library: saved entry %s (%s, %d stems)", entry_id, title, len(meta["stems"]))
    return entry_id


def attach_midi(session: Any) -> str | None:
    """Store the session's current MIDI (per-stem + merged) in the library."""
    stem_midi = session.stem_midi_data
    merged = session.merged_midi_data
    if not stem_midi and merged is None:
        return None

    entry_id = getattr(session, "library_id", None)
    try:
        d = _entry_dir(session.user, entry_id) if entry_id else None
    except KeyError:
        d = None
    if d is None:
        if not session.stem_paths:
            return None
        entry_id = create_from_session(session)
        d = _entry_dir(session.user, entry_id)

    with _lock:
        meta = _read_meta(d)
        midi_dir = d / "midi"
        if midi_dir.exists():
            shutil.rmtree(midi_dir)
        midi_dir.mkdir()

        labels: dict[str, Any] = {}
        for label, md in stem_midi.items():
            dest = midi_dir / f"{_safe_label(label)}.mid"
            md.write(str(dest))
            labels[label] = {"file": f"midi/{dest.name}", "note_count": _note_count(md)}
        merged_file = None
        if merged is not None:
            dest = midi_dir / "merged.mid"
            merged.write(str(dest))
            merged_file = f"midi/{dest.name}"

        meta["midi"] = {"labels": labels, "merged_file": merged_file}
        meta["updated"] = time.time()
        _write_meta(d, meta)
    log.info("Library: attached MIDI to entry %s (%d stems)", entry_id, len(stem_midi))
    return entry_id


def import_orphans(session: Any) -> str:
    """Rescue stems already sitting in ``output/stems/<user>`` into the library.

    Used to recover stems produced before the library existed (or by a server
    that crashed before the session could save them).
    """
    stems_root = user_dir(STEMS_DIR, session.user)
    found = {
        p.stem: p for p in sorted(stems_root.iterdir())
        if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".mp3", ".ogg", ".aiff", ".m4a"}
    }
    if not found:
        raise ValueError(f"No stem files found in {stems_root}")

    info: dict[str, Any] = {}
    try:
        from utils.audio_io import probe
        first = next(iter(found.values()))
        pr = probe(first)
        info = {
            "filename": "Recovered stems",
            "duration": pr.duration,
            "sample_rate": pr.sample_rate,
            "channels": pr.channels,
            "format": pr.format,
            "bit_depth": pr.bit_depth,
        }
    except Exception:  # noqa: BLE001 - metadata is best-effort
        log.warning("Library: could not probe recovered stems", exc_info=True)

    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(max(p.stat().st_mtime for p in found.values())))
    with _lock:
        entry_id, d, meta = _new_entry(session.user, f"Recovered stems ({stamp})", {})
        try:
            stems_dir = d / "stems"
            stems_dir.mkdir()
            for label, src in found.items():
                dest = stems_dir / f"{_safe_label(label)}{src.suffix}"
                shutil.copy2(src, dest)
                meta["stems"][label] = f"stems/{dest.name}"
            meta["audio_info"] = info or None
            _write_meta(d, meta)
        except Exception:
            shutil.rmtree(d, ignore_errors=True)
            raise
    return entry_id


# ---------------------------------------------------------------------------
# list / restore / rename / delete
# ---------------------------------------------------------------------------

def list_entries(user: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with _lock:
        for d in _root(user).iterdir():
            if not d.is_dir() or not (d / "meta.json").is_file():
                continue
            try:
                meta = _read_meta(d)
            except (OSError, ValueError):
                log.warning("Library: unreadable entry %s", d.name)
                continue
            midi = meta.get("midi") or {}
            out.append({
                "id": meta["id"],
                "title": meta.get("title") or meta["id"],
                "created": meta.get("created"),
                "updated": meta.get("updated"),
                "duration": (meta.get("audio_info") or {}).get("duration"),
                "stems": list((meta.get("stems") or {}).keys()),
                "midi_labels": list((midi.get("labels") or {}).keys()),
                "has_source": bool(meta.get("source_file")),
                "size_bytes": _dir_size(d),
            })
    out.sort(key=lambda e: e.get("updated") or 0, reverse=True)
    return out


def load_entry(user: str, entry_id: str) -> dict[str, Any]:
    """Read an entry from disk and return its contents (no session changes).

    ``backend/api/library.py`` applies the result to the live session, which
    keeps this service free of imports from the API layer.
    """
    d = _entry_dir(user, entry_id)
    meta = _read_meta(d)

    stem_paths = {
        label: d / rel for label, rel in (meta.get("stems") or {}).items()
        if (d / rel).is_file()
    }
    if not stem_paths:
        raise FileNotFoundError("The stem files of this entry are missing on disk")

    info = dict(meta.get("audio_info") or {})
    source = (d / meta["source_file"]) if meta.get("source_file") else None
    if source is not None and not source.is_file():
        source = None
    if source is not None:
        info["path"] = str(source)

    midi_meta = meta.get("midi") or {}
    if midi_meta:
        from utils.midi_io import read_midi  # heavy import, only needed with MIDI
    stem_midi: dict[str, Any] = {}
    stem_info: dict[str, Any] = {}
    for label, m in (midi_meta.get("labels") or {}).items():
        f = d / m["file"]
        if not f.is_file():
            continue
        md = read_midi(f)
        stem_midi[label] = md
        stem_info[label] = {"note_count": m.get("note_count", _note_count(md))}
    merged = None
    if midi_meta.get("merged_file") and (d / midi_meta["merged_file"]).is_file():
        merged = read_midi(d / midi_meta["merged_file"])

    return {
        "id": entry_id,
        "title": meta.get("title"),
        "audio_info": info or None,
        "source": source,
        "stem_paths": stem_paths,
        "stem_midi": stem_midi,
        "stem_info": stem_info,
        "merged_midi": merged,
    }


def rename(user: str, entry_id: str, title: str) -> None:
    with _lock:
        d = _entry_dir(user, entry_id)
        meta = _read_meta(d)
        meta["title"] = title.strip()[:200] or meta["title"]
        _write_meta(d, meta)


def delete(user: str, entry_id: str, session: Any | None = None) -> None:
    with _lock:
        d = _entry_dir(user, entry_id)
        root = _root(user).resolve()
        if d.resolve().parent != root:  # belt and braces against odd paths
            raise KeyError(entry_id)
        shutil.rmtree(d)
    if session is not None and getattr(session, "library_id", None) == entry_id:
        session.library_id = None
    log.info("Library: deleted entry %s", entry_id)
