"""Tests for the saved stems / MIDI library (backend/services/library.py)."""

from __future__ import annotations

import pathlib
import types

import pytest

from backend.services import library


class FakeMidi:
    def __init__(self, notes: int) -> None:
        self.instruments = [types.SimpleNamespace(notes=[0] * notes)]

    def write(self, path: str) -> None:
        pathlib.Path(path).write_bytes(b"MThd")


class FakeSession:
    user = "local"
    library_id = None

    def __init__(self, folder: pathlib.Path) -> None:
        self.stem_paths = {}
        for label in ("vocals", "drums", "bass", "other"):
            p = folder / f"{label}.wav"
            p.write_bytes(b"RIFF" + b"0" * 64)
            self.stem_paths[label] = p
        self.audio_path = folder / "song.mp3"
        self.audio_path.write_bytes(b"ID3")
        self.audio_info = {"filename": "song.mp3", "path": str(self.audio_path), "duration": 10.0}
        self.stem_midi_data = {"other": FakeMidi(12)}
        self.merged_midi_data = FakeMidi(12)


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path / "library")
    monkeypatch.setattr(library, "STEMS_DIR", tmp_path / "stems")
    work = tmp_path / "work"
    work.mkdir()
    return FakeSession(work)


def test_save_list_rename_delete(session):
    entry_id = library.create_from_session(session, engine="demucs", model_id="htdemucs")
    assert session.library_id == entry_id
    assert library.attach_midi(session) == entry_id

    (entry,) = library.list_entries("local")
    assert entry["title"] == "song (htdemucs)"
    assert entry["stems"] == ["vocals", "drums", "bass", "other"]
    assert entry["midi_labels"] == ["other"]
    assert entry["has_source"] is True

    library.rename("local", entry_id, "my take")
    assert library.list_entries("local")[0]["title"] == "my take"

    library.delete("local", entry_id, session)
    assert library.list_entries("local") == []
    assert session.library_id is None


def test_copies_survive_source_overwrite(session):
    entry_id = library.create_from_session(session)
    session.stem_paths["bass"].write_bytes(b"overwritten")
    stem = library.load_entry("local", entry_id)["stem_paths"]["bass"]
    assert stem.read_bytes().startswith(b"RIFF")


@pytest.mark.parametrize("bad", ["../x", "", "ZZZ", "a" * 12, "../../etc"])
def test_rejects_bad_ids(session, bad):
    with pytest.raises(KeyError):
        library.delete("local", bad)


def test_import_orphans(session, tmp_path):
    stems_root = tmp_path / "stems" / "local"
    stems_root.mkdir(parents=True)
    (stems_root / "bass.wav").write_bytes(b"RIFF" + b"0" * 32)
    entry_id = library.import_orphans(session)
    (entry,) = library.list_entries("local")
    assert entry["id"] == entry_id and entry["stems"] == ["bass"]


def test_import_orphans_empty(session, tmp_path):
    with pytest.raises(ValueError):
        library.import_orphans(session)
