"""FluidSynth renders must never run concurrently.

On macOS the Homebrew FluidSynth build initialises PortAudio inside
``new_fluid_settings()``; two threads doing that at once can segfault the whole
server (null function pointer in ``TerminateHostApis``).  The MIDI tab fires one
``/api/midi/render`` per card at the same time, so all renders go through
``utils.fluid_lock.render_midi``.
"""

from __future__ import annotations

import threading
import time

from utils.fluid_lock import render_midi


class FakeMidi:
    """Records how many renders overlap."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0

    def fluidsynth(self, fs: int = 44100, **kwargs):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self._guard:
            self.active -= 1
        return [0.0] * 4


def test_renders_are_serialised():
    midi = FakeMidi()
    threads = [threading.Thread(target=render_midi, args=(midi, 44100)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert midi.max_active == 1


def test_forwards_arguments_and_result():
    seen: dict = {}

    class M:
        def fluidsynth(self, fs=44100, **kwargs):
            seen.update(fs=fs, **kwargs)
            return "audio"

    assert render_midi(M(), 48000, sf2_path="x.sf2") == "audio"
    assert seen == {"fs": 48000, "sf2_path": "x.sf2"}
