"""Serialise every FluidSynth render in the process.

``pretty_midi``'s ``fluidsynth()`` creates a fresh ``fluidsynth.Synth`` per
call, and every ``Synth`` runs ``new_fluid_settings()``.  With the Homebrew
FluidSynth build on macOS, that call initialises PortAudio
(``Pa_Initialize`` / ``Pa_Terminate``), which is NOT safe to run from several
threads at once.

The MIDI tab auto-renders a preview for every card the moment it is created
(one per stem plus the merged card), and FastAPI runs each ``/api/midi/render``
request in its own worker thread.  Several renders therefore start together, one
thread tears PortAudio down while another is still starting it, and Python dies
with a segfault (null function pointer inside ``TerminateHostApis``).

Funnelling all renders through one lock makes the init/teardown sequence
strictly sequential.  Renders are short, so the cost is negligible.
"""

from __future__ import annotations

import threading
from typing import Any

_FLUID_LOCK = threading.Lock()


def render_midi(midi_data: Any, fs: int, **kwargs: Any) -> Any:
    """Render *midi_data* with FluidSynth, one render at a time."""
    with _FLUID_LOCK:
        return midi_data.fluidsynth(fs=fs, **kwargs)
