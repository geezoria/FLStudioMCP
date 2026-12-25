"""Render the sounds of a song to a folder of WAV files, only the ones that changed."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..audio_synth import _write_wav
from ..state_store import atomic_write_text, state_lock
from . import dsp, formants, samples, voices
from .library import FACTORY, locate
from .spec import LAYERS, Hit, Song, Sound, read_sound

# Voices that are as long as the notes they play, unless the spec gives `length_s`.
_FOLLOWS_NOTE = frozenset({"sub", "boom", "growl", "bark", "shout", "pad", "lead", "siren", "riser", "downlifter"})
# How long a gated sound fades after its note, in ms. Everything else rings out.
_RELEASE_MS = {"sub": 5.0, "growl": 5.0, "bark": 5.0, "pad": 180.0, "lead": 90.0}
_SAMPLE_RELEASE_MS = {"sub": 5.0, "growl": 5.0, "echo": 5.0, "music": 120.0}
_LIKE_KEYS = ("file", "start_s", "length_s", "semitones")
# A recording brings its own resonance and its own gap.
LIKE_DEFAULTS = {"ring": 0.0, "gate": 0.95}
WAIT_S = 900.0  # how long to wait for somebody else who renders the same kit; a slow PC takes minutes for a whole track


@dataclass(frozen=True)
class KitSound:
    """A finished sound: where it is and how the sampler has to play it."""

    sound: Sound
    path: Path
    release_ms: float | None
    rendered: bool


def read_index(folder: Path) -> dict[str, str]:
    """What the files of a kit folder were made from: `{file name: fingerprint}`."""
    try:
        known = json.loads((folder / "kit.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return known if isinstance(known, dict) else {}


def update_index(folder: Path, marks: Mapping[str, str]) -> None:
    with state_lock("kit", base_dir=folder, always_lock=True, timeout=60.0):
        text = json.dumps({**read_index(folder), **marks}, indent=1)
        atomic_write_text(folder / "kit.json", text)


def _engine_id() -> str:
    folder = Path(__file__).parent
    code = b"".join((folder / f"{name}.py").read_bytes() for name in ("dsp", "formants", "samples", "singing", "voices"))
    return hashlib.sha1(code, usedforsecurity=False).hexdigest()


def _lengths(song: Song) -> dict[str, tuple[float, float]]:
    """Per sound: seconds of audio its longest note needs, and its usual note length."""
    longest: dict[str, float] = {}
    common: dict[str, Counter[float]] = {}
    for hit in _bent_hits(song):
        seconds = hit.length * song.step_s
        # The sampler plays higher notes faster, so they use up more of the sample.
        need = seconds * 2.0 ** (max(0, hit.midi - song.sounds[hit.sound].midi) / 12.0)
        longest[hit.sound] = max(longest.get(hit.sound, 0.0), need)
        common.setdefault(hit.sound, Counter())[round(seconds, 3)] += 1
    return {name: (longest[name], common[name].most_common(1)[0][0]) for name in longest}


def _bent_hits(song: Song) -> list[Hit]:
    """All notes; a note that slides up counts as if it had started at the highest pitch."""
    out: list[Hit] = []
    for layer in LAYERS:
        for hit in song.hits(layer):
            if not hit.slide:
                out.append(hit)
                continue
            for i in range(len(out) - 1, -1, -1):
                base = out[i]
                if base.sound == hit.sound and base.step <= hit.step < base.step + base.length:
                    out[i] = Hit(base.sound, base.step, base.length, max(base.midi, hit.midi), base.db)
                    break
    return out


def _ranged(voice: str, name: str, value: float) -> float:
    param = voices.VOICES[voice].params[name]
    if param.lo is not None:
        value = max(param.lo, value)
    if param.hi is not None:
        value = min(param.hi, value)
    return value


def _check_like_num(value: Any, name: str, lo: float | None = None, hi: float | None = None, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if lo is not None and out < lo or hi is not None and out > hi:
        raise ValueError(f"{name} must be in {lo}..{hi}, got {value!r}")
    return out


def sound_params(sound: Sound, longest_s: float, usual_s: float) -> dict[str, Any]:
    """Voice parameters with the note lengths of the song filled in, checked."""
    voice = sound.voice or ""
    params = dict(sound.params)
    if voice in _FOLLOWS_NOTE and "length_s" not in params:
        tail = _RELEASE_MS.get(voice, 0.0) / 1000.0
        # A word is spoken at the usual speed even when single notes are held longer.
        words = voice == "shout"
        params["length_s"] = round(_ranged(voice, "length_s", (usual_s if words else longest_s) + tail), 4)
        if voice == "growl":
            params.setdefault("say_s", round(_ranged(voice, "say_s", usual_s), 4))
    like = params.pop("like", None)
    if voice == "growl" and like is not None:
        if isinstance(like, str):
            like = {"file": like}
        if not isinstance(like, Mapping) or "file" not in like or set(like) - set(_LIKE_KEYS):
            raise ValueError(f"sounds.{sound.name}.like must be {{{', '.join(_LIKE_KEYS)}}} with at least a file")
        params = {**LIKE_DEFAULTS, **params, "like": dict(like)}
    elif like is not None:
        raise ValueError(f"sounds.{sound.name}: only a growl can copy a recording with 'like'")
    try:
        checked = voices.check_params(voice, params)
    except ValueError as exc:
        raise ValueError(f"sounds.{sound.name}: {exc}") from None
    if "like" in params:
        raw_like = params["like"]
        raw_file = raw_like["file"]
        where = f"sounds.{sound.name}.like"
        if not isinstance(raw_file, str) or not raw_file.strip() or "\x00" in raw_file:
            raise ValueError(f"{where}: invalid file {raw_file!r}")
        try:
            file = Path(raw_file).expanduser()
            exists = file.is_file()
            st = file.stat() if exists else None
        except (OSError, ValueError) as exc:
            raise ValueError(f"{where}: cannot access {raw_file}: {exc}") from None
        if not exists or st is None:
            raise ValueError(f"{where}: there is no file {file}")
        clean_like: dict[str, Any] = {"file": str(file), "changed": st.st_mtime_ns, "size": st.st_size}
        if "start_s" in raw_like and raw_like["start_s"] is not None:
            clean_like["start_s"] = _check_like_num(raw_like["start_s"], f"{where}.start_s", lo=0.0)
        if "length_s" in raw_like and raw_like["length_s"] is not None:
            clean_like["length_s"] = _check_like_num(raw_like["length_s"], f"{where}.length_s", positive=True)
        if "semitones" in raw_like and raw_like["semitones"] is not None:
            clean_like["semitones"] = _check_like_num(raw_like["semitones"], f"{where}.semitones", lo=-24.0, hi=24.0)
        checked["like"] = clean_like
    return checked


def _sample_params(sound: Sound, bpm: float) -> dict[str, Any] | None:
    """What a sample or a stack is rendered from; None for a file that is played as it is."""
    where = f"sounds.{sound.name}"
    params = dict(sound.params)
    if sound.sample is None:
        layers = (samples.chord(params, where) if "instrument" in params
                  else samples.check_layers(params.pop("layers", None), where))
        return {"layers": layers, "params": samples.check(params, where, loop=False)}
    file = locate(sound.sample, f"{where}.sample")
    if not params and not sound.sample.startswith(FACTORY):
        return None
    shape = samples.check(params, where, loop=True)
    st = file.stat()
    return {"file": str(file), "changed": st.st_mtime_ns, "size": st.st_size, "params": shape,
            "bpm": bpm if shape["loop_bars"] or "warp" in shape else 0.0}


def _render_sample(made: Mapping[str, Any]) -> Any:
    if "layers" in made:
        return samples.render_stack(made["layers"], made["params"])
    return samples.render_sample(made["file"], made["params"], made["bpm"])


def _render(voice: str | None, params: Mapping[str, Any]) -> Any:
    if voice is None:
        return _render_sample(params)
    values = dict(params)
    like = values.get("like")
    if like is not None:
        audio = dsp.read_audio(like["file"], float(like.get("start_s", 0.0)), like.get("length_s"))
        values["like"] = formants.listen(audio, semitones=float(like.get("semitones", 0.0)))
    return voices.render(voice, **values)


def build_kit(song: Song, folder: Path, *, only: Collection[str] | None = None, side_by_side: bool = False) -> list[KitSound]:
    """Render every sound the song uses into `folder` and return them in playing order.

    `only` leaves out the rest. With `side_by_side` a file is named after what is in it, so many
    versions of a song can share the folder.
    """
    folder.mkdir(parents=True, exist_ok=True)
    engine = _engine_id()
    lengths = _lengths(song)
    # Everything is checked before the first sound is rendered.
    jobs: list[tuple[Sound, Path, dict[str, Any] | None, str]] = []
    for name in song.used_sounds():
        if only is not None and name not in only:
            continue
        sound = song.sounds[name]
        params = sound_params(sound, *lengths[name]) if sound.voice else _sample_params(sound, song.bpm)
        if params is None:
            jobs.append((sound, locate(str(sound.sample)), None, ""))
            continue
        mark = hashlib.sha1(json.dumps([engine, sound.voice, sound.midi, params], sort_keys=True, default=str).encode(),
                            usedforsecurity=False).hexdigest()
        jobs.append((sound, folder / (f"{name}-{mark[:12]}.wav" if side_by_side else f"{name}.wav"), params, mark))

    def run(known: Mapping[str, str]) -> list[KitSound]:
        def make(job: tuple[Sound, Path, dict[str, Any] | None, str]) -> KitSound:
            sound, path, params, mark = job
            release = _RELEASE_MS.get(sound.voice) if sound.voice else _SAMPLE_RELEASE_MS.get(sound.bus)
            if params is None:
                return KitSound(sound, path, release, False)
            fresh = path.is_file() and (side_by_side or known.get(path.name) == mark)
            if not fresh:
                audio = _render(sound.voice, params)
                if side_by_side:
                    try:
                        _write_wav(path, audio, dsp.SR, False, midi_unity_note=float(sound.midi))
                    except FileExistsError:
                        return KitSound(sound, path, release, False)
                    except OSError:
                        if path.is_file():
                            return KitSound(sound, path, release, False)
                        with state_lock("kit", base_dir=folder, always_lock=True, timeout=60.0):
                            if not path.is_file():
                                _write_wav(path, audio, dsp.SR, True, midi_unity_note=float(sound.midi))
                else:
                    _write_wav(path, audio, dsp.SR, True, midi_unity_note=float(sound.midi))
            return KitSound(sound, path, release, not fresh)

        with ThreadPoolExecutor(max_workers=6) as pool:
            return list(pool.map(make, jobs))

    if side_by_side:
        return run({})
    with state_lock("kit", base_dir=folder, always_lock=True, timeout=WAIT_S):
        out = run(read_index(folder))
        update_index(folder, {path.name: mark for _, path, params, mark in jobs if params is not None})
        return out


def render_sound(name: str, definition: Mapping[str, Any], path: Path, *, length_s: float = 0.5, bpm: float = 174.0) -> Sound:
    """Render one sound as a spec defines it; `length_s` is the note it is played for, `bpm` the tempo of a loop."""
    sound = read_sound(name, definition)
    params = sound_params(sound, length_s, length_s) if sound.voice else _sample_params(sound, bpm)
    if params is None:
        raise ValueError(f"sounds.{name}: this sample is played as it is; give a voice, layers or something to change")
    audio = _render(sound.voice, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wav(path, audio, dsp.SR, True, midi_unity_note=float(sound.midi))
    return sound
