"""A jam: one track that a person and an agent work on together, each through a window of their own.

Everything is in the folder of the track, under `jam/`: the versions of the spec, what was hummed,
what was said and which takes are on offer. The agent's tools and the page in the browser read and
write the same files, so either of them can come and go. `rev` counts every change.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import secrets
import shutil
import threading
import time
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..state_store import atomic_write_text, state_lock
from . import compose, edit, hunt, shelf, tones
from . import theme as themes
from .spec import LAYERS, STEPS, load, merge
from .taste import PLACES, Taste, compared, traits

if TYPE_CHECKING:
    from .take import Click

log = logging.getLogger(__name__)

BY = ("you", "agent")
MOVES = {
    "changes": "edits merged into the spec",
    "theme": "a melody, chords, bass line, beat, growl or voice to write the track from, or to play in `sections`",
    "take": "the same with something hummed, by its id",
    "rewrite": "other arguments for `compose.idea`",
    "tone": "sounds moved along `tones.AXES`, by layer or by drum: `{'growl': {'bright': -0.5}, 'snare': {'length': 0.3}}`",
}
_LOOPS_KEPT, _SOUNDS_KEPT, _MOST_OPTIONS, _TAKES = 120, 600, 6, 3
_WAIT_STEP_S = 0.25
# A jam that is only being looked at shouldn't look like an agent at work.
_LISTENING_S = 15.0
# The layer each part of a theme is heard in, the most telling part first.
_HEARD_IN = {"voice": "vocal", "melody": "lead", "bass": "sub", "drums": "drums", "growl": "growl", "chords": "music"}
_LIVE_JOBS_LOCK = threading.Lock()
_LIVE_JOBS: set[str] = set()


def _now() -> float:
    return round(time.time(), 1)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _check_seconds(seconds: float) -> float:
    out = _finite(seconds, "seconds")
    if out < 0:
        raise ValueError("seconds must be non-negative")
    return out


class Jam:
    """The jam of the track in `home`; `<home>/<name>.json` is always its current version."""

    def __init__(self, home: str | Path) -> None:
        self.home = Path(home)
        self.track = self.home / f"{self.home.name}.json"
        self.dir = self.home / "jam"
        self.file = self.dir / "session.json"
        # All tracks in a folder are somebody's, and so is their taste.
        self.taste = Taste(self.home.parent)

    @classmethod
    def begin(cls, spec: dict[str, Any], folder: Path, what: str = "the start", by: str = "you") -> Jam:
        """Put a new track into `folder` and open its jam."""
        spec = dict(spec)
        load(spec)
        with state_lock("shelf", base_dir=folder, always_lock=True, timeout=15.0):
            path = shelf.settle(spec, folder)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, shelf.text_of(spec))
            jam = cls(path.parent)
            with jam.change() as state:
                state["versions"][0].update(what=what, by=by)
        return jam

    # --- the session ---------------------------------------------------------------------------

    def _read(self) -> dict[str, Any]:
        for attempt in range(5):
            try:
                return json.loads(self.file.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {"rev": 0, "at": 0, "versions": [], "takes": [], "songs": [], "offers": [], "talk": [], "agent": {}}
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
        raise AssertionError

    def _stamp(self) -> list[int]:
        found = self.track.stat()
        return [found.st_mtime_ns, found.st_size]

    @contextmanager
    def change(self) -> Iterator[dict[str, Any]]:
        """Read the session, let the caller change it, write it. One at a time, whoever asks."""
        with state_lock("session", base_dir=self.dir, always_lock=True, timeout=15.0):
            state = self._read()
            self._adopt(state)
            yield state
            state["rev"] += 1
            atomic_write_text(self.file, json.dumps(state, ensure_ascii=False, indent=1, allow_nan=False))

    def _adopt(self, state: dict[str, Any]) -> None:
        """Somebody wrote the track itself, a tool or an editor: that is a version like any other."""
        stamp = self._stamp()
        if state.get("stamp") == stamp:
            return
        state.pop("broken", None)
        try:
            spec = shelf.read(self.track)
            load(spec)
        except ValueError as exc:
            if not state["versions"]:
                raise
            state["broken"] = str(exc)
        else:
            if not state["versions"]:
                self._push(state, spec, "the start", "you")
            elif spec != self._version(state["at"]):
                self._push(state, spec, "changed in its file", "agent")
        state["stamp"] = stamp

    def state(self) -> dict[str, Any]:
        state = self._read()
        try:
            stale = state.get("stamp") != self._stamp()
        except FileNotFoundError:
            raise ValueError(f"there is no track {self.track}") from None
        if stale or any(_orphaned(job) for job in _jobs(state)):
            with self.change() as state:
                for job in _jobs(state):
                    if _orphaned(job):
                        if job.get("is") == "reading":
                            job |= {"is": "unreadable", "why": "the program that read it was closed", "stage": None, "pid": None, "job": None}
                        else:
                            job |= {"is": "failed", "why": "the program that did it was closed", "pid": None, "job": None}
        return state

    def _job(self, find: Callable[[dict[str, Any]], dict[str, Any] | None], work: Callable[[Callable[[str], None]], Mapping[str, Any]],
             wait: bool = True, *, check: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Do something that takes long, and keep in the session at `find(state)` how far it is.

        `is` is "working" with a `stage`, then "ready" with what `work(say)` returned, or "failed" with
        `why`. Without `wait` it goes on in a thread of its own.
        """
        token = secrets.token_hex(8)

        def note(**said: Any) -> dict[str, Any]:
            with state_lock("session", base_dir=self.dir, always_lock=True, timeout=15.0):
                state = self._read()
                self._adopt(state)
                one = find(state)
                if one is None:
                    return {}
                one |= said
                state["rev"] += 1
                atomic_write_text(self.file, json.dumps(state, ensure_ascii=False, indent=1, allow_nan=False))
                return dict(one)

        def run() -> dict[str, Any]:
            try:
                try:
                    found = {**work(lambda text: note(stage=text) and None), "is": "ready"}
                except Exception as exc:  # noqa: BLE001 - whatever went wrong, the page must not wait for it forever
                    from ..job_manager import JobCancelledError

                    if isinstance(exc, JobCancelledError):
                        note(**{"is": "failed", "why": "cancelled", "pid": None, "job": None})
                        raise
                    log.warning("jam: a job failed", exc_info=True)
                    found = {"is": "failed", "why": str(exc)[:400] or type(exc).__name__}
                except BaseException:
                    note(**{"is": "failed", "why": "cancelled", "pid": None, "job": None})
                    raise
                return note(**found, pid=None, job=None)
            finally:
                with _LIVE_JOBS_LOCK:
                    _LIVE_JOBS.discard(token)

        self.state()  # gives up on what a closed program was working on
        with _LIVE_JOBS_LOCK:
            _LIVE_JOBS.add(token)
        try:
            with self.change() as state:
                if check is not None:
                    check(state)
                one = find(state)
                if one is None:
                    raise ValueError("nothing to work on")
                if one.get("is") == "working":
                    raise ValueError("that is being done already")
                one |= {"is": "working", "stage": None, "why": None, "pid": os.getpid(), "job": token}
            if wait:
                return run()
            threading.Thread(target=run, name="dnb-jam-job", daemon=True).start()
            return dict(one)
        except BaseException:
            with _LIVE_JOBS_LOCK:
                _LIVE_JOBS.discard(token)
            raise

    def wait(self, rev: int, seconds: float) -> dict[str, Any]:
        """The session as soon as it is newer than `rev`, or after `seconds`."""
        _check_seconds(seconds)
        until = time.monotonic() + seconds
        while (state := self.state())["rev"] <= rev and time.monotonic() < until:
            time.sleep(min(_WAIT_STEP_S, max(0.0, until - time.monotonic())))
        return state

    # --- versions ------------------------------------------------------------------------------

    def _version(self, number: int) -> dict[str, Any]:
        return shelf.read(self.dir / "versions" / f"{number:04d}.json")

    def spec(self, version: int | None = None) -> dict[str, Any]:
        state = self.state()
        number = state["at"] if version is None else version
        if not any(v["id"] == number for v in state["versions"]):
            raise ValueError(f"there is no version {number}")
        return self._version(number)

    def _push(self, state: dict[str, Any], spec: Mapping[str, Any], what: str, by: str) -> int:
        number = 1 + max((v["id"] for v in state["versions"]), default=0)
        atomic_write_text(self.dir / "versions" / f"{number:04d}.json", shelf.text_of(spec))
        state["versions"].append({"id": number, "after": state["at"], "what": what, "by": by, "at": _now()})
        state["at"] = number
        return number

    def _write_track(self, state: dict[str, Any], spec: Mapping[str, Any]) -> None:
        if state.pop("broken", None):
            # Somebody's edit with a slip in it is still their work.
            shutil.copyfile(self.track, self.dir / "broken.json")
        atomic_write_text(self.track, shelf.text_of(spec))
        state["stamp"] = self._stamp()

    def push(self, spec: Mapping[str, Any], what: str, by: str = "you", state: dict[str, Any] | None = None) -> dict[str, Any]:
        """Make `spec` the current version. The title belongs to the folder and stays."""
        if state is None:
            with self.change() as state:
                return self.push(spec, what, by, state)
        spec = {**spec, "title": self._version(state["at"]).get("title")}
        load(spec)
        if spec != self._version(state["at"]):
            self._push(state, spec, what, by)
            self._write_track(state, spec)
        return state

    def go(self, where: str | int) -> dict[str, Any]:
        """`undo`, `redo`, or the number of a version."""
        with self.change() as state:
            now = next(v for v in state["versions"] if v["id"] == state["at"])
            if where == "undo":
                number = now["after"] or now["id"]
            elif where == "redo":
                number = max((v["id"] for v in state["versions"] if v["after"] == now["id"]), default=now["id"])
            else:
                if isinstance(where, bool):
                    raise ValueError(f"there is no version {where!r}")
                number = int(where)
                if not any(v["id"] == number for v in state["versions"]):
                    raise ValueError(f"there is no version {number}")
            if number != state["at"]:
                state["at"] = number
                self._write_track(state, self._version(number))
        return state

    # --- changing the track --------------------------------------------------------------------

    def louder(self, layer: str, db: float, sections: Sequence[str] | None = None, by: str = "you") -> dict[str, Any]:
        db = _finite(db, "db")
        with self.change() as state:
            spec = edit.louder(self._version(state["at"]), layer, db, sections)
            return self.push(spec, f"{layer} {db:+g} dB{_in(sections)}", by, state)

    def switch(self, layer: str, on: bool, sections: Sequence[str] | None = None, by: str = "you") -> dict[str, Any]:
        with self.change() as state:
            spec = edit.switch(self._version(state["at"]), layer, on, sections)
            return self.push(spec, f"{layer} {'on' if on else 'off'}{_in(sections)}", by, state)

    def rewrite(self, change: Mapping[str, Any], what: str, sections: Sequence[str] | None = None,
                layers: Sequence[str] | None = None, by: str = "you") -> dict[str, Any]:
        with self.change() as state:
            spec = edit.rewrite(self._version(state["at"]), change, sections, layers)
            return self.push(spec, what, by, state)

    def move(self, moves: Mapping[str, Any], what: str, sections: Sequence[str] | None = None, layers: Sequence[str] | None = None,
             by: str = "agent") -> dict[str, Any]:
        """Change the track by any of `MOVES`."""
        with self.change() as state:
            return self.push(self._moved(state, moves, sections, layers), what, by, state)

    def _moved(self, state: Mapping[str, Any], moves: Mapping[str, Any], sections: Sequence[str] | None, layers: Sequence[str] | None) -> dict[str, Any]:
        if unknown := sorted(set(moves) - set(MOVES)):
            raise ValueError(f"there is no move {unknown[0]!r}; use {', '.join(MOVES)}")
        spec = self._version(state["at"])
        if moves.get("take"):
            spec = _written(spec, self.theme(_find(state["takes"], moves["take"], "take")), sections)
        if moves.get("theme"):
            spec = _written(spec, moves["theme"], sections)
        if moves.get("rewrite"):
            spec = edit.rewrite(spec, moves["rewrite"], sections, layers)
        for place, steps in (moves.get("tone") or {}).items():
            if place not in PLACES:
                raise ValueError(f"there is no {place!r} to change the sound of; use {', '.join(PLACES)}")
            layer, part = PLACES[place]
            spec = edit.tone(spec, layer, {axis: _finite(step, axis) for axis, step in steps.items()}, sections, part)
        changes = dict(moves.get("changes") or {})
        if sections:
            for layer, db in (changes.pop("mix", None) or {}).items():
                spec = edit.louder(spec, layer, _finite(db or 0, layer), sections)
            if rest := sorted(set(changes) - {"sections"}):
                raise ValueError(f"{rest[0]!r} can only change for the whole track, not{_in(sections)}")
        return merge(spec, changes)

    def to_taste(self, by: str = "you") -> str:
        """Turn the sounds to what was liked in other tracks. A version of its own, so one undo takes it back; returns what was done."""
        if not self.taste.leaning().told():
            return ""
        with self.change() as state:
            spec, words = self.taste.towards(self._version(state["at"]))
            if words:
                self.push(spec, f"to your taste: {words}", by, state)
        return words

    # --- takes ---------------------------------------------------------------------------------

    def add_take(self, take: Mapping[str, Any], file: str | Path | None = None, name: str | None = None, by: str = "you") -> dict[str, Any]:
        """Keep what `take.hear` or `song.part` heard; `file` is its recording."""
        with self.change() as state:
            number = _next(state, "takes")
            of_kind = 1 + sum(one["take"]["kind"] == take["kind"] for one in state["takes"])
            one = {"id": number, "name": name or f"{str(take['kind']).capitalize()} {of_kind}", "by": by, "at": _now(),
                   "file": self._short(file) if file else None, "take": dict(take)}
            state["takes"].append(one)
        return one

    def hear(self, file: str | Path, kind: str, *, click: Click | None = None, over_track: bool = False, start_s: float = 0.0,
             length_s: float | None = None, name: str | None = None, by: str = "you") -> dict[str, Any]:
        """Listen to a recording and keep it as a take in the key and tempo of the track."""
        from . import take

        spec = self.spec()
        heard = take.hear(file, kind, bpm=float(spec.get("bpm", 174)), key=edit.arguments(spec)["key"], click=click,
                            over_track=over_track, start_s=start_s, length_s=length_s)
        return self.add_take(heard, file, name, by)

    def _short(self, file: str | Path) -> str:
        """Files of the jam are named from its folder, so that the folder can move."""
        path = Path(file).resolve()
        home = self.home.resolve()
        return path.relative_to(home).as_posix() if path.is_relative_to(home) else str(path)

    def theme(self, one: Mapping[str, Any]) -> dict[str, Any]:
        """What a take is as part of a theme."""
        file = (one["take"].get("voice") or {}).get("file") or one["file"]
        return themes.of_take(one["take"], str(self.home / file) if file else None)

    def edit_take(self, number: str, take: Mapping[str, Any] | None) -> dict[str, Any]:
        """Correct what was heard; None throws the take away. Its recording stays on disk."""
        if take is not None and not isinstance(take, Mapping):
            raise ValueError("change must be an object or null")
        with self.change() as state:
            one = _find(state["takes"], number, "take")
            if take is None:
                state["takes"].remove(one)
            else:
                fixed = {**one["take"], **{k: v for k, v in take.items() if k in ("bars", "notes", "hits", "parts", "chords", "key")}}
                if "bars" in take and (isinstance(fixed["bars"], bool) or not isinstance(fixed["bars"], int) or fixed["bars"] not in themes.SIZES):
                    raise ValueError(f"bars must be one of {', '.join(map(str, themes.SIZES))}")
                if "voice" in take:
                    if not isinstance(take["voice"], Mapping):
                        raise ValueError("take.voice must be an object")
                    old_voice = one["take"].get("voice")
                    if not isinstance(old_voice, Mapping):
                        raise ValueError("this take has no voice to edit")
                    edited_voice = {k: v for k, v in take["voice"].items() if k != "file"}
                    if "file" in old_voice:
                        edited_voice["file"] = old_voice["file"]
                    fixed["voice"] = edited_voice
                if any(fixed.get(part) for part in ("notes", "hits", "parts", "chords", "voice")):
                    themes.read(self.theme({**one, "take": fixed}))
                one["take"] = fixed
        return state

    def use(self, number: str, sections: Sequence[str] | None = None, by: str = "you") -> dict[str, Any]:
        """Write the track from a take, or play the take in just these sections."""
        with self.change() as state:
            one = _find(state["takes"], number, "take")
            made = _written(self._version(state["at"]), self.theme(one), sections)
            return self.push(made, f"{one['name']}{_in(sections)}" if sections else f"written from {one['name']}", by, state)

    def tried(self, number: str) -> tuple[dict[str, Any], list[str]]:
        """What `use` would write from a take, to listen to it first, and the section where the take is heard."""
        state = self.state()
        theme = self.theme(_find(state["takes"], number, "take"))
        spec = _written(self._version(state["at"]), theme, None)
        layer = next(layer for part, layer in _HEARD_IN.items() if theme.get(part))
        plays = [section["name"] for section in spec["sections"] if set(str(section.get(layer, "-")).split()) - {"-"}]
        drops = [name for name in plays if name.startswith("Drop")]
        return spec, (plays if layer in ("vocal", "lead", "music") else drops or plays)[:1]

    # --- songs ---------------------------------------------------------------------------------

    def add_song(self, file: str | Path, name: str | None = None, by: str = "you") -> dict[str, Any]:
        """Bring a song along; `read_song` listens to it."""
        with self.change() as state:
            one = {"id": _next(state, "songs"), "name": name or Path(file).stem, "by": by, "at": _now(), "file": self._short(file),
                   "is": "reading", "pid": os.getpid()}
            state["songs"].append(one)
        return one

    def read_song(self, number: str, voice: str | Path | None = None) -> dict[str, Any]:
        """Write down a song that was added: tempo, key, chords, tune, and where it is strongest. `voice`: a recording of its voice alone, if there is one."""
        from . import song

        token = secrets.token_hex(8)

        def note(**said: Any) -> dict[str, Any]:
            with self.change() as state:
                one = _find(state["songs"], number, "song")
                one |= said
            return one

        with _LIVE_JOBS_LOCK:
            _LIVE_JOBS.add(token)
        try:
            note(pid=os.getpid(), job=token)
            song.ready(lambda text: note(stage=text) and None)
            note(stage=None)
            self._write_down(number, self._parts(number, voice))
        except Exception as exc:  # noqa: BLE001 - a file nothing can read must not leave the song waiting
            return note(**{"is": "unreadable", "why": str(exc)[:300] or type(exc).__name__, "stage": None, "pid": None, "job": None})
        except BaseException:
            note(**{"is": "unreadable", "why": "cancelled", "stage": None, "pid": None, "job": None})
            raise
        finally:
            with _LIVE_JOBS_LOCK:
                _LIVE_JOBS.discard(token)
        return note(parts={"is": "ready", "voice": self._short(voice)}) if voice else _find(self.state()["songs"], number, "song")

    def correct_song(self, number: str, right: Mapping[str, Any]) -> dict[str, Any]:
        """Say what was heard wrong in a song, on top of what was said before.

        `beats` in a bar, 3 or 4; `tempo`, 1 for twice as fast and -1 for half; `shift`, how many beats later
        the one comes; `key`, or None for the one that was heard.
        """
        if not isinstance(right, Mapping):
            raise ValueError("right must be an object")
        one = _find(self.state()["songs"], number, "song")
        if (one.get("parts") or {}).get("is") == "working":
            raise ValueError(f"{one['name']} is being taken apart right now")
        self.sheet(number)
        # Another tempo or meter finds its own ones.
        right = {**one.get("right", {}), **({"shift": 0} if {"beats", "tempo"} & set(right) else {}), **right}
        voice = (one.get("parts") or {}).get("voice")
        return self._write_down(number, self._parts(number, voice and self.home / voice), right)

    def _parts(self, number: str, voice: str | Path | None) -> dict[str, str | Path]:
        """What of a song is there on its own: what `split_song` left, and its `voice`."""
        parts = {name: file for name in ("bass", "music") if (file := self.dir / "songs" / number / f"{name}.flac").is_file()}
        return parts | ({"vocals": voice} if voice else {})

    def _write_down(self, number: str, parts: Mapping[str, str | Path], right: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from . import song

        one = _find(self.state()["songs"], number, "song")
        right = one.get("right", {}) if right is None else dict(right)
        sheet = song.read(self.home / one["file"], parts, right)
        atomic_write_text(self._sheet(number), json.dumps(sheet, allow_nan=False))
        with self.change() as state:
            one = _find(state["songs"], number, "song")
            one |= {"is": "ready", "stage": None, "pid": None, "job": None, "right": right,
                    **{name: sheet[name] for name in ("key", "bpm", "beats", "bars")}, "best": song.highlights(sheet)}
        return one

    def _sheet(self, number: str) -> Path:
        return self.dir / "songs" / f"{number}.json"

    def sheet(self, number: str) -> dict[str, Any]:
        one = _find(self.state()["songs"], number, "song")
        if one["is"] != "ready":
            raise ValueError(f"{one['name']} is {one['is']}" + (f": {one['why']}" if "why" in one else ""))
        return shelf.read(self._sheet(number))

    def song_part(self, number: str, first: int, bars: int = 8, by: str = "you") -> dict[str, Any]:
        """Some bars of a song as a take, with its voice if that was taken out of it; `first` counts from 0."""
        from . import song

        sheet = self.sheet(number)
        one = _find(self.state()["songs"], number, "song")
        found = song.part(sheet, first, bars, bpm=float(self.spec().get("bpm", 174)))
        if file := (one.get("parts") or {}).get("voice"):
            from . import vocals

            short = [(bar, played / sheet["beats"]) for bar, played in sheet.get("short", ())]
            clock = vocals.Clock.of_bars(sheet["bar_s"], first, found["bars"] // bars, short)
            if voice := vocals.pick(self.home / file, clock, found["bars"]):
                found["voice"] = {"file": file, **voice, "semitones": round(-sheet["cents_off"] / 100, 2)}
        return self.add_take(found, name=f"{one['name']}, bars {first + 1}-{first + bars}", by=by)

    def split_song(self, number: str, *, install: bool = False, wait: bool = True) -> dict[str, Any]:
        """Take the voice out of a song, so that the track can sing it; tune and chords are read again from the parts.

        The session tells in the song's `parts` how far it is. `install`: get the separator first if it is missing.
        """
        from . import unmix

        one = _find(self.state()["songs"], number, "song")
        file = self.home / one["file"]

        def check(state: dict[str, Any]) -> None:
            songs = state["songs"]
            now = _find(songs, number, "song")
            if now["is"] == "reading":
                raise ValueError(f"{now['name']} is still being read")
            if now["is"] != "ready":
                raise ValueError(f"{now['name']} is {now['is']}" + (f": {now['why']}" if now.get("why") else ""))
            if any((other.get("parts") or {}).get("is") == "working" for other in songs):
                raise ValueError("one song at a time: another one is being taken apart")

        ready = unmix.status()["ready"]
        if not ready and not install:
            check(self.state())
            raise unmix.NotInstalled("taking the voice out of a song needs the separator, which isn't installed")

        def work(say: Callable[[str], None]) -> dict[str, Any]:
            from . import vocals

            if not ready:
                unmix.install(say)
            parts = unmix.unmix(file, self.dir / "songs" / number, say=say)
            say("reading its chords and tune again")
            sung = vocals.sings(parts["vocals"], file)
            self._write_down(number, {name: parts[name] for name in ("bass", "music", *(["vocals"] if sung else []))})
            return {"voice": self._short(parts["vocals"]) if sung else None}

        return self._job(lambda state: _find(state["songs"], number, "song").setdefault("parts", {}), work, wait, check=check)

    # --- the reference -------------------------------------------------------------------------

    def set_reference(self, file: str | Path | None, name: str | None = None, by: str = "you", wait: bool = True) -> dict[str, Any]:
        """Hold the track against a finished one from here on, starting with a `compare`; None takes it away."""
        with self.change() as state:
            state["reference"] = file and {"id": _next(state, "references"), "name": name or Path(file).stem, "by": by, "at": _now(), "file": self._short(file)}
        return self.compare(wait=wait) if file else {}

    def _reference(self) -> dict[str, Any]:
        if not (one := self.state().get("reference")):
            raise ValueError("there is no finished track to compare with yet")
        return one

    def compare(self, *, wait: bool = True) -> dict[str, Any]:
        """Hold the current version against the reference. The session has the result in `reference`: `advice` for `follow` (those that `can` be done), and about which `version`."""
        one, state = self._reference(), self.state()
        at, file = state["at"], self.home / one["file"]

        def find(state: dict[str, Any]) -> dict[str, Any] | None:
            now = state.get("reference") or {}
            return now if now.get("id") == one["id"] else None  # Nobody waits for the one that was there before.

        def work(say: Callable[[str], None]) -> dict[str, Any]:
            from . import beside, compare

            spec = self._version(at)
            if "track" not in one:
                say("listening to it")
                facts = beside.facts(file)
                with self.change() as state:  # It can be heard from now on.
                    if (target := find(state)) is not None:
                        target["track"] = facts
            say("mixing your track")
            mix = self.loop(spec=spec)["id"]
            if mix is None:
                raise ValueError("nothing plays in your track yet")
            say("comparing the two")
            found = compare.compare(self.sound(f"loop:{mix}"), file, spec=spec)
            advice = [{**item, "can": compare.can_follow(item)} for item in found["advice"]]
            return {"version": at, "lufs": found["loudness"]["render_lufs"], "advice": advice}

        return self._job(find, work, wait)

    def follow(self, which: Sequence[int] | None = None, by: str = "you") -> dict[str, Any]:
        """Take advice of the last comparison, by its place in the list; None takes all of it that says how."""
        from .compare import follow

        if which is not None and any(isinstance(i, bool) or not isinstance(i, int) for i in which):
            raise ValueError("which must be a list of advice numbers")
        self._reference()
        with self.change() as state:
            ref = state.get("reference")
            if not ref:
                raise ValueError("there is no finished track to compare with yet")
            if ref.get("is") == "working":
                raise ValueError("still comparing with the reference")
            advice, taken = ref.get("advice") or [], self.taken(state)
            if wrong := [i for i in which or () if not 0 <= i < len(advice)]:
                raise ValueError(f"there is no advice {wrong[0]}: the last comparison has {len(advice)}")
            items = [item for i, item in enumerate(advice) if (which is None or i in which) and item["can"] and i not in taken]
            if not items:
                raise ValueError("there is nothing in it that can be done for you")
            spec = self._version(state["at"])
            for item in items:
                spec = follow(spec, item)
            self.push(spec, f"like the reference: {', '.join(item['do'] for item in items)}", by, state)
            for item in items:
                item["taken"] = state["at"]
        return state

    def taken(self, state: Mapping[str, Any]) -> list[int]:
        """The advice, by its place, that the current version has in it."""
        line = _line(state)
        return [i for i, item in enumerate((state.get("reference") or {}).get("advice") or []) if item.get("taken") in line]

    def beside(self, sections: Sequence[str] | None = None, first: int | None = None) -> dict[str, Any]:
        """A `loop` of what the reference does where ours has these sections, or from its bar `first` on; `plays` tells which bars those are."""
        from . import beside

        one = self._reference()
        if "track" not in one:
            raise ValueError(f"{one['name']} is still being listened to")
        song, file, track = load(self.spec()), self.home / one["file"], one["track"]
        bars = beside.bars_for(song, sections, track, first)
        if not bars:
            raise ValueError(f"there is no section {', '.join(sections or ())}")
        said = json.dumps([str(file), file.stat().st_mtime_ns, track["start_s"], track["bpm"], bars, song.bpm])

        def make() -> dict[str, Any]:
            made = _seamless(*beside.loop(file, track, bars, song.bpm), 1)
            made["facts"]["plays"] = beside.stretches(bars)
            return made

        return self._loop_of(said, make)

    # --- the files that go out -----------------------------------------------------------------

    def release(self, *, wait: bool = True, **how: Any) -> dict[str, Any]:
        """`release.release` for the track as it is now; `state()["release"]` tells how far it is."""
        from .release import release

        at = self.state()["at"]
        found = self._job(lambda now: now.setdefault("release", {}),
                          lambda say: {"note": None, **release(self.spec(at), self.home, say=say, **how), "version": at, "at": _now()}, wait)
        if found["is"] == "failed":
            raise ValueError(found["why"])
        return found

    # --- offers --------------------------------------------------------------------------------

    def offer(self, options: Sequence[Mapping[str, Any]], *, layer: str | None = None, sections: Sequence[str] | None = None,
              layers: Sequence[str] | None = None, text: str | None = None, by: str = "agent") -> dict[str, Any]:
        """Put up to six versions next to the current one, to be chosen by ear: `[{"name", "spec"}]`, or a name and some of `MOVES`."""
        if not 1 <= len(options) <= _MOST_OPTIONS:
            raise ValueError(f"offer 1 to {_MOST_OPTIONS} options, got {len(options)}")
        with self.change() as state:
            made = []
            for option in options:
                moves = {name: value for name, value in option.items() if name != "name"}
                made.append({"name": option.get("name"), "spec": moves["spec"] if "spec" in moves else self._moved(state, moves, sections, layers)})
            return self._offer(state, _next(state, "offers"), made, state["at"], layer=layer, sections=sections, text=text, by=by)

    def _offer(self, state: dict[str, Any], number: str, options: Sequence[Mapping[str, Any]], base: int, *, layer: str | None,
               sections: Sequence[str] | None, text: str | None = None, by: str = "you", **more: Any) -> dict[str, Any]:
        now = self._version(base)
        like = [traits(now, sections)]
        for i, option in enumerate(options):
            spec = {**option["spec"], "title": now.get("title")}
            load(spec)
            if spec == now:
                raise ValueError(f"option {option.get('name') or i + 1!r} changes nothing")
            atomic_write_text(self._option(number, i), shelf.text_of(spec))
            like.append(traits(spec, sections))
        one = {"id": number, "layer": layer, "sections": list(sections or ()), "text": text, "by": by, "at": _now(), "base": base,
               "options": [str(option.get("name") or f"option {i}") for i, option in enumerate(options, 1)], "picked": None, "traits": compared(like), **more}
        state["offers"].append(one)
        return one

    def _option(self, number: str, i: int) -> Path:
        return self.dir / "offers" / f"{number}-{i}.json"

    def others(self, layer: str, sections: Sequence[str] | None = None) -> dict[str, Any]:
        """Offer other takes of a layer, or of the way the track goes (`form`); asking again brings new ones.

        Two of the three are nearest to what was liked before.
        """
        state = self.state()
        at = state["at"]
        spec = self._version(at)
        turn = sum(one["layer"] == layer and one["by"] == "you" and not one.get("search") for one in state["offers"])
        leaning = self.taste.leaning()
        known = any(leaning.at(place) for place, (where, _) in PLACES.items() if where == layer)
        found = edit.takes(spec, layer, sections, turn=turn, count=_TAKES * 3 if known else _TAKES)
        if known and len(found) > _TAKES:
            far = {i: leaning.far(traits(one["spec"], sections)) for i, one in enumerate(found)}
            nearest = sorted(far, key=far.__getitem__)[:_TAKES - 1]
            found = [found[i] for i in sorted([*nearest, next(i for i in far if i not in nearest)])]
        if not found:
            raise ValueError("there is no tune yet: hum one first" if layer == "lead" else
                             "only a track that was written here can go another way" if layer == "form" else
                             f"there are no other takes of {layer}{_in(sections)}: it does not play there")
        with self.change() as now:
            return self._offer(now, _next(now, "offers"), found, at, layer=layer, sections=sections, by="you")

    def hunt(self, layer: str, sections: Sequence[str] | None = None, part: str | None = None) -> dict[str, Any]:
        """Start looking for the sound of a layer, or of one of the drums: a few around the one it has. `closer` goes on."""
        if layer == "drums":
            part = part or "snare"
        with self.change() as state:
            return self._around(state, state["at"], layer, sections, {"part": part, "round": 1, "reach": hunt.REACH, "center": {}})

    def closer(self, number: str, i: int | None = None) -> dict[str, Any]:
        """The next round of a search: closer to option `i`, or to the sound as it is (-1). None: others around the same one."""
        with self.change() as state:
            one = _find(state["offers"], number, "offer")
            search = one.get("search")
            if not search or one["picked"] is not None:
                raise ValueError(f"offer {number} is not a search that goes on")
            if i is not None and not -1 <= i < len(one["options"]):
                raise ValueError(f"offer {number} has options 0 to {len(one['options']) - 1}, not {i}")
            center, reach = search["center"], search["reach"]
            if i is not None:
                self._learn(one, i + 1)
                center = search["steps"][i] if i >= 0 else {}
                reach = hunt.nearer(reach, found=center not in ({}, search["center"]))
            made = self._around(state, one["base"], one["layer"], one["sections"], {**search, "round": search["round"] + 1, "reach": reach, "center": center})
            one |= {"picked": -1 if i is None else i, "then": made["id"]}
        return made

    def _around(self, state: dict[str, Any], base: int, layer: str, sections: Sequence[str] | None, search: dict[str, Any]) -> dict[str, Any]:
        """Offer sounds around the `center` of a search. Everything in it is in steps from the sound in version `base`."""
        spec, part, place = self._version(base), search["part"], search["part"] or layer
        mine = edit.sounds(spec, layer, sections, part)
        now = tones.positions(spec, mine, pitched=layer != "drums")
        rounds = [one for one in state["offers"] if "id" in search and one.get("search", {}).get("id") == search["id"]]
        leaning = self.taste.leaning([(one["traits"], one["liked"]) for one in rounds if "liked" in one and one["traits"][0]], self._search(search.get("id", "")))

        def there(steps: Mapping[str, float]) -> dict[str, float]:
            return {axis: at + steps.get(axis, 0.0) for axis, at in now.items()}

        center, number = search["center"], _next(state, "offers")
        found = hunt.around(there(center), tones.room(spec, mine, pitched=layer != "drums"), search["reach"], liked=leaning.at(place),
                            tried=[there(steps) for one in rounds for steps in one["search"]["steps"]], seed=zlib.crc32(self._search(number).encode()))
        options = [{"name": "the one you liked", "spec": edit.tone(spec, layer, center, sections, part), "steps": center}] if center else []
        for one in found:
            steps = {axis: round(one[axis] - at, 3) for axis, at in now.items() if abs(one[axis] - at) >= 0.01}
            made = edit.tone(spec, layer, steps, sections, part)
            if made["sounds"] != spec["sounds"] and all(made["sounds"] != other["spec"]["sounds"] for other in options):
                named = tones.words({axis: steps.get(axis, 0.0) - center.get(axis, 0.0) for axis in now})
                options.append({"name": named, "spec": made, "steps": steps})
        if len(options) <= bool(center):
            raise ValueError(f"the {place} has nothing to turn{_in(sections)}: only other takes of it can sound different")
        search = {"id": number, **search, "steps": [option["steps"] for option in options]}
        return self._offer(state, number, options, base, layer=layer, sections=sections, search=search)

    def _search(self, number: str) -> str:
        return f"{self.home.name}/{number}"

    def _learn(self, one: dict[str, Any], liked: int) -> None:
        """`liked` counts from how it was (0)."""
        if "liked" not in one and (options := one.get("traits")):
            one["liked"] = liked
            self.taste.learn(options, liked, self._search((one.get("search") or one)["id"]))

    def option(self, number: str, i: int) -> dict[str, Any]:
        """What the track would be with option `i` of an offer."""
        return self._made(self.state(), number, i)

    def _made(self, state: Mapping[str, Any], number: str, i: int) -> dict[str, Any]:
        one = _find(state["offers"], number, "offer")
        if not 0 <= i < len(one["options"]):
            raise ValueError(f"offer {number} has options 0 to {len(one['options']) - 1}, not {i}")
        made = shelf.read(self._option(number, i))
        # Work that went on elsewhere since the offer was made stays.
        return made if state["at"] == one["base"] else edit.carry(self._version(state["at"]), self._version(one["base"]), made)

    def pick(self, number: str, i: int | None, by: str = "you") -> dict[str, Any]:
        """Take option `i` of an offer, or keep what there was (None)."""
        with self.change() as state:
            one = _find(state["offers"], number, "offer")
            spec = None if i is None else self._made(state, number, i)
            one["picked"] = -1 if i is None else i
            if by == "you":
                self._learn(one, 0 if i is None else i + 1)
            if spec is not None:
                search = one.get("search")
                what = f"{search['part'] or one['layer']}: {tones.words(search['steps'][i])}" if search else f"{one['layer'] or 'take'}: {one['options'][i]}"  # type: ignore[index]
                self.push(spec, what + _in(one["sections"]), by, state)
        return state

    # --- talk ----------------------------------------------------------------------------------

    def say(self, text: str, *, layer: str | None = None, sections: Sequence[str] | None = None, by: str = "you", to: int | None = None) -> dict[str, Any]:
        """A note on the track, or on one part of it; `to` answers another one."""
        text = str(text).strip()[:4000]
        if not text:
            raise ValueError("the note is empty")
        with self.change() as state:
            one = {"id": 1 + max((t["id"] for t in state["talk"]), default=0), "by": by, "text": text, "at": _now(),
                   "layer": layer if layer in LAYERS else None, "sections": list(sections or ()), "version": state["at"]}
            if to is not None:
                one["to"] = to
            state["talk"].append(one)
        return one

    def news(self, *, mark: bool = True, seconds: float = 0.0, name: str | None = None) -> dict[str, Any]:
        """What the person said and did since the agent, whose `name` the page shows, last looked; waits up to `seconds` for a note or a pick."""
        _check_seconds(seconds)
        until = time.monotonic() + seconds
        my_until: float | None = None
        marked = False

        def collect(state: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            seen = {"read": 0, "version": 0, "takes": 0, "picks": [], **state["agent"]}
            notes = [t for t in state["talk"] if t["id"] > seen["read"] and t["by"] == "you"]
            picks = [o for o in state["offers"] if o["by"] == "agent" and o["picked"] is not None and o["id"] not in seen["picks"]]
            return seen, {
                "notes": notes,
                "changes": [v for v in state["versions"] if v["by"] == "you" and v["after"] and v["id"] > seen["version"]],
                "takes": [t for t in state["takes"] if t["by"] == "you" and int(t["id"][1:]) > seen["takes"]],
                "picks": picks,
            }

        try:
            while True:
                state = self.state()
                _, out = collect(state)
                left = until - time.monotonic()
                if out["notes"] or out["picks"] or left <= 0:
                    break
                if state["agent"].get("until", 0) < time.time() + 2:
                    my_until = round(time.time() + min(left, _LISTENING_S) + 3, 1)
                    with self.change() as state:
                        state["agent"] |= {"until": my_until, **({"name": name} if name else {})}
                time.sleep(min(_WAIT_STEP_S, max(0.0, left)))
            if mark:
                with self.change() as state:
                    seen, out = collect(state)
                    # What comes in from here on is news the next time.
                    state["agent"] = seen | {
                        "read": max((t["id"] for t in state["talk"]), default=0),
                        "version": max((v["id"] for v in state["versions"]), default=0),
                        "takes": max(state.get("last", {}).get("takes", 0), max((int(t["id"][1:]) for t in state["takes"]), default=0)),
                        "picks": [o["id"] for o in state["offers"] if o["picked"] is not None],
                        "at": _now(),
                        "until": 0,
                        **({"name": name} if name else {}),
                    }
                    marked = True
            return out
        finally:
            if my_until is not None and not marked:
                try:
                    with self.change() as state:
                        if state["agent"].get("until") == my_until:
                            state["agent"]["until"] = 0
                except Exception:  # noqa: BLE001
                    log.debug("jam: could not clear listening flag", exc_info=True)

    # --- listening -----------------------------------------------------------------------------

    def loop(self, sections: Sequence[str] | None = None, *, spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Mix some sections so that they repeat without a seam, or the whole track once: `{"id", "length_s", "lufs"}`."""
        from .kit import WAIT_S, build_kit
        from .mixdown import mixdown

        spec = spec or self.spec()
        song = load(spec)
        times = 2 if sections else 1
        part = load(edit.only(spec, edit.pick(spec, sections), times))
        used = part.used_sounds()
        if not used:
            return {"id": None, "length_s": round(part.bars / times * part.bar_s, 4), "lufs": None}
        self.dir.mkdir(parents=True, exist_ok=True)
        with state_lock("kit", base_dir=self.dir, always_lock=True, timeout=WAIT_S):
            # Notes elsewhere can make a sound longer, so the lengths come from the whole song.
            kit = build_kit(song, self.dir / "kit", only=used, side_by_side=True)
            _keep_sounds(self.dir / "kit", [item.path for item in kit])
        said = json.dumps([str(part), [item.path.name for item in kit], times], sort_keys=True, default=str)
        return self._loop_of(said, lambda: _seamless(mixdown(part, kit).audio, part.bars * part.bar_s, times))

    def _loop_of(self, said: str, make: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """The facts of a loop that `said` tells everything about, made only once."""
        name = hashlib.sha1(said.encode(), usedforsecurity=False).hexdigest()[:16]
        path = self.dir / "loops" / f"{name}.wav"
        facts = path.with_suffix(".json")

        def read_existing() -> dict[str, Any] | None:
            if path.is_file() and facts.is_file():
                try:
                    return json.loads(facts.read_text(encoding="utf-8"))
                except (FileNotFoundError, ValueError):
                    return None
            return None

        with state_lock("loops", base_dir=self.dir, always_lock=True, timeout=30.0):
            if existing := read_existing():
                return existing
        made = make()
        with state_lock("loops", base_dir=self.dir, always_lock=True, timeout=30.0):
            if existing := read_existing():
                return existing
            _keep_loop(path, made)
            payload = {"id": name, **made["facts"]}
            atomic_write_text(facts, json.dumps(payload, allow_nan=False))
            return payload

    def measure(self, sections: Sequence[str], spec: Mapping[str, Any] | None = None, *,
                include_loudness: bool = True) -> dict[str, Any]:
        """`preview.measure` for some sections. Their loop is then ready to be played."""
        from .dsp import read_audio
        from .preview import measure

        spec = spec or self.spec()
        made = self.loop(sections, spec=spec)
        if made["id"] is None:
            return {"sections": [], "remarks": ["nothing plays there"], "changes": {}}
        path = self.dir / "loops" / f"{made['id']}.wav"
        return measure(load(edit.only(spec, edit.pick(spec, sections))), read_audio(path, min_rate=4000), path,
                       include_loudness=include_loudness)

    def warm(self) -> None:
        """Render every sound of the track, so that the next loops only have to be mixed."""
        from .kit import WAIT_S, build_kit

        with state_lock("kit", base_dir=self.dir, always_lock=True, timeout=WAIT_S):
            _keep_sounds(self.dir / "kit", [item.path for item in build_kit(load(self.spec()), self.dir / "kit", side_by_side=True)])

    def sound(self, name: str) -> Path:
        """The file of a loop (`loop:<id>`), a song (`s1`), its voice (`s1:voice`) or the recording of a take (`t3`)."""
        from .. import path_guard

        kind, _, rest = name.partition(":")
        if kind == "loop":
            if not rest or not rest.isascii() or not rest.isalnum():
                raise ValueError(f"there is no sound {name}")
            loops = (self.dir / "loops").resolve()
            path = self.dir / "loops" / f"{rest}.wav"
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(loops):
                raise ValueError(f"there is no sound {name}")
            return path
        of = "songs" if name.startswith("s") else "takes"
        one = _find(self.state()[of], kind, of[:-1])
        file = one["file"] if not rest else (one.get("parts") or {}).get("voice") if rest == "voice" else None
        if not isinstance(file, str) or not file:
            raise ValueError(f"there is no sound {name}")
        raw = Path(file)
        path = raw if raw.is_absolute() else (self.home / raw)
        guarded = path_guard.guard_path(path, purpose="sound")
        if not raw.is_absolute():
            home_resolved = self.home.resolve()
            if not guarded.is_relative_to(home_resolved):
                raise ValueError(f"there is no sound {name}")
            cur = path
            while cur != self.home and cur != cur.parent:
                if cur.is_symlink():
                    raise ValueError(f"there is no sound {name}")
                cur = cur.parent
        if not guarded.is_file():
            raise ValueError(f"there is no sound {name}")
        return path if not raw.is_absolute() else guarded


def _written(spec: Mapping[str, Any], theme: Mapping[str, Any], sections: Sequence[str] | None) -> dict[str, Any]:
    """The track written from a theme, or with the theme in just these sections."""
    if not sections:
        # Notes can move anywhere, a voice sounds best where it was sung.
        return edit.rewrite(spec, {"theme": theme, **({"key": theme["key"]} if theme.get("voice") and theme.get("key") else {})})
    if theme.get("chords") or not {"melody", "bass", "drums", "growl", "voice"} & set(theme):
        return edit.rewrite(spec, {"theme": edit.in_key(spec, theme) if theme.get("chords") else theme}, sections)
    return edit.place(spec, theme, sections)


def _seamless(audio: Any, length_s: float, times: int) -> dict[str, Any]:
    """The last round of a loop, which has the tails of the round before in it."""
    from .. import loudness
    from .dsp import SR, np, signal

    size = round(length_s * SR)
    mine = audio[size - size // times:size] if times > 1 else audio
    heard = signal.sosfilt(np.asarray(loudness._k_filter(SR)), mine, axis=0)
    level = float((heard ** 2).sum(axis=1).mean())
    return {"audio": np.clip(mine, -1.0, 1.0), "facts": {"length_s": round(length_s / times, 4), "lufs": round(10 * float(np.log10(level + 1e-12)) - 0.691, 2)}}


def _keep_sounds(folder: Path, used: Sequence[Path]) -> None:
    """Forget the rendered sounds nobody asked for in the longest time."""
    for path in {path for path in used if path.parent == folder}:
        with suppress(OSError):
            os.utime(path)
    for path in sorted(folder.glob("*.wav"), key=lambda p: p.stat().st_mtime)[:-max(_SOUNDS_KEPT, len(used))]:
        with suppress(OSError):
            path.unlink()


def _keep_loop(path: Path, made: Mapping[str, Any]) -> None:
    from ..audio_synth import _write_wav
    from .dsp import SR

    path.parent.mkdir(parents=True, exist_ok=True)
    old = sorted(path.parent.glob("*.wav"), key=lambda p: p.stat().st_mtime)
    for gone in old[:-_LOOPS_KEPT]:
        with suppress(OSError):  # The page may be playing it.
            gone.unlink()
            gone.with_suffix(".json").unlink()
    _write_wav(path, made["audio"], SR, True)


def _jobs(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Everything `_job` or `read_song` keeps track of."""
    jobs = (state.get("release"), state.get("reference"), *state["songs"], *(song.get("parts") for song in state["songs"]))
    return [job for job in jobs if job and "is" in job]


def _line(state: Mapping[str, Any]) -> set[int]:
    """The current version and all it was made from."""
    after = {v["id"]: v["after"] for v in state["versions"]}
    line, at = set(), state["at"]
    while at and at not in line:
        line.add(at)
        at = after.get(at)
    return line


def _orphaned(job: Mapping[str, Any]) -> bool:
    if job["is"] not in ("working", "reading"):
        return False
    pid = job.get("pid")
    if pid is None:
        return False
    if pid == os.getpid():
        token = job.get("job")
        if token is None:
            return False
        with _LIVE_JOBS_LOCK:
            return token not in _LIVE_JOBS
    from ..bridge_client import _pid_is_alive

    return _pid_is_alive(pid) is False


def _in(sections: Sequence[str] | None) -> str:
    return f" in {', '.join(sections)}" if sections else ""


def _next(state: dict[str, Any], what: str) -> str:
    """The id for one more of the takes, songs or offers. None comes twice: what was thrown away may still be talked about."""
    last = state.setdefault("last", {})
    last[what] = 1 + last.get(what, 0)
    return f"{what[0]}{last[what]}"


def _find(items: Sequence[dict[str, Any]], number: str, what: str) -> dict[str, Any]:
    found = next((item for item in items if item["id"] == number), None)
    if found is None:
        raise ValueError(f"there is no {what} {number!r}")
    return found


# --- what the page draws --------------------------------------------------------------------------

_ROWS = ("kick", "snare", "tops", "perc")


def arrangement(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Every section and layer with what it plays: a hit is `[step in the section, length, height 0-1, dB]`."""
    song = load(spec)
    off = (spec.get("notes") or {}).get("off", {})
    layers = []
    for layer in LAYERS:
        hits = list(song.hits(layer))
        pitched = [h.midi for h in hits]
        low, high = (min(pitched), max(pitched)) if pitched else (0, 0)
        cells = []
        for section in song.sections:
            start, stop = section.start * STEPS, (section.start + section.bars) * STEPS
            mine = [h for h in hits if start <= h.step < stop]
            row = [[round(h.step - start, 2), round(h.length, 2), _height(song.sounds[h.sound].bus, h.midi, low, high, layer), round(h.db, 1)] for h in mine]
            first, last = section.level.get(layer, (0.0, 0.0))
            cells.append({"hits": row, "level": [first, last], "off": layer in off.get(section.name, {})})
        layers.append({"name": layer, "db": song.mix.get(layer, 0.0), "cells": cells})
    notes = spec.get("notes") or {}
    style, theme = notes.get("style"), notes.get("theme") or {}
    # A name from `leads`, or None when somebody wrote a sound of their own.
    sound = theme.get("sound") or compose.STYLE_LEADS.get(style or "jump_up")
    return {"title": song.title, "key": song.key, "bpm": song.bpm, "bar_s": song.bar_s, "bars": song.bars,
            "sections": [{"name": s.name, "start": s.start, "bars": s.bars} for s in song.sections], "layers": layers,
            "theme": {**{part: bool(theme.get(part)) for part in themes.PARTS},
                      "sound": sound if isinstance(sound, str) else None, "drop": theme.get("drop", "none")},
            "style": style, "leads": _leads()}


def _height(bus: str, midi: int, low: int, high: int, layer: str) -> float:
    if layer == "drums":
        return round(1 - (_ROWS.index(bus) if bus in _ROWS else 3) / 3 * 0.9, 2) if bus != "kick" else 0.0
    return round((midi - low) / (high - low), 2) if high > low else 0.5


def _leads() -> list[str]:
    from .band import LEADS

    return list(LEADS)
