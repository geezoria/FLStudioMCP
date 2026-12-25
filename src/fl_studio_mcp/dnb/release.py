"""One step from a track to the files that go out: masters for clubs and streaming, an instrumental, stems, a check of each.

FL Studio mixes when it is closed, `mixdown` stands in for it when it isn't. A project somebody
changed in FL is rendered as it is; then only the masters can be made, because the spec no longer
knows what plays.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import master, project
from .dsp import db, np, read_audio
from .kit import build_kit
from .mixdown import mixdown
from .shelf import folder_name
from .spec import Song, load, merge

# What to press the mix with against the master of the spec, and where its true peaks end. Streaming turns loud
# masters down to about -14 LUFS, so there the version with the harder hits wins; Spotify asks loud ones for -2 dBTP.
VERSIONS: dict[str, tuple[float, float, str]] = {
    "club": (0.0, -1.0, "as loud as the track is meant to be; for DJs, SoundCloud and friends"),
    "streaming": (-3.0, -2.0, "less pressed, so it hits harder where every song is played equally loud"),
}
STEMS = {"Drums": ("drums",), "Bass": ("sub", "growl", "echo"), "Music": ("music", "lead"), "Vocals": ("vocal",),
         "Effects": ("fx", "reverb", "delay")}
_STEM_PEAK_DB = -3.0

Say = Callable[[str], None]


def _check_cancel(cancel: Any) -> None:
    if cancel is not None and cancel.is_set():
        if hasattr(cancel, "raise_if_cancelled"):
            cancel.raise_if_cancelled()
        raise RuntimeError("release cancelled")


def _publish(staging: Path, folder: Path, files: list[dict[str, Any]], stale: Sequence[str] = ()) -> None:
    """Move finished `files` into `folder`. `stale` are ours from last time, gone unless made again; all others stay."""
    for entry in files:
        made = Path(entry["path"])
        to = folder / made.relative_to(staging)
        to.parent.mkdir(parents=True, exist_ok=True)
        entry["path"] = str(_replace(made, to))
    for name in stale:
        if str(folder / name) not in {entry["path"] for entry in files}:
            with contextlib.suppress(OSError):
                (folder / name).unlink()


def _replace(made: Path, to: Path) -> Path:
    """Put `made` where `to` is, or beside it while a player has `to` open: minutes of rendering are not lost to that."""
    for path in (to, *(to.with_name(f"{to.stem} {i}{to.suffix}") for i in range(2, 10))):
        try:
            os.replace(made, path)
            return path
        except PermissionError as exc:
            error = exc
    raise error


def release(spec: Mapping[str, Any], home: Path, *, mix: Path | None = None, stems: bool = True, artist: str = "",
            use_fl: bool | None = None, say: Say = lambda text: None, cancel: Any = None) -> dict[str, Any]:
    """Write `<home>/release/` for the track in `home`; `home/<title>.flp` is its project, if there is one.

    `mix` is a finished mix of it, exported from FL. `use_fl` False never starts FL, True insists on it.
    The files are made aside and appear there together at the end, so a run that fails changes nothing.
    `say` hears what is being done; `cancel` is an event that stops a render.
    """
    song = load(spec)
    _check_cancel(cancel)
    title, folder = song.title, home / "release"
    name = folder_name(title)
    own = home / f"{name}.flp"
    changed = mix is None and project.edited(own)
    tags = {"title": title, "artist": artist.strip(), "genre": "Drum & Bass", "comment": f"{song.bpm:g} BPM, {song.key}"}
    files: list[dict[str, Any]] = []
    home.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=home, prefix=".release-staging-"))
    maker = _Maker(song, spec, home, staging, use_fl, say, cancel)

    def out(label: str, what: str, audio: Any, ceiling_db: float, by: str) -> Any:
        _check_cancel(cancel)
        say(f"mastering: {label}")
        done = master.limit(master.trim(audio), ceiling_db)
        path = master.write(staging / f"{name} ({label}).wav", done, tags)
        files.append({"path": str(path), "what": what, "mixed_by": by, **master.check(path, ceiling_db)})
        return done

    try:
        if mix or changed:
            given = (read_audio(mix), "your export") if mix else (maker.changed(own), "FL Studio, with your changes")
            for version, (_, ceiling, doc) in VERSIONS.items():
                out(version, doc, given[0], ceiling, given[1])
            _check_cancel(cancel)
            _publish(staging, folder, files)
            missing = ["instrumental", "stems"] if stems else ["instrumental"]
            note = f"no {' and '.join(missing)}: the mix was changed outside the spec"
            return {"ok": True, "folder": str(folder), "files": files, "note": note}

        for version, (drive, ceiling, doc) in VERSIONS.items():
            _check_cancel(cancel)
            drive_db = max(-24.0, min(24.0, song.master["drive_db"] + drive))
            audio, by = maker.mix({"master": {"drive_db": drive_db}}, version)
            done = out(version, doc, audio, ceiling, by)
            if version == "club":
                _mp3(staging / f"{name}.mp3", done, tags, files)
        used = {song.sounds[sound].bus for sound in song.used_sounds()}
        if "vocal" in used:
            _check_cancel(cancel)
            silent = [{**section, "vocal": "-"} for section in spec["sections"]]
            if load(merge(spec, {"sections": silent})).used_sounds():
                audio, by = maker.mix({"sections": silent}, "instrumental")
                out("instrumental", "the club version without voices", audio, VERSIONS["club"][1], by)
        if stems:
            _check_cancel(cancel)
            say("writing the stems")
            files += maker.stems(name)
        _check_cancel(cancel)
        parts = [f"stems/{name} - {stem}.wav" for stem in STEMS] if stems else []
        _publish(staging, folder, files, [f"{name} (instrumental).wav", *parts])
        note = None if maker.by_fl else f"mixed by fLMCP, not by FL Studio: {maker.why}"
        return {"ok": True, "folder": str(folder), "files": files, **({"note": note} if note else {})}
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _mp3(path: Path, audio: Any, tags: Mapping[str, str], files: list[dict[str, Any]]) -> None:
    import soundfile as sf

    if "MP3" in sf.available_formats():
        master.write(path, audio, tags)
        files.append({"path": str(path), "what": "the club version to send around (320 kbit/s)", "mixed_by": files[-1]["mixed_by"],
                      "facts": {}, "wrong": []})


class _Maker:
    """Mixes versions of a track with FL Studio, or without it if FL can't."""

    def __init__(self, song: Song, spec: Mapping[str, Any], home: Path, folder: Path, use_fl: bool | None, say: Say, cancel: Any) -> None:
        self.song, self.spec, self.home, self.folder, self.say, self.cancel = song, spec, home, folder, say, cancel
        self.insist, self.by_fl, self.why = use_fl is True, use_fl is not False, "that was asked for"

    def mix(self, changes: Mapping[str, Any], label: str) -> tuple[Any, str]:
        song = load(merge(self.spec, changes))
        if self.by_fl:
            flp = self.folder / f"{folder_name(self.song.title)} ({label}).flp"
            self.folder.mkdir(parents=True, exist_ok=True)
            try:
                project.build(song, self.home.parent, to=flp, kit_dir=self.home / "kit")
                return self.fl(flp), "FL Studio"
            except _NoRender as exc:
                if self.insist:
                    raise ValueError(str(exc)) from None
                self.by_fl, self.why = False, str(exc)
            finally:
                flp.unlink(missing_ok=True)
        self.say(f"mixing: {label}")
        return mixdown(song, build_kit(song, self.home / "kit")).audio, "fLMCP"

    def changed(self, flp: Path) -> Any:
        try:
            return self.fl(flp)
        except _NoRender as exc:
            raise ValueError(f"{flp.name} was changed in FL Studio, and only FL can render that: {exc}. Close it, or export the mix from "
                             "it and give that file") from None

    def fl(self, flp: Path) -> Any:
        from .. import fl_render

        self.say(f"FL Studio renders {flp.stem}")
        path = self.folder / f"{flp.stem} render {time.time_ns():x}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            found = fl_render.render(flp, path, timeout_sec=900.0, cancel_event=self.cancel)
            if found.get("cancelled"):
                _check_cancel(self.cancel)
                raise RuntimeError("release cancelled")
            if not found.get("ok"):
                raise _NoRender(str(found.get("error") or "FL Studio wrote no audio"))
            return read_audio(path)
        finally:
            path.unlink(missing_ok=True)

    def stems(self, name: str) -> list[dict[str, Any]]:
        """Every group on its own, as it goes into the master. Together they are the mix before it."""
        where = {bus: stem for stem, buses in STEMS.items() for bus in buses}
        if self.song.effects.get("bass"):
            # An effect on the whole group can't be taken apart.
            where = {bus: stem for bus, stem in where.items() if stem != "Bass" and bus != "music"} | {"bass": "Bass"}
        made = mixdown(self.song, build_kit(self.song, self.home / "kit"), keep=where, master=False)
        peak = max([float(np.abs(made.audio).max()), *(float(np.abs(audio).max()) for audio in made.buses.values())], default=0.0)
        gain = db(_STEM_PEAK_DB) / max(1e-6, peak)
        out = []
        for stem, audio in made.buses.items():
            _check_cancel(self.cancel)
            if float(np.abs(audio).max()) * gain < db(-60.0):
                continue
            path = master.write(self.folder / "stems" / f"{name} - {stem}.wav", np.clip(audio * gain, -1.0, 1.0))
            out.append({"path": str(path), "what": f"stem, {self.song.bpm:g} BPM from bar 1", "mixed_by": "fLMCP", "facts": {}, "wrong": []})
        return out


class _NoRender(Exception):
    """FL Studio could not render."""
