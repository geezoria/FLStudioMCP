"""Drum & bass track builder: ideas, reference analysis, sound design, project build, comparison.

Everything revolves around one JSON object, the track spec (`dnb/spec.py`):

    dnb_idea / dnb_analyze -> spec -> dnb_preview -> .wav -> changes -> dnb_preview ... -> dnb_build -> .flp

`dnb_compare` holds a preview or a render against a reference. A track lives in its own folder
with the project, the spec and the rendered sounds.
"""

from __future__ import annotations

import math
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from itertools import count
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import path_guard
from ..dnb import compose, shelf
from ..dnb.band import LEADS
from ..dnb.library import FACTORY
from ..dnb.shelf import default_folder, missing_packages
from ..dnb.spec import SPEC_DOC, load, merge
from ..dnb.theme import DROPS
from ..state_store import atomic_write_text
from ._meta import ToolRegistrar

GUIDE = (
    "Drum & bass tracks: `dnb_idea`, or `dnb_analyze` on a reference, gives a spec; `dnb_preview` mixes and measures it without FL; "
    "`dnb_build` makes the FL project; `dnb_compare` holds it against a reference; `dnb_sound` designs one sound; "
    "`dnb_release` makes the finished masters, instrumental and stems. "
    "To work on a track together, `dnb_jam` opens a page where the user listens, hums melodies and beats, brings a song and leaves notes; "
    "`dnb_listen` reads such recordings and songs, and `dnb_jam_change` changes the track or offers versions to pick from by ear.")

_GUIDE_HINT = "Call dnb_idea(guide=True) for the full spec format."
_IDEA_KEYS = ("style", "seed", "key", "bpm", "form", "second", "words", "reroll", "title", "sounds", "theme")
_STYLE_DOC = f"Style: {', '.join(compose.STYLES)}."
_FORM_DOC = "Form: " + "; ".join(f"'{name}' = {doc}" for name, doc in compose.FORMS.items()) + "."
_SECOND_DOC = "What the second drop of the full form does; without it the seed decides. " + "; ".join(f"'{name}' = {doc}" for name, doc in compose.SECONDS.items()) + "."
_SOUNDS_DOC = "Sounds: " + "; ".join(f"'{name}' = {doc}" for name, doc in compose.SOUND_SETS.items()) + "."
_THEME_DOC = (
    "What the track is built on, any of: {'key': 'E minor', 'melody': 'E5 - - G5 | A5 - . .', 'chords': 'Em C Am B', 'bass': 'E1 - . E1 | G1 - - -', "
    "'drums': {'kick': 'x.........x.....', 'snare': '....x.......x...'}}. A line has 1, 2, 4, 8 or 16 bars between '|', a bar 1, 2, 4, 8 or 16 equal tokens: "
    "a note, '-' holds it, '.' rests. `dnb_listen` writes a theme from a hummed melody, a beat, a song or a voice; only it can write the 'voice' a track sings. "
    f"'sound' plays the tune: {', '.join(LEADS)}. 'drop': " + "; ".join(f"'{name}' = {doc}" for name, doc in DROPS.items()) + ".")
_SPEC_DOC = "A track spec from `dnb_idea` or `dnb_analyze`, or your own."
_CHANGES_DOC = ("Edits merged into the spec first: objects merge, null removes, anything else replaces. Sections go by name: "
                "{'mix': {'growl': -2}, 'sections': {'Drop 1A': {'growl': 'a - b -'}}}.")
_TRACK_DOC = "Name of a track in the 'fLMCP DnB' folder, or the path of its spec."
_OUTPUT_DOC = "Folder for the track's own folder. Default: 'fLMCP DnB' in FL Studio's Projects folder."


def _output_folder(output_dir: str | None) -> Path:
    return path_guard.guard_path(output_dir or default_folder(), mode="write", purpose="output folder")


def _guard_audio(path: str, purpose: str) -> Path:
    guarded = path_guard.guard_path(path, purpose=purpose)
    if not guarded.is_file():
        raise ValueError(f"{purpose}: there is no file {guarded}")
    return guarded


def _guard_spec_files(spec: Mapping[str, Any]) -> None:
    """Check every audio file a spec, or a change to one, points at before anything reads it."""
    notes = spec.get("notes")
    _guard_theme_files(notes.get("theme") if isinstance(notes, Mapping) else None)
    sounds = spec.get("sounds")
    for name, sound in (sounds.items() if isinstance(sounds, Mapping) else ()):
        if isinstance(sound, Mapping):
            _guard_sound_files(name, sound)


def _guard_theme_files(theme: Any) -> None:
    growl = theme.get("growl") if isinstance(theme, Mapping) else None
    for part in growl if isinstance(growl, (list, tuple)) else (growl,):
        if isinstance(part, Mapping) and isinstance(part.get("file"), str):
            _guard_audio(part["file"], "theme.growl")
    voice = theme.get("voice") if isinstance(theme, Mapping) else None
    if isinstance(voice, Mapping) and isinstance(voice.get("file"), str):
        _guard_audio(voice["file"], "theme.voice")


def _guard_sound_files(name: str, sound: Mapping[str, Any]) -> None:
    like = sound.get("like")
    for key, file in (("sample", sound.get("sample")), ("like", like.get("file") if isinstance(like, Mapping) else like)):
        # `factory:` names a file of FL Studio's own library, which `dnb.library` keeps to that folder.
        if isinstance(file, str) and not (key == "sample" and file.startswith(FACTORY)):
            _guard_audio(file, f"sounds.{name}.{key}")
    layers = sound.get("layers")
    for i, layer in enumerate(layers if isinstance(layers, (list, tuple)) else ()):
        if isinstance(layer, Mapping):
            _guard_sound_files(f"{name}.layers[{i}]", {k: v for k, v in layer.items() if k != "layers"})


def _read_spec(spec_path: str) -> tuple[dict[str, Any], Path]:
    path = path_guard.guard_path(spec_path, purpose="track spec")
    try:
        return shelf.read(path), path
    except ValueError as exc:
        raise ValueError(f"spec_path: {exc}") from None


def _home(track: str, folder: str | None = None) -> Path:
    """The folder of a track, by its name or the path of its spec."""
    if Path(track).suffix.lower() == ".json" or Path(track).name != track:
        path = path_guard.guard_path(track, mode="write", purpose="track")
        path = path / f"{path.name}.json" if path.is_dir() else path
        shelf.read(path)
        if path.stem != path.parent.name:
            raise ValueError(f"{path.name} has no folder of its own yet; dnb_preview(spec_path=...) gives it one")
        return path.parent
    home = _output_folder(folder)
    names = [one["name"] for one in shelf.tracks(home)]
    found = next((name for name in names if name.lower() == track.strip().lower()), None)
    if not found:
        raise ValueError(f"there is no track {track!r} in {home}" + (f"; there are {', '.join(names[:20])}" if names else ""))
    return home / found


def _from_idea(idea: Mapping[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(idea) - set(_IDEA_KEYS))
    if unknown:
        raise ValueError(f"idea takes {', '.join(_IDEA_KEYS)}, not {unknown[0]!r}")
    return compose.idea(**idea)


def _load(spec: Any) -> Any:
    try:
        return load(spec)
    except ValueError as exc:
        raise ValueError(f"{exc}. {_GUIDE_HINT}") from None


def _track(spec: dict[str, Any] | None, spec_path: str | None, idea: dict[str, Any] | None, changes: dict[str, Any] | None,
           output_dir: str | None) -> tuple[dict[str, Any], Any, Path, Path | None]:
    """The checked spec, its song, the folder its own folder goes into, and the file it was read from."""
    if sum(x is not None for x in (spec, spec_path, idea)) != 1:
        raise ValueError("Give exactly one of spec, spec_path or idea")
    folder, saved = output_dir, None
    if spec_path is not None:
        spec, saved = _read_spec(spec_path)
        if output_dir is None and saved.parent.name == saved.stem:
            folder = str(saved.parent.parent)
    elif idea is not None:
        spec = _from_idea(idea)
    data = merge(spec or {}, changes)
    song = _load(data)
    _guard_spec_files(data)
    return data, song, _output_folder(folder), saved


def _check_timing(bpm: float | None, first_bar_s: float | None) -> None:
    if bpm is not None and (isinstance(bpm, bool) or not isinstance(bpm, (int, float)) or not math.isfinite(bpm) or not 60.0 <= bpm <= 240.0):
        raise ValueError(f"bpm must be a number 60..240, got {bpm!r}")
    if first_bar_s is not None and (isinstance(first_bar_s, bool) or not isinstance(first_bar_s, (int, float)) or not math.isfinite(first_bar_s) or first_bar_s < 0.0):
        raise ValueError(f"first_bar_s must be a non-negative number, got {first_bar_s!r}")


def _only(data: Mapping[str, Any], wanted: Sequence[str]) -> Any:
    """The song with just the sections whose name contains one of `wanted`."""
    names = [str(section.get("name") or "").strip() or f"Section {i}" for i, section in enumerate(data["sections"], 1)]
    cleaned: list[str] = []
    for text in wanted:
        trimmed = str(text).strip()
        if not trimmed or not any(trimmed.lower() in name.lower() for name in names):
            raise ValueError(f"sections: no section {text!r}; there are {', '.join(names)}")
        cleaned.append(trimmed)
    # An exact name means that section alone: "Drop 1A" is not "Drop 1A+".
    exact = {text.lower() for text in cleaned} & {name.lower() for name in names}
    parts = [text.lower() for text in cleaned if text.lower() not in exact]
    return _load({**data, "sections": [section for section, name in zip(data["sections"], names, strict=True)
                                       if name.lower() in exact or any(part in name.lower() for part in parts)]})


def _outline(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The names `changes` can refer to."""
    return {
        "sections": [f"{s.get('name')} ({s.get('bars')} bars)" for s in spec.get("sections") or ()],
        "patterns": {layer: list(patterns) for layer, patterns in (spec.get("patterns") or {}).items() if patterns},
    }


class _CancelFlag(threading.Event):
    """Lets a background job's cancel check stop `fl_render.render`, which polls an event."""

    def __init__(self, check: Callable[[], None]) -> None:
        super().__init__()
        self._check = check

    def is_set(self) -> bool:
        from ..job_manager import JobCancelledError

        try:
            self._check()
        except JobCancelledError:
            return True
        return False

    def raise_if_cancelled(self) -> None:
        self._check()

    def wait(self, timeout: float | None = None) -> bool:
        """`render` waits a fraction of a second between two looks at `is_set`."""
        time.sleep(timeout or 0.0)
        return self.is_set()


def _render(flp: Path, check: Callable[[], None]) -> dict[str, Any]:
    from .. import fl_render

    result = fl_render.render(flp, flp.with_suffix(".wav"), timeout_sec=900.0, analyze_loudness=True,
                              cancel_event=_CancelFlag(check))
    if result.get("ok") and isinstance(result.get("loudness"), dict):
        loud = result["loudness"]
        result["loudness"] = {k: round(loud[k], 1) for k in ("integrated_lufs", "lra_lu", "true_peak_dbtp") if loud.get(k) is not None}
    return result


def _free_path(path: Path) -> Path:
    numbered = (path.with_name(f"{path.stem} {n}{path.suffix}") for n in count(2))
    return path if not path.exists() else next(p for p in numbered if not p.exists())


def _build(data: dict[str, Any], song: Any, folder: Path, *, open_in_fl: bool = True, render: bool = False,
           check: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """Write the FL Studio project of a song, and render or open it."""
    from ..dnb import project as builder
    from . import project as project_tools
    from .project._helpers import _reopen_fn

    result = builder.build(song, folder, spec=data)
    flp = Path(result["flp_path"])
    project_tools._safe_record_disk_commit(str(flp), summary=f"Built DnB track {song.title!r}", source="dnb_build")
    check()
    if render:
        result["render"] = _render(flp, check)
        check()
    if open_in_fl:
        reopen = _reopen_fn(True)
        result["opened"] = reopen(str(flp)) if reopen else {"ok": False, "error": "FL Studio can't be opened from here"}
    return result


def build_in_fl(jam: Any) -> dict[str, Any]:
    """The track of a jam as an FL Studio project, opened in FL Studio."""
    data = jam.spec()
    _guard_spec_files(data)
    return _build(data, _load(data), _output_folder(str(jam.home.parent)))


def register(tools: ToolRegistrar) -> None:
    from . import dnb_jam

    @tools.read("Sketch DnB Track Idea")
    def dnb_idea(
        style: Annotated[str, Field(description=_STYLE_DOC)] = "jump_up",
        seed: Annotated[int, Field(description="Every seed is another track; the same arguments always give the same one.")] = 1,
        key: Annotated[str | None, Field(description="Key, e.g. 'F minor' or 'G major'; without either word it is minor. Default: the theme's key, else F minor.")] = None,
        bpm: Annotated[float, Field(description="Tempo, 60-240 BPM.")] = 174,
        form: Annotated[str, Field(description=_FORM_DOC)] = "full",
        words: Annotated[list[str] | None, Field(description="Let the bass say words instead of barking: vowels a e i o u with r w y, e.g. ['yo', 'wai', 'rao'].")] = None,
        reroll: Annotated[dict[str, int] | None, Field(description=f"New seeds for single parts, the rest stays: {{'growl': 2}}. Parts: {', '.join(compose.PARTS)}.")] = None,
        title: Annotated[str | None, Field(description="Track title; also names its folder.")] = None,
        sounds: Annotated[str, Field(description=_SOUNDS_DOC)] = "auto",
        theme: Annotated[dict[str, Any] | None, Field(description=_THEME_DOC)] = None,
        second: Annotated[str | None, Field(description=_SECOND_DOC)] = None,
        guide: Annotated[bool, Field(description="True adds the full spec format and the styles, to write or edit a spec by hand.")] = False,
    ) -> dict[str, Any]:
        """Write an original drum & bass track as a compact spec: drums, sub riffs, basses, chords, effects and arrangement. Instant, needs neither FL Studio nor audio.

        A drop is drums, a sub riff and one bass that answers it, with silence between the hits;
        pads, horn calls and voices play around it. Keep it that sparse when you edit one: every
        layer added to a drop takes punch away. To hear an idea, pass its arguments to
        `dnb_preview(idea={...})`, to get the project to `dnb_build(idea={...})`; the `spec` is
        only needed to change it by hand. Try several seeds and let the user pick by ear.
        """
        spec = compose.idea(style, seed=seed, key=key, bpm=bpm, form=form, words=words or (), reroll=reroll, title=title, sounds=sounds, theme=theme,
                            second=second)
        _guard_spec_files(spec)
        song = load(spec)
        out: dict[str, Any] = {"ok": True, "spec": spec, "bars": song.bars, "length_s": round(song.bars * song.bar_s, 1)}
        if guide:
            out["guide"] = SPEC_DOC
            out["styles"] = compose.STYLES
        return out

    @tools.write("Preview DnB Track Mix", destructive=True)
    def dnb_preview(
        spec: Annotated[dict[str, Any] | None, Field(description=_SPEC_DOC)] = None,
        spec_path: Annotated[str | None, Field(description="Path to a saved spec (`spec_path` of an earlier preview, build or analysis). `changes` are saved to it.")] = None,
        idea: Annotated[dict[str, Any] | None, Field(description="Arguments of `dnb_idea`, e.g. {'style': 'ragga', 'seed': 7}.")] = None,
        changes: Annotated[dict[str, Any] | None, Field(description=_CHANGES_DOC)] = None,
        sections: Annotated[list[str] | None, Field(description="Mix only these sections, by name or part of it: ['Drop 1']. Default: the whole track.")] = None,
        output_dir: Annotated[str | None, Field(description=_OUTPUT_DOC)] = None,
        background: Annotated[bool, Field(description="Return a `job_id` at once and work in the background (`fl_job_status`, `fl_job_result`).")] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Hear a track spec in seconds, without FL Studio and while it is open: mixes the song with the same sounds, notes, sidechain, effects and master as the project, and measures every section.

        Give exactly one of `spec`, `spec_path` or `idea`. Returns the WAV, loudness, and per
        section LUFS, crest, width, band levels against its mix and `gaps_db`, how far the mids
        fall between the hits (all dB; 16-25 in a released jump-up drop, 10-14 sounds crowded).
        `kick_lu` and `snare_lu` are how far the hits stand out (4-5 in released drops) and
        `before_snare_lu` how quiet it gets right before a snare (-8 or less, set by `breath_ms`).
        `remarks` name what stands out, `changes` fix it; no remarks means nothing measurable is
        wrong, not that it sounds good. Saves the spec: go on with its `spec_path` and `changes`,
        and `dnb_build(spec_path=...)` builds what you heard. `dnb_compare` takes a preview of
        the whole track as well. Levels come within about half a dB of FL Studio's own render.
        Needs the `[audio]` extra.
        """
        from .audio import _run_maybe_background

        data, song, target, source = _track(spec, spec_path, idea, changes, output_dir)
        part = _only(data, sections) if sections else None
        if missing := missing_packages():
            return {"ok": False, "error": missing}
        saved = shelf.place(data, target)
        if source != saved:
            # Never write over the spec of another track.
            saved = shelf.settle(data, target)
            song = _load(data)

        def work(_check_cancelled: Callable[[], None]) -> dict[str, Any]:
            from ..dnb.preview import preview
            from ..mcp_ux import make_media_entry

            heard = preview(song, target, part=part)
            atomic_write_text(saved, shelf.text_of(data))
            return {"ok": True, "spec_path": str(saved), **heard,
                    "_media": [make_media_entry("audio", Path(heard["wav_path"]), label=f"{song.title} preview")]}

        return _run_maybe_background(
            background=background, ctx=ctx, kind="dnb_preview", label=f"DnB preview: {song.title}",
            start_msg="Rendering sounds and mixing the track", done_msg="Preview ready",
            work_fn=work, conflict_paths=[str(saved.parent)])

    @tools.write("Build DnB Track Project", destructive=True)
    def dnb_build(
        spec: Annotated[dict[str, Any] | None, Field(description=_SPEC_DOC)] = None,
        spec_path: Annotated[str | None, Field(description="Path to a saved spec (`spec_path` of an earlier build, preview or analysis). Rebuilds that track in place.")] = None,
        idea: Annotated[dict[str, Any] | None, Field(description="Arguments of `dnb_idea`, e.g. {'style': 'ragga', 'seed': 7}.")] = None,
        changes: Annotated[dict[str, Any] | None, Field(description=_CHANGES_DOC)] = None,
        output_dir: Annotated[str | None, Field(description=_OUTPUT_DOC)] = None,
        open_in_fl: Annotated[bool, Field(description="Open the project in FL Studio, the running one if there is one. FL is left alone while it holds unsaved changes.")] = True,
        render: Annotated[bool, Field(description="Also render `<title>.wav` with FL Studio, for `dnb_compare`. FL must be closed for that; it takes about a minute.")] = False,
        background: Annotated[bool, Field(description="Return a `job_id` at once and work in the background (`fl_job_status`, `fl_job_result`).")] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Turn a track spec into a finished FL Studio project and open it: drums, sub, basses, pads, voices and effects as Sampler channels, named patterns, playlist, sidechain, filter sweeps, mixer with FL's own effects, sends and master.

        Give exactly one of `spec`, `spec_path` or `idea`. To adjust a built track, call it
        again with its `spec_path` and `changes`: only the sounds that changed are rendered
        again, and `changes={'title': '...'}` saves the result as a separate track. If you saved
        the project in FL meanwhile, your version is kept next to the new one (`kept_edit`).
        Uses no third-party plugins, and besides the engine's own synthesis only samples that
        came with FL Studio. Needs the `[audio]` extra.
        """
        from .audio import _run_maybe_background

        data, song, target, _ = _track(spec, spec_path, idea, changes, output_dir)
        if missing := missing_packages():
            return {"ok": False, "error": missing}

        def work(check_cancelled: Callable[[], None]) -> dict[str, Any]:
            return _build(data, song, target, open_in_fl=open_in_fl, render=render, check=check_cancelled) | _outline(data)

        return _run_maybe_background(
            background=background, ctx=ctx, kind="dnb_build", label=f"DnB track: {song.title}",
            start_msg="Rendering sounds and writing the FL project", done_msg="Track built",
            work_fn=work, conflict_paths=[str(shelf.place(data, target).parent)])

    @tools.write("Analyze DnB Reference Track")
    def dnb_analyze(
        path: Annotated[str, Field(description="Audio file of a finished drum & bass track (WAV, FLAC, MP3, OGG).")],
        bpm: Annotated[float | None, Field(description="Tempo if you know it; otherwise it is measured.")] = None,
        first_bar_s: Annotated[float | None, Field(description="Seconds where bar 1 starts, if the measured `first_bar_s` is wrong.")] = None,
        key: Annotated[str | None, Field(description="Key, e.g. 'F minor', if the heard one is wrong.")] = None,
        title: Annotated[str | None, Field(description="Title of the study. Default: file name + ' study'.")] = None,
        stems: Annotated[dict[str, str] | None, Field(description="Separated stems of the same file, from its first second: {'growl': 'other.wav', 'vocal': 'vocals.wav'}, either or both.")] = None,
        output_dir: Annotated[str | None, Field(description="Folder for the study. Default: 'fLMCP DnB' in FL Studio's Projects folder.")] = None,
    ) -> dict[str, Any]:
        """Listen to a finished drum & bass track and write it down as a spec you can build: tempo, key, sections, drum patterns, sub line, when the growl speaks, chords and levels.

        Saves the spec and returns its `spec_path` for `dnb_build`, plus `facts` with the
        loudness and band levels of every section (dB). Tempo, form, drums, sub line and levels
        are measured; growl words, chords and the sounds are the closest match of the synth
        engine. The study holds no audio of the track. Takes 10-30 s. Needs the `[audio]` extra.

        With `stems` the growls and shouts land on the reference's own rhythm and move the way
        its voices do, which comes much closer. FL Studio makes them (audio clip menu > Extract
        stems from sample; Instruments is the growl, Vocals the shouts), and so does
        `audio_separate_stems` with Demucs. Keep those files: the sounds of the study listen to
        them whenever it is built.
        """
        _check_timing(bpm, first_bar_s)
        source = _guard_audio(path, "reference track")
        parts = {layer: _guard_audio(file, f"stems.{layer}") for layer, file in (stems or {}).items()}
        folder = _output_folder(output_dir)
        if missing := missing_packages():
            return {"ok": False, "error": missing}
        from ..dnb import reference

        heard = reference.analyze(source, bpm=bpm, first_bar_s=first_bar_s, key=key, title=title, stems=parts)
        saved = shelf.settle(heard["spec"], folder)
        saved.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(saved, shelf.text_of(heard["spec"]))
        return {"ok": True, "spec_path": str(saved), **heard}

    @tools.read("Compare DnB Track with Reference")
    def dnb_compare(
        spec_path: Annotated[str | None, Field(description="Spec of the built track. Its WAV and the reference it was analyzed from are then found on their own.")] = None,
        render_path: Annotated[str | None, Field(description="WAV of your track. Default: the newer one of the render (`dnb_build(render=True)`) and the preview (`dnb_preview`) next to `spec_path`.")] = None,
        reference_path: Annotated[str | None, Field(description="The track to compare with. Default: the one the spec was analyzed from.")] = None,
        bpm: Annotated[float | None, Field(description="Tempo of the reference, if it is measured wrong.")] = None,
        first_bar_s: Annotated[float | None, Field(description="Seconds where bar 1 of the reference starts, if it is found wrong.")] = None,
    ) -> dict[str, Any]:
        """Hold a render of your drum & bass track against a reference, section by section and band by band, and say what to change.

        `diff_db` values are yours minus the reference (dB); a negative `gaps` means your mix has
        less silence between the hits, a negative `snare` that yours hit softer. `changes` can go straight into
        `dnb_build(spec_path=..., changes=..., render=True)`. Tracks with the same form are
        compared bar by bar, others by kind of section (drop with drop). Needs the `[audio]` extra.
        """
        _check_timing(bpm, first_bar_s)
        spec: dict[str, Any] | None = None
        notes: Mapping[str, Any] = {}
        if spec_path:
            spec, saved = _read_spec(spec_path)
            _load(spec)
            notes = spec.get("notes") if isinstance(spec.get("notes"), Mapping) else {}
            if not render_path:
                made = [p for p in (saved.with_suffix(".wav"), saved.with_name(f"{saved.stem} preview.wav")) if p.is_file()]
                render_path = str(max(made, key=lambda p: p.stat().st_mtime) if made else saved.with_suffix(".wav"))
            if not reference_path and notes.get("reference"):
                reference_path = str(notes["reference"])
                first_bar_s = notes.get("first_bar_s") if first_bar_s is None else first_bar_s
                bpm = spec.get("bpm") if bpm is None else bpm
        if not render_path or not reference_path:
            raise ValueError("Give render_path and reference_path, or the spec_path of a track that has them")
        if spec_path and not path_guard.guard_path(render_path, purpose="render").is_file():
            raise ValueError(f"There is no render {render_path} yet. Call dnb_preview(spec_path=...), or close FL Studio and call "
                             "dnb_build(spec_path=..., render=True)")
        ours = _guard_audio(render_path, "render")
        theirs = _guard_audio(reference_path, "reference track")
        if missing := missing_packages():
            return {"ok": False, "error": missing}
        from ..dnb.compare import compare

        return {"ok": True, "render_path": str(ours), "reference_path": str(theirs),
                **compare(ours, theirs, spec=spec, bpm=bpm, first_bar_s=first_bar_s)}

    @tools.write("Design DnB Sound")
    def dnb_sound(
        sound: Annotated[dict[str, Any] | None, Field(description="One entry of a spec's `sounds`, e.g. {'voice': 'growl', 'say': 'yao', 'note': 'F1'}. Leave it out to list all voices and their parameters.")] = None,
        name: Annotated[str, Field(description="Name of the sound and its file: a-z, 0-9 and _.")] = "sound",
        length_sec: Annotated[float, Field(description="How long the note is held, 0.05-30 s.", ge=0.05, le=30)] = 0.5,
        record_sec: Annotated[float | None, Field(description="Record the microphone for 0.3-10 s and let a growl copy how your voice moves. Three beeps tell when to start.", ge=0.3, le=10)] = None,
        device: Annotated[int | None, Field(description="Microphone index from `voice_list_devices`. Default: the system's.")] = None,
        output_dir: Annotated[str | None, Field(description="Folder for the WAV. Default: 'fLMCP DnB/Sounds' in FL Studio's Projects folder.")] = None,
    ) -> dict[str, Any]:
        """Make one drum & bass sound and hear it: kicks, snares, tops, sub, barking and talking basses, foghorns, shouts, pads, risers, impacts.

        Growls talk: `say` is any word of a e i o u r w y, and `like` copies the movement of a
        recording ({'file': ..., 'start_s': ..., 'length_s': ...}); with `record_sec` you just
        say it into the microphone. Returns the WAV and the `sound` to put under a name into a
        spec's `sounds`. Without `sound` it returns the reference of all voices. Needs the
        `[audio]` extra.
        """
        if missing := missing_packages(mic=record_sec is not None):
            return {"ok": False, "error": missing}
        if sound is None and record_sec is None:
            from ..dnb import samples, voices

            return {"ok": True, "voices": voices.describe(), "samples": samples.describe()}
        from ..dnb.kit import render_sound
        from ..dnb.spec import read_sound

        made = {"voice": "growl", **(sound or {})} if record_sec is not None else dict(sound or {})
        if record_sec is not None and made["voice"] != "growl":
            raise ValueError(f"record_sec shapes a growl, not {made['voice']!r}")
        read_sound(name, made)
        _guard_sound_files(name, made)
        folder = _output_folder(output_dir or str(default_folder() / "Sounds"))
        path = folder / f"{name}.wav"
        if record_sec is not None:
            from ..voice_to_midi import record_wav

            folder.mkdir(parents=True, exist_ok=True)
            taken = record_wav(record_sec, samplerate=44100, device=device)
            made.pop("say", None)
            made["like"] = {"file": str(shutil.move(str(taken), str(_free_path(folder / f"{name} voice.wav"))))}
        render_sound(name, made, path, length_s=length_sec)
        from ..mcp_ux import make_media_entry

        return {"ok": True, "wav_path": str(path), "sound": made, "_media": [make_media_entry("audio", path, label=name)]}

    @tools.write("Release DnB Track", destructive=True)
    def dnb_release(
        track: Annotated[str, Field(description=_TRACK_DOC)],
        artist: Annotated[str, Field(description="Artist name for the tags of the files.", max_length=80)] = "",
        stems: Annotated[bool, Field(description="Also write drums, bass, music, vocals and effects as separate files.")] = True,
        mix: Annotated[str | None, Field(description="A WAV you exported from FL Studio yourself, to master that instead.")] = None,
        use_fl: Annotated[bool | None, Field(description="False: mix without FL Studio. True: fail if FL can't render. Default: FL if it is closed.")] = None,
        background: Annotated[bool, Field(description="Return a `job_id` at once and work in the background (`fl_job_status`, `fl_job_result`).")] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Finish a drum & bass track: a loud master for clubs, a less pressed one for streaming, an MP3, an instrumental if it has voices, and stems, all checked.

        Writes them to the track's `release` folder. The masters keep their true peaks under
        -1 dBTP (club) and -2 dBTP (streaming). `facts` are measured on the finished files;
        `wrong` lists what would get a file sent back, and is empty when it can go out. A project
        you changed in FL is rendered as it is, then without instrumental and stems. Takes about
        three minutes with FL Studio, two without. Needs the `[audio]` extra.
        """
        from .audio import _run_maybe_background

        home = _home(track)
        given = _guard_audio(mix, "mix") if mix else None
        data = shelf.read(home / f"{home.name}.json")
        _load(data)
        _guard_spec_files(data)
        if missing := missing_packages():
            return {"ok": False, "error": missing}

        def work(check_cancelled: Callable[[], None]) -> dict[str, Any]:
            from ..dnb.jam import Jam
            from ..dnb.release import release
            from ..mcp_ux import make_media_entry

            how = {"mix": given, "stems": stems, "artist": artist, "use_fl": use_fl, "cancel": _CancelFlag(check_cancelled)}
            jam = Jam(home)
            # The page of a jam shows the files too.
            made = jam.release(**how) if jam.file.is_file() else release(data, home, **how)
            made = {name: made[name] for name in ("folder", "files", "note") if made.get(name)}
            return {"ok": True, **made, "_media": [make_media_entry("audio", Path(made["files"][0]["path"]), label=home.name)]}

        return _run_maybe_background(
            background=background, ctx=ctx, kind="dnb_release", label=f"DnB release: {home.name}",
            start_msg="Mixing and mastering", done_msg="Release ready", work_fn=work, conflict_paths=[str(home)])

    dnb_jam.register(tools)
