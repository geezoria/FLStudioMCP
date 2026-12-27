"""The agent's side of a jam (`dnb/jam.py`): hear what the person hums or brings along, see what they did, change the track or offer choices."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from ..dnb import edit, shelf, tones
from ..dnb import theme as themes
from ..dnb.shelf import missing_packages
from ._meta import ToolRegistrar
from .dnb import (
    _CHANGES_DOC,
    _IDEA_KEYS,
    _OUTPUT_DOC,
    _TRACK_DOC,
    _from_idea,
    _guard_audio,
    _guard_spec_files,
    _guard_theme_files,
    _home,
    _load,
    _output_folder,
)

_MOVES = ("changes", "theme", "rewrite", "take", "tone")
_WAIT_S = 50.0
_COMPARE_S = 45.0  # Most clients give up on a tool after a minute.
_SHOWN = 12
_TONE_DOC = (
    "Sounds turned by ear, by layer or by drum ('kick', 'snare', 'hats'): {'growl': {'bright': -0.5}, 'snare': {'length': 0.3}}. 0.3 is a bit, 1 is from the usual "
    f"to the far end. What they play stays. Axes, less / more: {', '.join(f'{axis} {less} / {more}' for axis, (less, more) in tones.AXES.items())}; not every sound has each.")
_TASTE_DOC = (
    "What you learned about the user's taste in all tracks, or have to unlearn: {'say': 'loves ragga shouts, hates risers'} keeps it in words, "
    "{'forget': 'growl.bright'} takes back something learned from the picks, a number one of the notes, 'all' everything learned, {'on': false} stops learning.")
_NUMBERS = ("lufs", "crest_db", "gaps_db", "snare_lu", "before_snare_lu")


def _jam(track: str, folder: str | None = None) -> Any:
    from ..dnb.jam import Jam

    return Jam(_home(track, folder))


def _who(ctx: Context | None) -> str | None:
    """The name of the connected AI client, as the page can show it: 'Claude Code', 'Codex', 'Cursor'."""
    params = ctx.session.client_params if ctx else None
    if not params or not params.client_info:
        return None
    name = params.client_info.title or params.client_info.name.split("-")[0]
    return name[:1].upper() + name[1:40] if name and name != "mcp" else None


def _short(theme: Mapping[str, Any]) -> dict[str, Any]:
    """A theme without the timing of a voice, which is long; a take of a jam is used by its id."""
    voice = theme.get("voice")
    if not voice:
        return dict(theme)
    counts = {"lines": len(voice.get("lines", ())), "shout": bool(voice.get("shout")), "chops": len(voice.get("chops", ()))}
    return {**theme, "voice": {"file": voice["file"], "bars": voice["bars"], **counts}}


def _listen_to_song(path: Path, vocals: Path | None, correct: Mapping[str, Any] | None, first_bar: int | None, bars: int | None,
                    bpm: float, jam: Any, split: bool) -> dict[str, Any]:
    from ..dnb import song

    parts, one = {"vocals": vocals} if vocals else None, None
    if jam:
        one = next((one for one in jam.state()["songs"] if one["is"] == "ready" and (jam.home / one["file"]).resolve() == path.resolve()), None)
        if vocals or not one:
            song.hear(path, parts)  # Nothing is added that can't be read.
            one = jam.read_song((one or jam.add_song(path, by="agent"))["id"], vocals)
        if correct:
            one = jam.correct_song(one["id"], correct)
    sheet = jam.sheet(one["id"]) if one else song.read(path, parts, correct)
    room = song.sizes(sheet, bpm)
    best = song.highlights(sheet, 8 if 8 in room else room[-1])
    first, size = (best[0]["bar"] if first_bar is None else first_bar - 1), bars or best[0]["bars"]
    part = song.part(sheet, first, size, bpm=bpm)
    out = {"ok": True, "kind": "song", **{name: sheet[name] for name in ("bpm", "beats", "key", "key_sure", "bars") if name in sheet},
           "best": [{"first_bar": found["bar"] + 1, "bars": found["bars"], "times": found["times"]} for found in best], "bars_choices": room,
           "part": {"first_bar": first + 1, "bars": size, "start_s": part["heard"]["start_s"]}, "theme": themes.of_take(part)}
    if one:
        taken = jam.song_part(one["id"], first, size, by="agent")
        out |= {"song": one["id"], "take": taken["id"], "theme": _short(jam.theme(taken))}
        if split and not (one.get("parts") or {}).get("voice"):
            out["voice"] = _split(jam, one["id"])
    return out


def _split(jam: Any, song: str) -> dict[str, Any]:
    from ..dnb.unmix import NotInstalled

    try:
        jam.split_song(song, wait=False)
    except NotInstalled as exc:
        return {"is": "failed", "why": str(exc), "hint": "The user installs it with one click at the song on the page (about 3 GB). Or pass the voice as `vocals`."}
    return {"is": "working", "hint": "`dnb_jam` shows in `songs` when it is ready; listen to the song again then, and the take has the voice."}


def _hold_against(jam: Any, path: Path) -> None:
    """Compare with this track, unless that is done already for the version as it is; waits as long as a tool may."""
    state = jam.state()
    one = state.get("reference")
    if not one or (jam.home / one["file"]).resolve() != path.resolve():
        jam.set_reference(path, by="agent", wait=False)
    elif one["is"] == "failed" or (one["is"] == "ready" and one["version"] != state["at"]):
        jam.compare(wait=False)
    until = time.monotonic() + _COMPARE_S
    while (state := jam.state())["reference"] and state["reference"]["is"] == "working" and time.monotonic() < until:
        jam.wait(state["rev"], max(0.0, until - time.monotonic()))


def _beside(jam: Any, state: Mapping[str, Any]) -> dict[str, Any]:
    if not (one := state.get("reference")):
        return {}
    out: dict[str, Any] = {"name": one["name"], "is": one["is"], **{name: one[name] for name in ("stage" if one["is"] == "working" else "why",) if one.get(name)}}
    if "track" in one:
        out |= {"bpm": one["track"]["bpm"], "lufs": one["track"]["lufs"]}
    if "advice" in one:
        taken = jam.taken(state)
        out |= {"your_lufs": one["lufs"], "differences": [
            {"n": i, "do": item["do"], "why": item["why"], **({"done": True} if i in taken else {} if item["can"] else {"by_hand": True})}
            for i, item in enumerate(one["advice"])]}
        if one["is"] == "ready" and one["version"] != state["at"]:
            out["note"] = f"this is about version {one['version']}; give `reference` again to hold version {state['at']} against it"
    elif one["is"] == "working":
        out["note"] = "call this again in half a minute"
    return {"reference": out}


def _seen(jam: Any, state: Mapping[str, Any], news: Mapping[str, Any]) -> dict[str, Any]:
    """The session in the few words an agent needs."""
    spec = jam.spec(state["at"])

    def names(offer: Mapping[str, Any]) -> dict[str, Any]:
        return {"offer": offer["id"], "sections": offer["sections"], "options": offer["options"]}

    def take(one: Mapping[str, Any]) -> dict[str, Any]:
        heard = one["take"]
        try:
            theme = _short(jam.theme(one))
        except ValueError:
            theme = None
        return {"take": one["id"], "name": one["name"], "by": one["by"], "kind": heard["kind"], "bars": heard["bars"], "theme": theme}

    out = {
        "track": jam.home.name, "spec_path": str(jam.track), "version": state["at"], "key": spec.get("key"), "bpm": spec.get("bpm"),
        "made_from": edit.arguments(spec),
        "sections": [f"{s.get('name')} ({s.get('bars')} bars)" for s in spec["sections"]],
        "news": {
            "notes": [{name: note[name] for name in ("id", "text", "layer", "sections", "version", "to") if note.get(name)} for note in news["notes"]],
            "changes": [one["what"] for one in news["changes"]][-_SHOWN:],
            "takes": [one["id"] for one in news["takes"]],
            "picks": [{**names(one), "picked": one["options"][one["picked"]] if one["picked"] >= 0 else None} for one in news["picks"]],
        },
        "takes": [take(one) for one in state["takes"][-_SHOWN:]],
        "songs": [{"song": one["id"], **{name: one[name] for name in ("name", "is", "why", "key", "bpm", "beats", "bars", "file") if name in one},
                   **({"voice": {name: found for name in ("is", "stage", "why") if (found := one["parts"].get(name))}} if one.get("parts") else {})}
                  for one in state["songs"][-_SHOWN:]],
        **_beside(jam, state),
        **_liked(jam),
        "open_offers": [names(one) for one in state["offers"] if one["by"] == "agent" and one["picked"] is None][-3:],
    }
    if state.get("broken"):
        out["broken"] = f"the track's file was edited and can't be read, so the last good version counts: {state['broken']}"
    return out


def _liked(jam: Any) -> dict[str, Any]:
    told = jam.taste.told()
    if not told["on"]:
        return {"taste": "The user switched it off"}
    return {"taste": {name: found for name, found in told.items() if name in ("leans", "said") and found}} if told["leans"] or told["said"] else {}


def _ear(touched: Sequence[str], sections: Sequence[str] | None) -> list[str]:
    """Where to listen to a change: in the first drop it reaches, or else the first section."""
    reached = [name for name in touched if not sections or name in sections] or list(sections or ())
    return [name for name in reached if name.lower().startswith("drop")][:1] or reached[:1]


def _heard(jam: Any, sections: Sequence[str], spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    # read_audio still validates the entire file. This reply uses only section meters.
    found = jam.measure(sections, spec, include_loudness=False)
    out = {"sections": [{"name": row["name"], **{name: row[name] for name in _NUMBERS if name in row}} for row in found["sections"]], "remarks": found["remarks"]}
    if found["changes"]:
        out["suggested_changes"] = found["changes"]
    return out


def _check(moves: Mapping[str, Any]) -> None:
    if not isinstance(moves, Mapping):
        raise ValueError("each option must be an object")
    if unknown := sorted(set(moves) - {"name", *_MOVES}):
        raise ValueError(f"an option has a name and any of {', '.join(_MOVES)}, not {unknown[0]!r}")
    changes = moves.get("changes")
    if changes is not None and not isinstance(changes, Mapping):
        raise ValueError("changes must be an object")
    rewrite = moves.get("rewrite")
    if rewrite is not None and not isinstance(rewrite, Mapping):
        raise ValueError("rewrite must be an object")
    rewrite = rewrite or {}
    if unknown := sorted(set(rewrite) - set(_IDEA_KEYS)):
        raise ValueError(f"rewrite takes {', '.join(_IDEA_KEYS)}, not {unknown[0]!r}")
    _guard_spec_files(changes or {})
    _guard_theme_files(moves.get("theme"))
    _guard_theme_files(rewrite.get("theme"))
    tone = moves.get("tone")
    if tone is not None and (not isinstance(tone, Mapping) or not all(isinstance(steps, Mapping) for steps in tone.values())):
        raise ValueError("tone takes axes for each layer or drum: {'growl': {'bright': -0.5}}")


def register(tools: ToolRegistrar) -> None:

    @tools.write("Listen to Hummed Melody, Beat or Song")
    def dnb_listen(
        audio_path: Annotated[str, Field(description="Recording or song (WAV, FLAC, MP3, OGG).")],
        kind: Annotated[Literal["melody", "bass", "drums", "growl", "voice", "song"], Field(description=(
            "What it is: a hummed, sung or played 'melody' or 'bass' line, 'drums' made with the mouth or tapped, 'growl' noises for the bass to copy, "
            "a 'voice' that sings, raps or shouts and is to be heard in the track itself, or a finished 'song' with everything in it."))] = "melody",
        track: Annotated[str | None, Field(description=f"Keep it in the jam of this track, in its key and tempo, where the user can see, hear and correct it. {_TRACK_DOC}")] = None,
        bpm: Annotated[float, Field(description="Tempo of the DnB track it is for; `track` has its own.", ge=60, le=240)] = 174,
        key: Annotated[str | None, Field(description="Key to move a melody or bass into, e.g. 'E minor'. Default: the one it was sung in, or the track's.")] = None,
        start_s: Annotated[float, Field(description="Recordings: where to start, in seconds.", ge=0)] = 0.0,
        length_s: Annotated[float | None, Field(description="Recordings: how much of it, in seconds. Default: all, 90 at most.", gt=0)] = None,
        first_bar: Annotated[int | None, Field(description="Songs: first bar to take, counted from 1. Default: the strongest part.", ge=1)] = None,
        bars: Annotated[int | None, Field(description="Songs: how many bars to take, one of `bars_choices`. Default 8.", ge=1)] = None,
        vocals: Annotated[str | None, Field(description="Songs: the separated voice of the same file (`audio_separate_stems`); makes the melody much more certain, and the track can sing it.")] = None,
        correct: Annotated[dict[str, int | str | None] | None, Field(description=(
            "Songs: what was heard wrong, any of {'key': 'D minor'}, {'beats': 3} or 4 in a bar, {'tempo': 1} twice as fast or -1 half as fast, "
            "{'shift': 1} the first beat of each bar comes one beat later. `track` keeps it."))] = None,
        split_voice: Annotated[bool, Field(description="Songs with `track`: take the voice out of the song so that the track can sing it. Goes on for about 2 min after the answer.")] = False,
    ) -> dict[str, Any]:
        """Turn humming, a mouth beat, a voice or somebody's song into the `theme` a drum & bass track is written from.

        Pass the `theme` to `dnb_idea(theme=...)`, or to `dnb_jam_change`, which also takes the
        `take` id you get with `track`. Without a metronome the tempo is worked out from the
        recording and mapped to the track's 16ths. A song gives tempo, key, chords and tune, the
        `best` parts to build on (bars count from 1, `times` is how often a part comes back) and
        the theme of one part; asking for another part of it is instant. Expect a few wrong
        notes: let the user hear it before building on it. To record from the microphone the
        user opens the page of `dnb_jam`. A voice is pinned to the beat and becomes a hook for
        the quiet parts, a shout before the drop and chops in it; the track takes its key.
        Songs may be in 4/4 or 3/4 (`beats`), and each of their bars fills whole bars of the
        track. Takes 1-3 s, a song 10-30 s; the first song also gets two small models (20 MB).
        Needs the `[audio]` extra.
        """
        path = _guard_audio(audio_path, "audio")
        voice = _guard_audio(vocals, "vocals") if vocals else None
        jam = _jam(track) if track else None
        if missing := missing_packages():
            return {"ok": False, "error": missing}
        if jam:
            bpm = float(jam.spec().get("bpm", bpm))
        if kind == "song":
            return _listen_to_song(path, voice, correct, first_bar, bars, bpm, jam, split_voice)
        from ..dnb import take

        out: dict[str, Any] = {"ok": True, "kind": kind}
        if jam:
            one = jam.hear(path, kind, start_s=start_s, length_s=length_s, by="agent")
            heard, out["take"] = one["take"], one["id"]
        else:
            heard = take.hear(path, kind, bpm=bpm, key=key, start_s=start_s, length_s=length_s)
        sure = [item["sure"] for item in (*heard.get("notes", ()), *heard.get("hits", ()))]
        theme = themes.of_take(heard, path)
        facts = {f"sung_{name}" if name == "key" else name: value for name, value in heard["heard"].items()}
        return {**out, "bars": heard["bars"], **facts, **({"sure": round(sum(sure) / len(sure), 2)} if sure else {}),
                "theme": _short(theme) if jam else theme}

    @tools.write("Open DnB Jam")
    def dnb_jam(
        track: Annotated[str | None, Field(description=f"{_TRACK_DOC} Without it you get the list of tracks.")] = None,
        idea: Annotated[dict[str, Any] | None, Field(description="Start a new track instead: arguments of `dnb_idea`, e.g. {'style': 'roller', 'form': 'short', 'theme': {...}}.")] = None,
        wait_s: Annotated[float, Field(description="Wait up to this long (0-50 s) for the user's next note or choice. The page shows that you are listening.", ge=0, le=_WAIT_S)] = 0,
        open_page: Annotated[bool, Field(description="Open the page in the user's browser. Do it when a session starts, not every time.")] = False,
        reference: Annotated[str | None, Field(description=(
            "A finished track to hold this one against (WAV, FLAC, MP3, OGG). The user then hears the same moment of both in turns, equally loud, and `reference` "
            "lists what differs and how to come closer. Takes about half a minute. Give it again after changes to compare the new version."))] = None,
        show_spec: Annotated[bool, Field(description="Add the whole track spec, to edit it by hand.")] = False,
        output_dir: Annotated[str | None, Field(description=_OUTPUT_DOC)] = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Make a drum & bass track together with the user, part by part: they work on a page in the browser, you with these tools, both on the same track.

        On the `page` the user hears every section in a loop, turns layers up, down and off,
        hums melodies, beats and growls or sings into the microphone, brings a song along, picks between
        takes and writes notes on a part. Here you get what is new since you last looked:
        `news.notes` are requests, often about one layer in some sections; `takes` hold what was
        hummed, as a `theme`. Answer every note through `dnb_jam_change`: make the change, or put
        two or three options on the page when taste decides. The user's ear is the judge.
        `made_from` are the `dnb_idea` arguments behind the track. `taste` is what the user's picks in
        all tracks lean to and what they said they like: start from it, but keep offering
        something else too. While the user works on the
        page, call this again with `wait_s=50` until they are done.
        """
        folder = _output_folder(output_dir)
        finished = _guard_audio(reference, "reference") if reference else None
        if finished and idea is None and not track:
            raise ValueError("reference needs the track to hold against it")
        jam, to_taste = None, ""
        if idea is not None:
            if track:
                raise ValueError("Give track or idea, not both")
            from ..dnb.jam import Jam

            _guard_theme_files(idea.get("theme"))
            spec = _from_idea(idea)
            _guard_spec_files(spec)
            _load(spec)
            jam = Jam.begin(spec, folder, by="agent")
            to_taste = jam.to_taste(by="agent") if missing_packages() is None else ""
        elif track:
            jam = _jam(track, output_dir)
            folder = jam.home.parent
        out: dict[str, Any] = {"ok": True, **({"turned_to_taste": f"{to_taste} (`go='undo'` in `dnb_jam_change` takes it back)"} if to_taste else {})}
        if missing := missing_packages():
            out["page_error"] = missing
        else:
            import webbrowser

            from ..dnb import jam_server

            out["page"] = jam_server.link(jam_server.page(folder), jam.home.name if jam else None)
            if open_page:
                webbrowser.open(out["page"])
        if not jam:
            return {**out, "folder": str(folder), "tracks": [{name: one[name] for name in ("name", "key", "bpm")} for one in shelf.tracks(folder)]}
        if finished and not missing:
            _hold_against(jam, finished)
        news = jam.news(seconds=wait_s, name=_who(ctx))
        state = jam.state()
        return out | _seen(jam, state, news) | ({"spec": jam.spec(state["at"])} if show_spec else {})

    @tools.write("Change DnB Track in Jam")
    def dnb_jam_change(
        track: Annotated[str, Field(description=_TRACK_DOC)],
        changes: Annotated[dict[str, Any] | None, Field(description=_CHANGES_DOC)] = None,
        theme: Annotated[dict[str, Any] | None, Field(description=(
            "Write the track from this melody, chords, bass line, beat, growl or voice, the way `dnb_idea(theme=...)` does; with `sections` it only plays there."))] = None,
        rewrite: Annotated[dict[str, Any] | None, Field(description=(
            "Write it again with other `dnb_idea` arguments: {'reroll': {'growl': 4}}, {'key': 'G minor'}, {'second': 'half time'}, {'theme': {'drop': 'answer'}}. "
            "Only what this makes different is replaced, hand edits elsewhere stay. Honours `sections` and `layers`."))] = None,
        tone: Annotated[dict[str, dict[str, float]] | None, Field(description=f"{_TONE_DOC} Honours `sections`.")] = None,
        take: Annotated[str | None, Field(description="Write the track from something hummed or a part of a song, by its id ('t3'); with `sections` it only plays there.")] = None,
        options: Annotated[list[dict[str, Any]] | None, Field(description=(
            "Change nothing yet and let the user choose by ear between up to 6 versions, each a name and any of the five moves above: "
            "[{'name': 'darker', 'rewrite': {'reroll': {'growl': 5}}}, {'name': 'smoother', 'tone': {'growl': {'rough': -0.5}}}]."), max_length=6)] = None,
        like_reference: Annotated[list[int] | None, Field(description="Take over these `differences` from the finished track `dnb_jam` compared it with, by their `n`; not those `by_hand`.")] = None,
        go: Annotated[str | int | None, Field(description="'undo', 'redo' or the number of a version to go back to.")] = None,
        sections: Annotated[list[str] | None, Field(description=(
            "Only these sections, by name: 'Drop 1A', or 'Drop 1' for all that start with it. Default: the whole track. "
            "`mix` in `changes` then turns the layers up or down by that many dB there."))] = None,
        layers: Annotated[list[str] | None, Field(description="Only these layers of a rewrite: drums, sub, growl, vocal, music, lead, fx.")] = None,
        what: Annotated[str | None, Field(description="The change in a few words for the track's history, or the question the options answer: 'snare 2 dB up', 'Which bass?'.")] = None,
        say: Annotated[str | None, Field(description="A short message to the user on the page, in their language.")] = None,
        answers: Annotated[int | None, Field(description="Id of the note `say` answers.")] = None,
        taste: Annotated[dict[str, Any] | None, Field(description=_TASTE_DOC)] = None,
    ) -> dict[str, Any]:
        """Change a track of a jam, or offer the user versions to choose from. The page shows it at once, and every change can be undone there.

        One call does one thing: a change (any of `changes`, `theme`, `rewrite`, `tone` and `take`,
        which then become one version), `options`, `like_reference` or `go`; `say` and `taste` can go
        with each or alone. Returns the
        sections that `changed` and measures one of them, `before` and `now`: loudness, crest,
        `gaps_db`, how far the mids fall between the hits (dB; 16-25 sounds like a finished drop,
        under 15 crowded), `snare_lu`, how far the snares stand out (4-5 in released drops), and
        `before_snare_lu`, how quiet it gets right before them (-8 or less). Keep drops sparse:
        drums, sub and one bass, silence between the hits.
        """
        jam = _jam(track)
        moves = {name: value for name, value in zip(_MOVES, (changes, theme, rewrite, take, tone), strict=True) if value}
        asked = sum(x is not None for x in (moves or None, options, like_reference, go))
        if not asked and say is None and not taste:
            raise ValueError("Give a change, options, like_reference, go, say or taste")
        if asked > 1:
            raise ValueError("Give a change, options, like_reference or go, one at a time")
        before = jam.spec()
        sections = [edit.names(before)[i] for i in edit.pick(before, sections)] if sections else None
        for one in (moves, *(options or ())):
            _check(one)
        out: dict[str, Any] = {"ok": True, "track": jam.home.name}
        if moves:
            jam.move(moves, what or _named(moves, sections), sections, layers)
        elif options is not None:
            offer = jam.offer(options, sections=sections, layers=layers, layer=layers[0] if layers and len(layers) == 1 else None, text=what)
            out["offer"] = offer["id"]
        elif like_reference is not None:
            jam.follow(like_reference, by="agent")
        elif go is not None:
            jam.go(go)
        if taste:
            jam.taste.correct(taste, by="agent")
            out["taste"] = jam.taste.told()
        if say:
            out["note"] = jam.say(say, by="agent", to=answers)["id"]
        now = jam.spec()
        _load(now)
        out["version"] = jam.state()["at"]
        if moves or like_reference is not None or go is not None:
            out["changed"] = edit.differing(before, now)
            if moves and now == before:
                return {**out, "ok": False, "error": "this changes nothing: the track is that way already, or nothing of it plays in these sections"}
        if missing_packages():
            return out
        # Whatever is measured here is mixed already when the user presses play.
        if options is not None:
            made = [jam.option(offer["id"], i) for i in range(len(options))]
            where = _ear([name for spec in made for name in edit.differing(now, spec)], sections)
            out["measured"] = {"now": _heard(jam, where), **{name: _heard(jam, where, spec) for name, spec in zip(offer["options"], made, strict=True)}}
        elif where := _ear(out.get("changed", ()), sections):
            out["measured"] = {"before": _heard(jam, where, before), "now": _heard(jam, where)}
        return out


def _named(moves: Mapping[str, Any], sections: Sequence[str] | None) -> str:
    said = {"changes": lambda x: f"{', '.join(x)} changed", "theme": lambda x: f"new {', '.join(name for name in x if name != 'key')}",
            "rewrite": lambda x: f"new {', '.join(x['reroll']) if set(x) == {'reroll'} else ', '.join(x)}", "take": str,
            "tone": lambda x: ", ".join(f"{place} {tones.words(steps)}" for place, steps in x.items())}
    return ", ".join(said[name](value) for name, value in moves.items()) + (f" in {', '.join(sections)}" if sections else "")
