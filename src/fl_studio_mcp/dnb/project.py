"""Song -> FL Studio project: kit, channels, patterns, playlist, sidechain, filters, mixer, master."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import flp_builder
from ..fx_states import _freq_to_raw
from ..state_store import atomic_write_text
from .kit import KitSound, build_kit, read_index, update_index
from .shelf import folder_name
from .spec import BUSES, LAYERS, STEPS, Hit, Song

PPQ = 96
STEP_TICKS = PPQ // 4
BAR_TICKS = STEPS * STEP_TICKS

TRACK = {
    "master": 0, "kick": 1, "snare": 2, "tops": 3, "perc": 4, "drums": 5, "sub": 6, "growl": 7, "echo": 8, "bass": 9,
    "vocal": 10, "music": 11, "fx": 12, "reverb": 13, "delay": 14, "lead": 15,
}
_TRACK_NAMES = {"echo": "Growl Echo", "drums": "DRUMS", "bass": "DUCKED", "vocal": "Vocals", "fx": "FX"}
_GROUP = {"kick": "drums", "snare": "drums", "tops": "drums", "perc": "drums", "sub": "bass", "growl": "bass",
          "echo": "bass", "music": "bass"}
_LAYER_TRACK = {"drums": "drums", "sub": "sub", "growl": "growl", "vocal": "vocal", "music": "music", "lead": "lead", "fx": "fx"}
_COLOR = {"kick": "#D8503C", "snare": "#E0823D", "tops": "#E3B341", "perc": "#C98B5A", "sub": "#4C6FD9",
          "growl": "#57B36A", "echo": "#3F8F7B", "vocal": "#D15FA2", "music": "#8D6BD1", "lead": "#E86FA8", "fx": "#7C8794"}

_SENDS = {
    "snare": {"reverb": -26.0}, "vocal": {"reverb": -16.0, "delay": -18.0}, "music": {"reverb": -18.0},
    "lead": {"reverb": -13.0, "delay": -13.0}, "fx": {"reverb": -16.0}, "echo": {"reverb": -9.0, "delay": -9.0},
}
# Channels sit this far below the finished level and the master's drive adds it back: the voices are
# balanced against a clipped master, where some of them are louder than a channel fader can go.
_HEADROOM_DB = 6.0
_MAX_DRIVE_DB = 18.0
# The basses come back this many 16ths after they were muted.
_DUCK_RAMP = 0.75
_DUCK_MIN_DB = -8.0

_FILTER_SLOT = 9
_FILTER = {  # EQ 2 band and the plugin parameter that moves its frequency
    "low_pass": ({"type": "low pass", "freq_hz": 20000, "order": "steep 4"}, 7, 13, 20000.0),
    "high_pass": ({"type": "high pass", "freq_hz": 20, "order": "steep 4"}, 1, 7, 20.0),
}


def velocity_for_db(db: float) -> float:
    """FL's velocity law, measured: 0.78 = -6.3 dB, 0.5 = -15 dB, 0.25 = -25 dB."""
    curve = 3.06
    return math.log1p(10.0 ** (min(0.0, db) / 20.0) * math.expm1(curve)) / curve


def _lifts(song: Song) -> dict[str, float]:
    """How far section levels push each sound above its own level; velocity can only turn down."""
    out: dict[str, float] = {}
    for layer in LAYERS:
        for hit in song.hits(layer):
            out[hit.sound] = max(out.get(hit.sound, 0.0), hit.db)
    return out


def _headroom(song: Song, lifts: Mapping[str, float]) -> float:
    return max([_HEADROOM_DB, *(song.sounds[name].db + lift for name, lift in lifts.items())])


def _effects(song: Song, headroom: float) -> dict[str, list[dict[str, Any]]]:
    chains: dict[str, list[dict[str, Any]]] = {
        "growl": [{"plugin": "Fruity Parametric EQ 2", "name": "Room for the sub", "params": {
            "bands": [{"type": "high pass", "freq_hz": 95, "order": "steep 4"}]}}],
        "reverb": [
            {"plugin": "Fruity Reeverb 2", "params": {
                "dry_pct": 0, "wet_pct": 100, "early_pct": 40, "low_cut_hz": 350, "high_cut_khz": 9, "size": 45,
                "decay_s": 1.4, "damping_khz": 6, "predelay_ms": 12}}],
        "delay": [
            {"plugin": "Fruity Delay 3", "params": {
                "type": "ping pong", "time_steps": 3, "feedback_pct": 38, "wet_pct": 100, "dry_pct": 0}},
            {"plugin": "Fruity Parametric EQ 2", "params": {"bands": [
                {"type": "high pass", "freq_hz": 350, "order": "steep 4"},
                {"type": "low pass", "freq_hz": 7000, "order": "2"}]}}],
        "master": [
            {"plugin": "Fruity Parametric EQ 2", "name": "Drive", "params": {
                "main_level_db": max(-_MAX_DRIVE_DB, min(_MAX_DRIVE_DB, song.master["drive_db"] + headroom))}},
            {"plugin": "Fruity Soft Clipper", "params": {"threshold_db": -2.0, "post_pct": 80}},
            {"plugin": "Fruity Limiter", "params": {"ceiling_db": song.master["ceiling_db"]}}],
    }
    chains |= {bus: [dict(e) for e in chain] for bus, chain in song.effects.items()}
    filtered = {(_LAYER_TRACK[layer], kind) for s in song.sections for layer, (kind, _, _) in s.filters.items()}
    for bus in sorted({bus for bus, _ in filtered}):
        bands = [_FILTER[kind][0] | {"band": _FILTER[kind][1]} for b, kind in sorted(filtered) if b == bus]
        params: dict[str, Any] = {}
        for band in bands:
            n = band.pop("band")
            params |= {f"band{n}_{key}": value for key, value in band.items()}
        chain: list[dict[str, Any]] = []
        next_slot = 0
        for effect in chains.get(bus, ()):
            slot = effect.get("slot", next_slot)
            next_slot = slot + 1
            if slot != _FILTER_SLOT:
                chain.append(effect)
        chains[bus] = [*chain, {"plugin": "Fruity Parametric EQ 2", "name": "Section filter", "slot": _FILTER_SLOT,
                                "params": params}]
    return {bus: chain for bus, chain in chains.items() if chain}


# --- patterns ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Clip:
    layer: str
    start: int
    bars: int
    label: str
    notes: tuple[tuple[Any, ...], ...]


def _swing(step: float, amount: float) -> float:
    return step + amount if amount and abs(step % 2.0 - 1.0) < 1e-6 else step


def _label(cells: Sequence[tuple[str, int] | None]) -> str:
    names = [cell[0] if cell else "-" for cell in cells if cell is None or cell[1] == 0]
    out: list[str] = []
    for name in names:
        head, _, count = (out[-1] if out else "").partition("*")
        if head == name:
            out[-1] = f"{name}*{int(count or 1) + 1}"
        else:
            out.append(name)
    return " ".join(out)


def _clips(song: Song, layer: str) -> list[_Clip]:
    """Cut a layer into phrases: the shortest loop of each section, or blocks of eight bars."""
    hits: dict[int, list[Hit]] = {}
    for hit in song.hits(layer):
        hits.setdefault(int(hit.step // STEPS), []).append(hit)
    clips: list[_Clip] = []
    for section in song.sections:
        cells = section.layers.get(layer)
        if not cells or all(cell is None for cell in cells):
            continue

        def bar_notes(bar: int, start: int, section: Any = section) -> tuple[tuple[Any, ...], ...]:
            return tuple((h.sound, round(h.step - (section.start + start) * STEPS, 4), h.length, h.midi,
                          round(h.db, 2), h.slide) for h in hits.get(section.start + bar, ()))

        def starts_clean(bar: int, cells: Any = cells) -> bool:
            return bar >= len(cells) or cells[bar] is None or cells[bar][1] == 0

        size = next((p for p in (1, 2, 4, 8, 16) if p <= section.bars and starts_clean(p) and all(
            bar_notes(b, b) == bar_notes(b % p, b % p) for b in range(section.bars))), 0)
        size = max(size, 4) if size and section.bars % 4 == 0 else size
        start = 0
        while start < section.bars:
            end = min(section.bars, start + (size or 8))
            while not starts_clean(end):
                end += 1
            notes = tuple(n for bar in range(start, end) for n in bar_notes(bar, start))
            if notes:
                clips.append(_Clip(layer, section.start + start, end - start, _label(cells[start:end]), notes))
            start = end
    return clips


def _patterns(song: Song, channels: Mapping[str, int],
              lifts: Mapping[str, float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    patterns: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    lanes: dict[str, str] = {}
    made: dict[tuple[Any, ...], int] = {}
    for layer in LAYERS:
        clips = _clips(song, layer)
        if not clips:
            continue
        lane = len(lanes) + 1
        lanes[str(lane)] = layer.capitalize()
        for clip in clips:
            key = (layer, clip.notes)
            if key not in made:
                made[key] = len(patterns) + 1
                patterns.append({"index": made[key], "name": f"{layer.capitalize()}: {clip.label}", "notes": [
                    {"channel": channels[sound], "midi": midi, "velocity": velocity_for_db(level - lifts[sound]), "slide": slide,
                     "position_ticks": round(_swing(step, song.swing) * STEP_TICKS),
                     "length_ticks": max(1, round(length * STEP_TICKS))}
                    for sound, step, length, midi, level, slide in clip.notes]})
            placements.append({"pattern": made[key], "track": lane, "position_ticks": clip.start * BAR_TICKS,
                               "length_ticks": clip.bars * BAR_TICKS})
    return patterns, placements, lanes


# --- automation --------------------------------------------------------------------------------


def _duck_clips(song: Song, unity: float) -> list[tuple[tuple[Any, ...], int]]:
    """`(points, bar)` for every bar in which the basses make way for the drums."""
    hits: dict[int, dict[float, float]] = {}
    for layer in LAYERS:
        for hit in song.hits(layer):
            hold = song.duck.get(hit.sound, 0.0)
            if hold and hit.db >= _DUCK_MIN_DB:
                bar = hits.setdefault(int(hit.step // STEPS), {})
                step = _swing(hit.step % STEPS, song.swing)
                bar[step] = max(hold, bar.get(step, 0.0))
    basses = {n for n, s in song.sounds.items() if _GROUP.get(s.bus) == "bass"}
    playing = {bar for layer in LAYERS for h in song.hits(layer) if h.sound in basses
               for bar in range(int(h.step // STEPS), math.ceil((h.step + h.length) / STEPS - 1e-9))}
    early = song.breath_ms / 1000.0 / song.step_s
    # A late hit whose hold reaches the bar line carries its release into the next bar so the fader never sticks at 0.
    carry: dict[int, float] = {}
    for bar in sorted(playing):
        for step, hold in hits.get(bar, {}).items():
            if step + hold >= STEPS and bar + 1 < song.bars:
                carry[bar + 1] = max(carry.get(bar + 1, 0.0), step + hold - STEPS)
    out = []
    for bar in sorted(playing | {b - 1 for b in playing if b} | set(carry)):
        mine = sorted(hits.get(bar, {}).items())
        if bar in carry:
            mine.append((0.0, carry[bar]))
            mine.sort()
        if 0.0 in hits.get(bar + 1, {}) and bar + 1 in playing:
            mine.append((float(STEPS), 0.0))
        if not mine or (bar not in playing and bar not in carry and mine[0][0] < STEPS):
            mine = [m for m in mine if m[0] == STEPS]
            if not mine:
                continue
        silences: list[list[float]] = []
        for step, hold in mine:
            start, stop = max(0.0, step - early), min(float(STEPS), step + hold)
            if silences and start <= silences[-1][1]:
                silences[-1][1] = max(stop, silences[-1][1])
            else:
                silences.append([start, stop])
        points = [(0.0, unity if silences[0][0] else 0.0)]
        for i, (start, stop) in enumerate(silences):
            if start > 0:
                points += [(start, unity), (start, 0.0)]
            if stop < STEPS:
                following = silences[i + 1][0] if i + 1 < len(silences) else float(STEPS)
                points += [(stop, 0.0), (min(stop + _DUCK_RAMP, following), unity)]
        if points[-1][1] == 0.0 and bar == song.bars - 1:
            points += [(float(STEPS), 0.0), (float(STEPS), unity)]
        else:
            points.append((float(STEPS), points[-1][1]))
        out.append((tuple((round(s / STEPS, 5), v) for s, v in points), bar))
    return out


def _automation(song: Song, first_channel: int, lanes: dict[str, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    channels: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []

    def add(name: str, target: dict[str, Any], points: Sequence[tuple[float, float]], color: str) -> int:
        channels.append({"kind": "automation_clip", "name": name, "target": target, "color": color,
                         "points": [{"bar": bar, "value": value} for bar, value in points]})
        return first_channel + len(channels) - 1

    def lane(name: str) -> int:
        lanes[str(len(lanes) + 1)] = name
        return len(lanes)

    unity = flp_builder._db_to_fader_pos(song.mix.get("bass", 0.0))
    made: dict[tuple[Any, ...], int] = {}
    ducks = _duck_clips(song, unity)
    if ducks:
        track = lane("Sidechain")
        for points, bar in ducks:
            if points not in made:
                made[points] = add(f"Duck {len(made) + 1}", {"kind": "mixer_volume", "track": TRACK["bass"]}, points,
                                   _COLOR["kick"])
            placements.append({"channel": made[points], "track": track, "position_ticks": bar * BAR_TICKS,
                               "length_ticks": BAR_TICKS})
    for layer in LAYERS:
        swept = [s for s in song.sections if layer in s.filters]
        if not swept:
            continue
        track = lane(f"{layer.capitalize()} filter")
        for section in swept:
            kind, first, last = section.filters[layer]
            _, _, param, rest = _FILTER[kind]
            values = [_freq_to_raw(hz) / 65536.0 for hz in (first, last, rest)]
            points = [(0.0, values[0]), (float(section.bars), values[1])]
            after = next((s for s in song.sections if s.start == section.start + section.bars), None)
            if after is None or after.filters.get(layer, ("",))[0] != kind:
                # The last value stays, so open the filter again just before the next section.
                points = [points[0], (section.bars - 1 / 64, values[1]), (section.bars - 1 / 64, values[2]),
                          (float(section.bars), values[2])]
            channel = add(f"{layer.capitalize()} filter: {section.name}",
                          {"kind": "plugin_param", "track": TRACK[_LAYER_TRACK[layer]], "slot": _FILTER_SLOT, "param": param},
                          points, _COLOR.get(_LAYER_TRACK[layer], _COLOR["tops"]))
            placements.append({"channel": channel, "track": track, "position_ticks": section.start * BAR_TICKS,
                               "length_ticks": section.bars * BAR_TICKS})
    return channels, placements


# --- mixer and project ---------------------------------------------------------------------------


def _mixer(song: Song, headroom: float) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    tracks = {str(n): {"name": _TRACK_NAMES.get(bus, bus.capitalize()), "volume_db": song.mix.get(bus, 0.0)}
              for bus, n in TRACK.items()}
    routes: list[dict[str, Any]] = []
    for bus, group in _GROUP.items():
        routes += [{"src": TRACK[bus], "dst": TRACK[group], "enabled": True},
                   {"src": TRACK[bus], "dst": 0, "enabled": False}]
    for bus in (*BUSES, "drums", "bass"):
        for effect, level in {**_SENDS.get(bus, {}), **song.sends.get(bus, {})}.items():
            if level > -60.0:
                routes.append({"src": TRACK[bus], "dst": TRACK[effect], "enabled": True,
                               "level": flp_builder._db_to_fader_pos(level)})
    chains = {str(TRACK[bus]): chain for bus, chain in _effects(song, headroom).items()}
    return tracks, routes, chains


def _channels(kit: Sequence[KitSound], lifts: Mapping[str, float], headroom: float) -> list[dict[str, Any]]:
    channels = []
    for i, item in enumerate(kit):
        sound = item.sound
        channel: dict[str, Any] = {
            "kind": "sampler", "name": sound.name.replace("_", " ").title(), "sample_path": str(item.path),
            "root_note": sound.midi, "mixer_track": TRACK[sound.bus], "color": _COLOR[sound.bus],
            # A sampler channel plays 1.94 dB below its sample.
            "volume_db": sound.db + lifts[sound.name] - headroom + 1.94,
        }
        if sound.bus in ("sub", "growl", "echo"):
            # One bass voice at a time: a new note always cuts the previous one.
            channel["cut_group"] = channel["cut_by"] = 900 + TRACK["sub" if sound.bus == "sub" else "growl"]
        else:
            channel["cut_group"] = channel["cut_by"] = 1 + i
        if item.release_ms is not None:
            channel["envelope"] = {"release_ms": item.release_ms}
        channels.append(channel)
    return channels


def _fingerprint(path: Path) -> str:
    return hashlib.sha1(path.read_bytes(), usedforsecurity=False).hexdigest()


def _keep_edited(path: Path) -> Path | None:
    """Rename a project that was saved in FL since the last build."""
    if not edited(path):
        return None
    number = 1
    while True:
        kept = path.with_name(f"{path.stem} (edited{'' if number == 1 else f' {number}'}).flp")
        if not kept.exists():
            return path.rename(kept)
        number += 1


def edited(path: Path) -> bool:
    """Whether a project is no longer what the last build wrote, i.e. was saved in FL since."""
    return path.is_file() and read_index(path.parent / "kit").get(path.name) != _fingerprint(path)


def build(song: Song, folder: str | Path, *, spec: Mapping[str, Any] | None = None, to: Path | None = None,
          kit_dir: Path | None = None) -> dict[str, Any]:
    """Write `<folder>/<title>/<title>.flp` with its kit and spec; replaces the previous build.

    A project that was changed and saved in FL since then is kept under another name,
    with the sounds it was made from. `to` writes another project file with the sounds of the
    track, and leaves the track itself alone.
    """
    if not song.used_sounds():
        raise ValueError("nothing plays: no section uses a pattern with notes")
    name = folder_name(song.title)
    home = Path(folder).expanduser().resolve() / name
    kit_folder = kit_dir or (home / "kit")
    kit = build_kit(song, kit_folder)
    lifts = _lifts(song)
    headroom = _headroom(song, lifts)
    channels = _channels(kit, lifts, headroom)
    patterns, placements, lanes = _patterns(song, {item.sound.name: i for i, item in enumerate(kit)}, lifts)
    clips, moves = _automation(song, len(channels), lanes)
    tracks, routes, chains = _mixer(song, headroom)
    path = to or home / f"{name}.flp"
    kept = None if to else _keep_edited(path)
    try:
        result = flp_builder.build_flp(
            str(path), tempo=song.bpm, title=song.title, ppq=PPQ, channels=[*channels, *clips], patterns=patterns,
            placements=[*placements, *moves], track_names=lanes, mixer_tracks=tracks, mixer_routes=routes,
            mixer_chains=chains, overwrite=True, dry_run=False,
            markers=[{"name": s.name, "position_ticks": s.start * BAR_TICKS} for s in song.sections])
    except BaseException:
        if kept is not None and kept.is_file() and not path.exists():
            kept.rename(path)
        raise
    if to is None:
        in_it = [item.path for item in kit if item.path.parent == kit_folder]
        update_index(kit_folder, {path.name: _fingerprint(path), **{file.name: file.stem for file in in_it}})
    if spec is not None and to is None:
        atomic_write_text(home / f"{name}.json", json.dumps(spec, indent=1, ensure_ascii=False))
    return {
        "ok": True,
        "flp_path": str(path),
        "spec_path": str(home / f"{name}.json") if spec is not None and to is None else None,
        "bars": song.bars,
        "length_s": round(song.bars * song.bar_s, 1),
        "channels": len(channels),
        "patterns": len(patterns),
        "automation_clips": len(clips),
        "sounds": {item.sound.name: {"voice": item.sound.voice or "sample", "bus": item.sound.bus,
                                     "db": round(item.sound.db, 1)} for item in kit},
        "rendered": [item.sound.name for item in kit if item.rendered],
        "kept_edit": str(kept) if kept else None,
        "warnings": result.get("warnings") or [],
    }
