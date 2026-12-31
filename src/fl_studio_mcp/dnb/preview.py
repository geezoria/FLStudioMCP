"""Hear a song without FL Studio: mix it, measure every section and say what stands out."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..audio_synth import _write_wav
from .analysis import balance, beat_gaps, ear_power, strikes
from .compare import OWNERS, step_against
from .dsp import SR, np, to_db
from .kit import build_kit, forget_sounds
from .mixdown import mixdown, seconds
from .shelf import folder_name
from .spec import STEPS, Section, Song

# Band levels against the whole mix in the drops of a commercial master (dB), with about 2.5 dB of room on both sides.
_USUAL = {"sub": (-6.5, -2.0), "bass": (-11.5, -5.5), "mid": (-15.0, -8.0), "presence": (-15.5, -9.0),
          "treble": (-15.0, -9.0), "air": (-16.5, -10.0)}
_DROP_RANGE_LU = 2.0
_LEAST_CREST_DB, _GOOD_CREST_DB = 7.0, 8.5
_LEAST_GAPS_DB = 15.0
_LEAST_LIFT_LU = 0.7
# Snares against their drop, and what is left right before them. Finished drops: 4 to 5 LU, -12 LU.
_LEAST_PUNCH_LU, _MOST_BEFORE_LU = 3.0, -8.0
_FULL_BREATH_MS, _MOST_DRUMS_DB = 50.0, 6.0
_SILENT_DB = -50.0


def preview(song: Song, folder: str | Path, *, part: Song | None = None) -> dict[str, Any]:
    """Write `<folder>/<title>/<title> preview.wav` and measure it.

    `part` is the same song with fewer sections: only that is mixed, with the sounds of the whole
    song, so a later build finds them finished.
    """
    heard = part or song
    used = set(heard.used_sounds())
    if not used:
        raise ValueError("nothing plays: no section uses a pattern with notes")
    name = folder_name(song.title)
    home = Path(folder).expanduser().resolve() / name
    kit = build_kit(song, home / "kit")
    forget_sounds(home / "kit", [item.path for item in kit])
    mix = mixdown(heard, [item for item in kit if item.sound.name in used])
    path = home / f"{name} preview.wav"
    _write_wav(path, np.clip(mix.audio, -1.0, 1.0), SR, True)
    return {
        "wav_path": str(path),
        "length_s": round(heard.bars * heard.bar_s, 1),
        **measure(heard, mix.audio, path),
        "rendered": [item.sound.name for item in kit if item.rendered],
        "left_out": sorted(set(mix.skipped)),
    }


def _section_kinds(song: Song) -> list[str | None]:
    """Per-section drop candidate (`'drop'`, `'stomp'`, or `None`), indexed by section position."""
    beats = {bus: {hit.step // STEPS for layer in ("drums", "sub") for hit in song.hits(layer) if song.sounds[hit.sound].bus == bus}
             for bus in ("snare", "sub")}

    def most(section: Section, bars: set[int]) -> bool:
        return sum(bar in bars for bar in range(section.start, section.start + section.bars)) >= 0.6 * section.bars

    return [("drop" if most(s, beats["snare"] & beats["sub"]) else "stomp") if most(s, beats["snare"]) else None
            for s in song.sections]


def _parts_of_drops(song: Song) -> dict[str, str]:
    """Sections that could be a drop: with a snare and a sub under them most of the time, or, as a `stomp`, without the sub."""
    return {s.name: kind for s, kind in zip(song.sections, _section_kinds(song), strict=True) if kind is not None}


def measure(song: Song, audio: Any, path: Path, *, include_loudness: bool = True) -> dict[str, Any]:
    """Loudness of the file, a row for every section, and remarks with `changes` for the spec."""
    from .. import loudness

    whole = loudness.preview_levels(str(path), stereo=False) if include_loudness else {}
    power = ear_power(audio)
    struck = {bus: _strikes(song, power, bus) for bus in ("kick", "snare")}
    kinds = _section_kinds(song)
    rows = []
    for section in song.sections:
        start, stop = section.start * song.bar_s, (section.start + section.bars) * song.bar_s
        inside = slice(min(len(audio), round(start * SR)), min(len(audio), round(stop * SR)))
        bands, rms, side = balance(audio, start, stop)
        p_slice, a_slice = power[inside], audio[inside]
        lufs = float(to_db(p_slice.mean() ** 0.5)) - 0.691 if len(p_slice) else -180.7
        peak_db = float(to_db(np.abs(a_slice).max())) if len(a_slice) else -180.0
        rows.append({
            "name": section.name, "from_bar": section.start + 1, "bars": section.bars, "kind": "other",
            "lufs": round(lufs, 1), **{name: round(value - lufs, 1) for name, value in _punch(struck, start, stop).items()},
            "crest_db": round(peak_db - rms, 1), "side_db": round(side, 1),
            "gaps_db": round(float(np.median(beat_gaps(audio, start + np.arange(section.bars * 4) * song.bar_s / 4, song.bar_s / 4))), 1),
            "bands_db": {band: round(level - rms, 1) for band, level in bands.items()}})
    # A stripped-back intro can have drums and sub too, but a drop is as loud as the track gets.
    top = max((row["lufs"] for row, kind in zip(rows, kinds, strict=True) if kind == "drop"), default=None)
    if top is None:
        top = max((row["lufs"] for row, kind in zip(rows, kinds, strict=True) if kind is not None), default=0.0)
    for row, kind in zip(rows, kinds, strict=True):
        if kind is not None and row["lufs"] >= top - _DROP_RANGE_LU:
            row["kind"] = kind
    words, changes = _remarks(song, audio, rows)
    return {
        "loudness": {k: round(whole[k], 1) for k in ("integrated_lufs", "lra_lu", "true_peak_dbtp") if whole.get(k) is not None},
        "sections": rows, "remarks": words, "changes": changes,
    }


def _strikes(song: Song, power: Any, bus: str) -> Any:
    """`(time, loudness, loudness before)` of the full hits on a drum bus."""
    steps = {hit.step for hit in song.hits("drums") if song.sounds[hit.sound].bus == bus and hit.db >= -6.0}
    times = np.array([seconds(song, step) for step in sorted(steps)])
    heard = np.stack([times, *strikes(power, times)], axis=1) if len(times) else np.zeros((0, 3))
    return heard[np.isfinite(heard).all(axis=1)]


def _punch(struck: Mapping[str, Any], start: float, stop: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for bus, heard in struck.items():
        mine = heard[(heard[:, 0] >= start - 1e-6) & (heard[:, 0] < stop - 1e-6)]
        if len(mine):
            out[f"{bus}_lu"] = float(np.median(mine[:, 1]))
            if bus == "snare":
                out["before_snare_lu"] = float(np.median(mine[:, 2]))
    return out


def _remarks(song: Song, audio: Any, rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    words: list[str] = []
    changes: dict[str, Any] = {}
    drops = [row for row in rows if row["kind"] == "drop"]
    bars = [row["bars"] for row in drops]
    for bus, bands in OWNERS if drops else ():
        off = []
        for band in bands:
            level, (low, high) = float(np.average([row["bands_db"][band] for row in drops], weights=bars)), _USUAL[band]
            off.append(max(0.0, level - high) + min(0.0, level - low))
        most = max(off, key=abs)
        if abs(most) >= 0.5:
            now = song.mix.get(bus, 0.0)
            to = round(max(-60.0, min(12.0, now + step_against(most, 1.0))), 1)
            if to != round(now, 1):
                changes.setdefault("mix", {})[bus] = to
                words.append(f"mix.{bus} to {to:g}: in the drops the {' and '.join(bands)} is {abs(most):.1f} dB "
                             f"{'above' if most > 0 else 'below'} what loud drum & bass usually has")
    for row in rows:
        if row["kind"] in ("drop", "stomp") and row["gaps_db"] < _LEAST_GAPS_DB:
            words.append(f"section {row['name']!r}: the mids fall only {row['gaps_db']:.0f} dB between the hits, 16 to 25 is usual in a finished drop. "
                         "Too much plays at once: take layers out (chords, loops, second basses), shorten the basses, leave rests")
    snare, before = (float(np.average([row.get(name, usual) for row in drops], weights=bars)) if drops else usual
                     for name, usual in (("snare_lu", _LEAST_PUNCH_LU), ("before_snare_lu", _MOST_BEFORE_LU)))
    if before > _MOST_BEFORE_LU and song.breath_ms < _FULL_BREATH_MS:
        changes["breath_ms"] = _FULL_BREATH_MS
        words.append(f"breath_ms to {_FULL_BREATH_MS:g}: the basses play right up to the snare ({before:.0f} LU before it, finished drops have -12); "
                     "a short silence makes it land")
    crest = float(np.average([row["crest_db"] for row in drops], weights=bars)) if drops else _GOOD_CREST_DB
    if snare < _LEAST_PUNCH_LU and crest >= _LEAST_CREST_DB and (now := song.mix.get("drums", 0.0)) < _MOST_DRUMS_DB:
        changes.setdefault("mix", {})["drums"] = to = min(_MOST_DRUMS_DB, now + 3.0)
        words.append(f"mix.drums to {to:g}: the snares are only {snare:.1f} LU louder than the drop around them, 4 to 5 is usual")
    if crest < _LEAST_CREST_DB and snare < _LEAST_PUNCH_LU + 0.8:
        now_drive = song.master["drive_db"]
        drive = round(max(-24.0, min(24.0, now_drive - (_GOOD_CREST_DB - crest))), 1)
        if drive != round(now_drive, 1):
            changes["master"] = {"drive_db": drive}
            words.append(f"master.drive_db to {drive:g}: the drops are pressed flat, their drums lose punch")
    for before, row in zip(rows, rows[1:], strict=False):
        lift = row["lufs"] - before["lufs"]
        if row["kind"] == "drop" and before["kind"] == "other" and lift < _LEAST_LIFT_LU:
            words.append(f"section {row['name']!r} is only {lift:.1f} LU louder than {before['name']!r} before it; "
                         "pull that one down with `level` or a `filter` so that the drop hits")
    for section in song.sections:
        quiet = []
        for bar in range(section.start, section.start + section.bars):
            chunk = audio[round(bar * song.bar_s * SR):round((bar + 1) * song.bar_s * SR)]
            if not len(chunk) or to_db((chunk ** 2).mean() ** 0.5) < _SILENT_DB:
                quiet.append(bar - section.start + 1)
        if quiet:
            words.append(f"section {section.name!r} is silent in its bar{'s' if len(quiet) > 1 else ''} {', '.join(map(str, quiet))}")
    return words, changes
