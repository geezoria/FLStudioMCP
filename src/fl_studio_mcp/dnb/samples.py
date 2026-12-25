"""Shape recordings for a track: trim, tune, filter, drive, stack them, and re-play loops at its tempo."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from . import dsp, singing, voices
from .dsp import SR, np
from .library import INSTRUMENTS, locate
from .spec import chord_notes
from .voices import Param

STEPS = 16
SOURCES = ("voice", "sample", "instrument")
# A slice starts a little early, so the attack of a hit that was played ahead of the grid survives.
_PRE_MS = 4.0
_SLICE_FADE_MS = 8.0

SHAPE: dict[str, Param] = {
    "semis": Param(0.0, "tune up or down in semitones; it also gets shorter or longer", -24.0, 24.0),
    "start_ms": Param(0.0, "skip this much of the beginning", 0.0, 60000.0),
    "length_ms": Param(0.0, "cut to this length with a fade, 0 = all of it; in a loop the length of every 16th", 0.0, 20000.0),
    "low_cut": Param(0.0, "remove everything below this frequency (Hz), 0 = off", 0.0, 8000.0),
    "high_cut": Param(0.0, "remove everything above this frequency (Hz), 0 = off", 0.0, 20000.0),
    "punch": Param(0.0, "louder (+) or softer (-) attack in dB", -12.0, 12.0),
    "drive_db": Param(0.0, "saturation", 0.0, 30.0),
    "room": Param(0.0, "how much of a small room is around it", 0.0, 1.0),
    "air_db": Param(0.0, "more (+) or less (-) of everything above 6 kHz", -18.0, 18.0),
    "width": Param(1.0, "stereo width of what is stereo already, 0 = mono", 0.0, 2.0),
    "spread": Param(0.0, "makes a mono sound wide; on a mono speaker it stays the same", 0.0, 1.0),
    "reverse": Param(0.0, "1 = backwards, ending exactly after length_ms: a swell into the next bar", 0.0, 1.0),
}
LOOP: dict[str, Param] = {
    "loop_bars": Param(0.0, "the sample is a drum loop of this many bars: it is cut into 16ths and played at the track's tempo, "
                            "one bar per sound (place it with a one-cell grid, 'x')", 0.0, 32.0),
    "bar": Param(1.0, "which bar of the loop", 1.0, 32.0),
    "chop": Param("", "new order for the 16ths of the loop: 16 (or 8, 4) cells with a number 1-16 of the bar (17-32 of the next), "
                      "'-' to play on, '.' for silence, e.g. '1 - 3 - 5 6 7 8 1 - 3 - 13 13 15 16'"),
}
PLAY: dict[str, Param] = {
    "notes": Param("C4", "the note or chord it plays, e.g. 'F3 C4 G#4'"),
    "strum_ms": Param(0.0, "how much later every next note of the chord starts", 0.0, 500.0),
}


def check(params: Mapping[str, Any], where: str, *, loop: bool) -> dict[str, Any]:
    """Fill in the defaults and validate what was given."""
    known = {**SHAPE, **({**LOOP, **singing.SUNG} if loop else {})}
    extra = sorted(set(params) - set(known) - ({"warp"} if loop else set()))
    if extra:
        raise ValueError(f"{where}: a sample has no parameter {extra[0]!r}; it takes {', '.join(known)}{', warp' * loop}, note, db and bus")
    try:
        checked = {name: p.check(name, params.get(name, p.default)) for name, p in known.items()}
        if loop:
            _cells(str(checked["chop"]))
            if checked["loop_bars"] and checked["bar"] > checked["loop_bars"]:
                raise ValueError(f"bar must be a number 1..{checked['loop_bars']:g}, got {checked['bar']:g}")
            checked = singing.check(params, checked)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    return checked


def check_layers(layers: Any, where: str) -> list[dict[str, Any]]:
    """The layers of a stacked sound with every value filled in."""
    if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= 8:
        raise ValueError(f"{where}.layers must be a list of 1 to 8 sounds")
    out = []
    for i, raw in enumerate(layers):
        at = f"{where}.layers[{i}]"
        if not isinstance(raw, Mapping) or sum(source in raw for source in SOURCES) != 1:
            raise ValueError(f"{at} needs one of {', '.join(SOURCES)}")
        params = dict(raw)
        try:
            level = Param(0.0, "", -60.0, 24.0).check("db", params.pop("db", 0.0))
            delay = Param(0.0, "", 0.0, 1000.0).check("delay_ms", params.pop("delay_ms", 0.0))
            if "instrument" in params:
                made = chord(params, at)
                own = check(params, at, loop=False)
                for note in made:
                    note["params"] = own | {"semis": own["semis"] + note["params"]["semis"]}
            elif "sample" in params:
                made = [_file(str(params.pop("sample")), at) | {"params": check(params, at, loop=False)}]
            else:
                voice = str(params.pop("voice"))
                made = [{"voice": voice, "params": voices.check_params(voice, params)}]
        except ValueError as exc:
            raise ValueError(str(exc) if str(exc).startswith(at) else f"{at}: {exc}") from None
        out += [layer | {"db": level, "delay_ms": delay + layer.get("delay_ms", 0.0)} for layer in made]
    return out


def _file(sample: str, where: str) -> dict[str, Any]:
    file = locate(sample, f"{where}.sample")
    st = file.stat()
    return {"file": str(file), "changed": st.st_mtime_ns, "size": st.st_size}


def chord(params: dict[str, Any], where: str) -> list[dict[str, Any]]:
    """An instrument playing a note or a chord, as layers. Takes what it uses out of `params`."""
    name = str(params.pop("instrument"))
    if name not in INSTRUMENTS:
        raise ValueError(f"{where}.instrument must be one of {', '.join(INSTRUMENTS)}, got {name!r}")
    strum = PLAY["strum_ms"].check("strum_ms", params.pop("strum_ms", 0.0))
    notes = chord_notes(params.pop("notes", PLAY["notes"].default), where)
    out = []
    for i, note in enumerate(notes):
        sample, semis = INSTRUMENTS[name].nearest(note)
        out.append(_file(sample, where) | {"db": 0.0, "delay_ms": i * strum, "params": check({"semis": semis}, where, loop=False)})
    return out


def _finish(x: Any, params: Mapping[str, Any]) -> Any:
    """Trim, tune, shape and turn round one sound that isn't a loop."""
    x = x[min(len(x) - 1, round(params["start_ms"] * SR / 1000.0)):]
    if params["semis"]:
        ratio = 2.0 ** (params["semis"] / 12.0)
        if ratio > 1.0:
            x = dsp.high_cut(x, SR * 0.45 / ratio, 8)
        x = _resampled(x, 0.0, max(1, int(len(x) / ratio)), ratio)
    if params["reverse"] >= 0.5:
        x = shape(x, {**params, "room": 0.0})
        x = np.pad(x, ((0, max(0, dsp.samples(params["length_ms"] / 1000.0) - len(x))), (0, 0)))[::-1].copy()
        params = {**{name: p.default for name, p in SHAPE.items()}, "room": params["room"]}
    return dsp.peak_to(dsp.fade(shape(x, params), 0.2, 3.0), voices.PEAK_DB)


def _cells(chop: str) -> list[int | None | str]:
    """16 entries: the 16th of the loop to jump to (from 0), '-' to play on, None for silence."""
    cells = chop.split()
    if not cells:
        return [0, *["-"] * (STEPS - 1)]
    if STEPS % len(cells):
        raise ValueError(f"chop needs 16, 8 or 4 cells, got {len(cells)}")
    out: list[int | None | str] = []
    for cell in cells:
        if cell not in "-." and not (cell.isdigit() and 1 <= int(cell) <= 2 * STEPS):
            raise ValueError(f"chop takes numbers 1-{2 * STEPS}, '-' and '.', got {cell!r}")
        out += [None if cell == "." else "-" if cell == "-" else int(cell) - 1, *["-"] * (STEPS // len(cells) - 1)]
    return out


def _resampled(x: Any, start: float, count: int, ratio: float) -> Any:
    """`count` samples of `x` read from `start` at `ratio` times the speed."""
    at = start + np.arange(count) * ratio
    return np.stack([np.interp(at, np.arange(len(x)), x[:, c], left=0.0, right=0.0) for c in range(x.shape[1])], axis=1)


def _refit(x: Any, bars: int, bar: int, chop: str, semis: float, length_ms: float, bpm: float) -> Any:
    """One bar of a loop at another tempo: every 16th keeps its own pitch and is cut to the new length."""
    source = len(x) / (bars * STEPS)
    step_ms = 15000.0 / bpm
    keep = min(step_ms, length_ms or math.inf) + _SLICE_FADE_MS
    step = 15.0 / bpm * SR
    ratio = 2.0 ** (semis / 12.0)
    if ratio > 1.0:
        x = dsp.high_cut(x, SR * 0.45 / ratio, 8)
    pre = _PRE_MS * SR / 1000.0
    fade_out = max(_SLICE_FADE_MS, min(step_ms, length_ms) * 0.4 if length_ms else 0.0)
    out = np.zeros((round(STEPS * step) + SR // 10, x.shape[1]))
    position: int | None = None
    for i, cell in enumerate(_cells(chop)):
        position = (None if position is None else position + 1) if cell == "-" else cell  # type: ignore[assignment]
        if position is None:
            continue
        slot = ((bar - 1) * STEPS + position) % (bars * STEPS)
        cut = _resampled(x, slot * source - pre * ratio, round(pre + keep * SR / 1000.0), ratio)
        cut = dsp.fade(cut, _PRE_MS * 0.6, fade_out)
        at = round(i * step - pre)
        skip = max(0, -at)
        out[at + skip:at + len(cut)] += cut[skip:]
    return dsp.fade(out[:round(STEPS * step)], 0.5, 3.0)


def _punch(x: Any, gain_db: float) -> Any:
    """Lift or soften the attacks: the gain follows how far a fast envelope is above a slow one."""
    level = np.max(np.abs(x), axis=1)
    fast = dsp.signal.sosfilt(dsp.signal.butter(1, 120.0, fs=SR, output="sos"), level)
    slow = dsp.signal.sosfilt(dsp.signal.butter(1, 9.0, fs=SR, output="sos"), level)
    amount = np.clip((fast - slow) / (fast + slow + 1e-6), 0.0, 1.0)
    return x * dsp.db(gain_db * amount)[:, None]


def shape(x: Any, params: Mapping[str, Any]) -> Any:
    """Everything a finished sound can still go through, in the order of the parameters."""
    if params["low_cut"]:
        x = dsp.low_cut(x, params["low_cut"], 4)
    if params["high_cut"]:
        x = dsp.high_cut(x, params["high_cut"], 2)
    if params["punch"]:
        x = _punch(x, params["punch"])
    if params["length_ms"]:
        x = x[:dsp.samples(params["length_ms"] / 1000.0)]
        x = dsp.fade(x, 0.0, params["length_ms"] * 0.4)
    if params["drive_db"]:
        x = dsp.shape(dsp.peak_to(x, 0.0), params["drive_db"])
    if params["room"]:
        x = voices._room(x, 0.35, damp_hz=6500.0, wet_db=-30.0 + 22.0 * params["room"], low_hz=250.0)
    if params["air_db"]:
        x = dsp.shelf(x, 6000.0, params["air_db"], high=True)
    if params["width"] != 1.0:
        x = dsp.width(x, params["width"])
    return dsp.spread(x, params["spread"]) if params["spread"] else x


def render_sample(file: str, params: Mapping[str, Any], bpm: float = 174.0) -> Any:
    """One recording as `(samples, 2)` audio at -1 dBFS."""
    if "transpose" in params and singing.sings(params):
        return _finish(singing.render(file, params, bpm), params)
    x = dsp.read_audio(file)
    bars = round(params.get("loop_bars", 0))
    if not bars:
        return _finish(x, params)
    # The whole loop is shaped and levelled first, so its bars keep their differences.
    x = x[min(len(x) - 1, round(params["start_ms"] * SR / 1000.0)):]
    ratio = 2.0 ** (params["semis"] / 12.0)
    cuts = {name: params[name] / ratio for name in ("low_cut", "high_cut")}
    x = dsp.peak_to(shape(x, {**params, **cuts, "length_ms": 0.0})[:len(x)], voices.PEAK_DB)
    return _refit(x, bars, round(params["bar"]), params["chop"], params["semis"], params["length_ms"], bpm)


def render_stack(layers: list[dict[str, Any]], params: Mapping[str, Any]) -> Any:
    """Several sounds on top of each other, shaped as one."""
    parts = []
    for layer in layers:
        audio = (voices.render(layer["voice"], **layer["params"]) if "voice" in layer
                 else render_sample(layer["file"], layer["params"]))
        parts.append((round(layer["delay_ms"] * SR / 1000.0), audio * dsp.db(layer["db"])))
    out = np.zeros((max(at + len(audio) for at, audio in parts), 2))
    for at, audio in parts:
        out[at:at + len(audio)] += audio
    return _finish(out, params)


def describe() -> dict[str, Any]:
    """Parameters of samples and instruments, for the tool documentation."""
    return {"every_sample": {k: p.describe() for k, p in SHAPE.items()},
            "drum_loop": {k: p.describe() for k, p in LOOP.items()},
            "voice_recording": {"warp": singing.WARP_DOC, **{k: p.describe() for k, p in singing.SUNG.items()}},
            "instrument": {k: p.describe() for k, p in PLAY.items()},
            "instruments": {name: item.doc for name, item in INSTRUMENTS.items()}}
