"""Mix a song in numpy, without FL Studio: the same kit, notes, sidechain, filters, sends and master.

FL's own render stays the finished product. This is the quick listen: it takes seconds, works
while FL is open and is close enough to choose sounds, balances and arrangements by it.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .. import flp_builder
from ..fx_states import _EQ_DEFAULT_FREQS, _expand_bands, canonical_name
from .dsp import SR, bell, db, fade, high_cut, low_cut, np, read_audio, shelf, signal, stereo
from .kit import KitSound
from .project import _FILTER, _GROUP, _SENDS, _duck_clips, _effects, _headroom, _lifts, _swing
from .spec import BUSES, LAYERS, STEPS, Hit, Song

TAIL_S = 1.5
_TICKS = 24  # per 16th, FL's note grid in our projects
_CUT_S = 0.003  # a voice cut by the next one fades this fast
_FADER_CURVE = flp_builder._FADER_CURVE
_FADER_UNITY_DENOM = flp_builder._FADER_UNITY_DENOM
_BLOCK = 1024
_LAYER_OF = {"kick": "drums", "snare": "drums", "tops": "drums", "perc": "drums",
             "sub": "sub", "growl": "growl", "vocal": "vocal", "music": "music", "lead": "lead", "fx": "fx"}


def _fader_gain(level_db: float) -> float:
    """FL's mixer fader and send gain (matches `flp_builder._db_to_fader_pos`, capping at +5.59 dB)."""
    pos = flp_builder._db_to_fader_pos(level_db)
    return math.expm1(_FADER_CURVE * pos) / _FADER_UNITY_DENOM


def _choice(value: Any, default: str) -> str:
    return str(default if value is None else value).strip().lower().replace("_", " ")


@dataclass
class Mixdown:
    """A finished mix with the buses that were asked for and what had to be left out."""

    audio: Any
    buses: dict[str, Any] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


# --- playing ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Note:
    item: KitSound
    hit: Hit
    slides: tuple[Hit, ...]


def seconds(song: Song, step: float) -> float:
    bar = step // STEPS * STEPS
    return round((bar + _swing(step - bar, song.swing)) * _TICKS) / _TICKS * song.step_s


def _notes(song: Song, kit: Mapping[str, KitSound]) -> dict[Any, list[_Note]]:
    """The notes of every cut group in playing order; a new note ends the one before it."""
    out: dict[Any, list[_Note]] = {}
    for layer in LAYERS:
        for hit in sorted(song.hits(layer), key=lambda h: h.step):
            item = kit[hit.sound]
            bus = item.sound.bus
            group = out.setdefault("sub" if bus == "sub" else "growl" if bus in ("growl", "echo") else hit.sound, [])
            if hit.slide:
                base = next((i for i in range(len(group) - 1, -1, -1) if group[i].hit.sound == hit.sound), None)
                if base is not None:
                    group[base] = _Note(item, group[base].hit, (*group[base].slides, hit))
            else:
                group.append(_Note(item, hit, ()))
    for group in out.values():
        group.sort(key=lambda n: n.hit.step)
    return out


def _at_pitch(audio: Any, note: _Note, song: Song, length: int) -> Any:
    """The sample as this note plays it: faster for higher notes, bending where notes slide."""
    root = note.item.sound.midi
    if note.hit.midi == root and not note.slides:
        return audio[:length]
    pitch = np.full(length, float(note.hit.midi - root))
    level = float(note.hit.midi - root)
    for slide in note.slides:
        first = max(0, round((seconds(song, slide.step) - seconds(song, note.hit.step)) * SR))
        last = min(length, first + max(1, round(slide.length * song.step_s * SR)))
        if first >= length:
            break
        goal = float(slide.midi - root)
        pitch[first:last] = np.linspace(level, goal, last - first)
        pitch[last:] = goal
        level = goal
    place = np.cumsum(2.0 ** (pitch / 12.0)) - 1.0
    grid = np.arange(len(audio))
    keep = place < len(audio) - 1
    return np.stack([np.interp(place[keep], grid, audio[:, c]) for c in (0, 1)], axis=1)


def _play(song: Song, groups: Mapping[Any, Sequence[_Note]], audio: Mapping[str, Any], headroom: float, bus: str,
          size: int) -> Any:
    out = np.zeros((size, 2), dtype=np.float32)
    for group in groups.values():
        for i, note in enumerate(group):
            sound = note.item.sound
            if sound.bus != bus:
                continue
            start = round(seconds(song, note.hit.step) * SR)
            end = round(seconds(song, group[i + 1].hit.step) * SR) if i + 1 < len(group) else size
            data, release = audio[sound.name], note.item.release_ms
            out_ms = 0.0
            stop = size
            if release is not None:
                stop = start + round((note.hit.length * song.step_s + release / 1000.0) * SR)
                out_ms = release
            if end + round(_CUT_S * SR) < stop:
                stop, out_ms = end + round(_CUT_S * SR), _CUT_S * 1000.0
            stop = min(stop, size)
            if stop <= start:
                continue
            x = _at_pitch(data, note, song, stop - start)
            if out_ms and len(x) >= stop - start:
                x = fade(x, 0.0, out_ms)
            out[start:start + len(x)] += (x * db(sound.db + note.hit.db - headroom)).astype(np.float32)
    return out


# --- effects ------------------------------------------------------------------------------------


_ORDERS = {"2": 2, "steep 4": 4, "steep 6": 6, "steep 8": 8, "gentle 4": 4, "gentle 6": 6, "gentle 8": 8}


def _pass(x: Any, kind: str, hz: float, order: int) -> Any:
    return low_cut(x, hz, order) if kind == "high pass" else high_cut(x, min(hz, SR * 0.48), order)


def _biquad_band(x: Any, kind: str, hz: float, q: float) -> Any:
    w = 2.0 * math.pi * min(hz, SR * 0.48) / SR
    alpha = math.sin(w) / (2.0 * q)
    c = math.cos(w)
    b = [alpha, 0.0, -alpha] if kind == "band pass" else [1.0, -2.0 * c, 1.0]
    d = [1.0 + alpha, -2.0 * c, 1.0 - alpha]
    return signal.lfilter(np.array(b) / d[0], np.array(d) / d[0], x, axis=0)


def _eq(x: Any, params: Mapping[str, Any]) -> Any:
    expanded = _expand_bands("Fruity Parametric EQ 2", params)
    for n in range(1, 8):
        raw_type = expanded.get(f"band{n}_type")
        if not raw_type:
            continue
        kind = _choice(raw_type, "off")
        if kind == "off":
            continue
        raw_hz = expanded.get(f"band{n}_freq_hz")
        hz = float(_EQ_DEFAULT_FREQS[n - 1] if raw_hz is None else raw_hz)
        gain = float(expanded.get(f"band{n}_gain_db") or 0.0)
        raw_width = expanded.get(f"band{n}_width_pct")
        width_pct = 40.0 if raw_width is None else float(raw_width)
        q = 1.4 / max(0.1, width_pct / 40.0)
        if kind in ("high pass", "low pass"):
            x = _pass(x, kind, hz, _ORDERS[_choice(expanded.get(f"band{n}_order"), "2")])
        elif kind in ("band pass", "notch"):
            x = _biquad_band(x, kind, hz, q)
        elif kind == "peaking" and gain:
            x = bell(x, hz, gain, q)
        elif kind in ("low shelf", "high shelf") and gain:
            x = shelf(x, hz, gain, high=kind == "high shelf")
    return x * db(float(expanded.get("main_level_db") or 0.0))


def _follow(level: Any, attack_ms: float, release_ms: float) -> Any:
    """Smooth a control signal of one value per `_BLOCK // 16` samples: fast up, slow down."""
    rate = SR / (_BLOCK // 16)
    up, down = (math.exp(-1000.0 / (max(ms, 0.05) * rate)) for ms in (attack_ms, release_ms))
    out = np.empty(len(level))
    now = 0.0
    for i, value in enumerate(level.tolist()):
        now = value + (now - value) * (up if value > now else down)
        out[i] = now
    return out


def _block_peaks(x: Any, hop: int) -> Any:
    count = math.ceil(len(x) / hop)
    pad = count * hop - len(x)
    block = np.abs(x)
    if pad:
        block = np.pad(block, ((0, pad), (0, 0)))
    return block.reshape(count, hop * x.shape[1]).max(axis=1)


def squash(x: Any, threshold_db: float, ratio: float, attack_ms: float, release_ms: float, gain_db: float = 0.0) -> Any:
    """A plain compressor on both sides at once."""
    hop = _BLOCK // 16
    peaks = _block_peaks(x, hop)
    count = len(peaks)
    over = np.maximum(0.0, 20.0 * np.log10(np.maximum(peaks, 1e-6)) - threshold_db) * (1.0 - 1.0 / ratio)
    cut = np.interp(np.arange(len(x)), np.arange(count) * hop, _follow(over, attack_ms, release_ms))
    return x * (10.0 ** ((gain_db - cut) / 20.0))[:, None]


def _reverb(x: Any, params: Mapping[str, Any]) -> Any:
    dry = x * float(params.get("dry_pct", 100.0)) / 100.0
    wet_pct = float(params.get("wet_pct", 20.0))
    if not wet_pct:
        return dry
    decay = float(params.get("decay_s", 1.5))
    size = max(1, round(SR * decay * 1.1))
    rng = np.random.default_rng(8)
    t = np.arange(size) / SR
    ir = rng.standard_normal((size, 2)) * (10.0 ** (-3.0 * t / decay))[:, None]
    # Highs die away faster, as in a damped room.
    dull = high_cut(ir, 1000.0 * float(params.get("damping_khz", 6.0)) * 0.6, 1)
    blend = np.clip(t / (0.4 * decay), 0.0, 1.0)[:, None]
    ir = ir * (1.0 - blend) + dull * blend
    ir = high_cut(low_cut(ir, float(params.get("low_cut_hz", 150.0)), 1), 1000.0 * float(params.get("high_cut_khz", 9.0)), 1)
    ir *= _REVERB_GAIN * wet_pct / 100.0 / max(1e-12, math.sqrt(float((ir ** 2).sum()) / 2.0))
    late = round(float(params.get("predelay_ms", 10.0)) / 1000.0 * SR)
    ir = np.pad(ir, ((late, 0), (0, 0)))
    wet = signal.oaconvolve(x, ir, axes=0)[: len(x)]
    return wet + dry


_REVERB_GAIN = 0.5


def _delay(x: Any, params: Mapping[str, Any], step_s: float) -> Any:
    out = x * float(params.get("dry_pct", 100.0)) / 100.0
    kind = _choice(params.get("type"), "stereo")
    if kind == "off":
        return out
    gap = max(1, round(float(params.get("time_steps", 3.0)) * step_s * SR))
    feedback = float(params.get("feedback_pct", 35.0)) / 100.0
    bounce = kind == "ping pong"
    echo = x.mean(axis=1) if bounce else x
    gain = float(params.get("wet_pct", 40.0)) / 100.0
    for n in range(1, 12):
        if gain < 0.003 or n * gap >= len(x):
            break
        tap = echo[: len(x) - n * gap] * gain
        if bounce:
            out[n * gap:, (n - 1) % 2] += tap
        else:
            out[n * gap:] += tap
        gain *= feedback
    return out


def _soft_clip(x: Any, params: Mapping[str, Any]) -> Any:
    """Fruity Soft Clipper, measured: straight up to the threshold, then a tanh towards full scale."""
    knee = db(float(params.get("threshold_db", 0.0)))
    size = np.abs(x)
    room = max(1e-6, 1.0 - knee)
    hot = size > knee
    size[hot] = knee + room * np.tanh((size[hot] - knee) / room)
    return np.sign(x) * size * 0.942 * float(params.get("post_pct", 80.0)) / 80.0


def _limit(x: Any, params: Mapping[str, Any]) -> Any:
    x = x * db(float(params.get("gain_db", 0.0)))
    top = db(float(params.get("ceiling_db", 0.0)))
    hop = _BLOCK // 16
    peaks = _block_peaks(x, hop)
    count = len(peaks)
    if peaks.max(initial=0.0) <= top:
        return x
    over = 20.0 * np.log10(np.maximum(peaks / top, 1.0))
    # Look ahead by two milliseconds, so the peak itself is already turned down.
    ahead = np.max(np.stack([np.pad(over, (0, k))[k:] for k in range(3)]), axis=0)
    cut = np.interp(np.arange(len(x)), np.arange(count) * hop, _follow(ahead, 0.3, 80.0))
    return np.clip(x * (10.0 ** (-cut / 20.0))[:, None], -top, top)


def _balance(x: Any, params: Mapping[str, Any]) -> Any:
    x = x * _fader_gain(float(params.get("volume_db", 0.0)))
    if amount := float(params.get("width_pct", 0.0)) / 100.0:
        mid, side = (x[:, 0] + x[:, 1]) * 0.5, (x[:, 0] - x[:, 1]) * 0.5
        wide, narrow = 1.0 + max(0.0, amount), 1.0 + min(0.0, amount)
        x = np.stack([mid + side * wide * narrow, mid - side * wide * narrow], axis=1)
    invert = _choice(params.get("phase_invert"), "none")
    if invert in ("left", "right"):
        x = x * np.array([-1.0, 1.0] if invert == "left" else [1.0, -1.0])
    pan = float(params.get("pan_pct", 0.0)) / 100.0
    return x * np.array([min(1.0, 1.0 - pan), min(1.0, 1.0 + pan)]) if pan else x


def _run(chain: Sequence[Mapping[str, Any]], x: Any, song: Song, skipped: list[str]) -> Any:
    for effect in chain:
        name, params = canonical_name(str(effect["plugin"])), effect.get("params") or {}
        if name == "Fruity Parametric EQ 2":
            x = _eq(x, params) if effect.get("name") != "Section filter" else x
        elif name == "Fruity Reeverb 2":
            x = _reverb(x, params)
        elif name == "Fruity Delay 3":
            x = _delay(x, params, song.step_s)
        elif name == "Fruity Soft Clipper":
            x = _soft_clip(x, params)
        elif name == "Fruity Limiter":
            x = _limit(x, params)
        elif name in ("Fruity Balance", "Fruity Stereo Enhancer"):
            x = _balance(x, params)
        elif name == "Fruity Compressor":
            x = squash(x, float(params.get("threshold_db", 0.0)), max(1.0, float(params.get("ratio", 1.0))),
                       float(params.get("attack_ms", 10.0)), float(params.get("release_ms", 200.0)),
                       float(params.get("gain_db", 0.0)))
        elif name not in skipped:
            skipped.append(name)
    return x


def _sweeps(song: Song, bus: str, x: Any) -> Any:
    """Section filters: the cutoff glides evenly in octaves through the section."""
    layer = _LAYER_OF.get(bus)
    if layer is None:
        return x
    for section in song.sections:
        if layer not in section.filters:
            continue
        kind, first, last = section.filters[layer]
        start, stop = (min(len(x), round(bar * song.bar_s * SR)) for bar in (section.start, section.start + section.bars))
        part = x[start:stop].astype(float)
        if not len(part):
            continue
        state = None
        for at in range(0, len(part), _BLOCK * 2):
            hz = min(SR * 0.48, first * (last / first) ** (at / len(part)))
            sos = signal.butter(_ORDERS[_FILTER[kind][0]["order"]], hz, "hp" if kind == "high_pass" else "lp", fs=SR,
                                output="sos")
            if state is None:
                state = np.zeros((len(sos), 2, 2))
            part[at:at + _BLOCK * 2], state = signal.sosfilt(sos, part[at:at + _BLOCK * 2], axis=0, zi=state)
        x[start:stop] = part
    return x


def _duck(song: Song, size: int) -> Any:
    """Gain of the ducked bus, sample by sample (includes `mix.bass`)."""
    bass_db = song.mix.get("bass", 0.0)
    unity = flp_builder._db_to_fader_pos(bass_db)
    clips = _duck_clips(song, unity)
    if not clips:
        return np.full(size, _fader_gain(bass_db), dtype=np.float32)
    times, values = zip(*((bar + part, value) for points, bar in clips for part, value in points), strict=True)
    at = np.arange(size) / (song.bar_s * SR)
    # Two points at one time are a jump; `interp` needs them apart.
    apart = np.array(times) + np.arange(len(times)) * 1e-9
    gain = np.expm1(_FADER_CURVE * np.interp(at, apart, values)) / _FADER_UNITY_DENOM
    # FL glides over jumps of a mixer fader.
    span = round(0.022 * SR)
    total = np.cumsum(np.concatenate([np.full(span, gain[0]), gain]))
    return ((total[span:] - total[:-span]) / span).astype(np.float32)


# --- mixing -------------------------------------------------------------------------------------


def mixdown(song: Song, kit: Sequence[KitSound], *, keep: Collection[str] | Mapping[str, str] = (), master: bool = True) -> Mixdown:
    """Mix `song` with the sounds of `kit`. `keep` names buses to return on their own, before the master, or gives
    them a common name: `{"sub": "Bass", "growl": "Bass"}` returns one sum.

    `drums` and `bass` are the two groups; a bus in one comes as it sounds inside it. Without `master` the sum is returned as it goes into it.
    """
    by_name = {item.sound.name: item for item in kit}
    size = round((song.bars * song.bar_s + TAIL_S) * SR)
    headroom = _headroom(song, _lifts(song))
    chains = _effects(song, headroom)
    groups = _notes(song, by_name)
    skipped: list[str] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        audio = dict(zip(by_name, pool.map(lambda item: read_audio(item.path), by_name.values()), strict=True))

        def bus_audio(bus: str) -> tuple[Any, list[str]]:
            bus_skipped: list[str] = []
            x = _play(song, groups, audio, headroom, bus, size)
            x = _run(chains.get(bus, ()), x, song, bus_skipped)
            return (_sweeps(song, bus, x) * _fader_gain(song.mix.get(bus, 0.0))).astype(np.float32), bus_skipped

        used = [bus for bus in BUSES if any(item.sound.bus == bus for item in kit)]
        total = np.zeros((size, 2), dtype=np.float32)
        sums = {name: np.zeros((size, 2), dtype=np.float32) for name in ("drums", "bass", "reverb", "delay")}
        kept: dict[str, Any] = {}
        ducking = _duck(song, size)[:, None]
        drums_gain = _fader_gain(song.mix.get("drums", 0.0))

        def hold(bus: str, x: Any) -> None:
            name = keep[bus] if isinstance(keep, Mapping) else bus
            kept[name] = kept[name] + x.astype(np.float32) if name in kept else x.astype(np.float32)

        def send(bus: str, x: Any) -> None:
            for effect, level in {**_SENDS.get(bus, {}), **song.sends.get(bus, {})}.items():
                if level > -60.0:
                    sums[effect] += x * _fader_gain(level)

        for bus, (x, bus_skipped) in zip(used, pool.map(bus_audio, used), strict=True):
            for name in bus_skipped:
                if name not in skipped:
                    skipped.append(name)
            send(bus, x)
            if bus in keep:
                group_name = _GROUP.get(bus)
                hold(bus, x * ducking if group_name == "bass" else x * drums_gain if group_name == "drums" else x)
            target = sums[_GROUP[bus]] if bus in _GROUP else total
            target += x
    for group in ("drums", "bass", "reverb", "delay"):
        x = sums[group]
        if group == "bass":
            x = _run(chains.get("bass", ()), x, song, skipped) * ducking
        elif group == "drums" or np.any(x):
            x = _run(chains.get(group, ()), x, song, skipped) * _fader_gain(song.mix.get(group, 0.0))
        if group in ("drums", "bass"):
            send(group, x)
        if group in keep:
            hold(group, x)
        total += x.astype(np.float32)
    x = total.astype(float)
    if master:
        x = _run(chains.get("master", ()), x, song, skipped) * _fader_gain(song.mix.get("master", 0.0))
    return Mixdown(stereo(x), kept, list(dict.fromkeys(skipped)))
