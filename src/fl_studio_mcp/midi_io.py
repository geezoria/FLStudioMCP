"""Read and write Standard MIDI Files with the Python standard library."""

from __future__ import annotations

import math
import os
import re
import stat
import struct
from bisect import bisect_right
from collections import defaultdict, deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from ._bounded_io import read_bounded

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_EVENTS = 250_000
MAX_NOTES = 50_000
_MIDI_DENOMINATORS = (1, 2, 4, 8, 16, 32, 64, 128)


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, length):
        end = self.pos + length
        if end > len(self.data):
            raise ValueError("Unexpected end of MIDI data")
        result = self.data[self.pos:end]
        self.pos = end
        return result

    def byte(self):
        return self.take(1)[0]

    def vlq(self):
        value = 0
        for _ in range(4):
            byte = self.byte()
            value = (value << 7) | (byte & 0x7f)
            if byte < 0x80:
                return value
        raise ValueError("MIDI variable-length quantity exceeds four bytes")

    def chunk(self):
        name, size = struct.unpack(">4sI", self.take(8))
        return name, self.take(size)


def _read_track(data, index, event_budget, note_budget):
    reader = _Reader(data)
    name = None
    active = defaultdict(deque)
    notes, tempos, meters = [], [], []
    tick, running = 0, None
    while reader.pos < len(data):
        if event_budget == 0:
            raise ValueError(f"MIDI exceeds the {MAX_EVENTS:,} event limit")
        event_budget -= 1
        tick += reader.vlq()
        status = reader.byte()
        if status < 0x80:
            if running is None:
                raise ValueError("MIDI data byte without running status")
            reader.pos -= 1
            status = running
        if status < 0xf0:
            running = status
            kind = status >> 4
            channel = status & 0xf
            args = reader.take(1 if kind in (0xc, 0xd) else 2)
            if any(value >= 0x80 for value in args):
                raise ValueError("Invalid MIDI channel event data")
            if kind in (0x8, 0x9):
                pitch, velocity = args
                key = (channel, pitch)
                if kind == 0x9 and velocity:
                    active[key].append((tick, velocity, reader.pos))
                elif active.get(key):
                    if len(notes) == note_budget:
                        raise ValueError(f"MIDI exceeds the {MAX_NOTES:,} note limit")
                    start, attack, order = active[key].popleft()
                    notes.append((start, index, order, tick, channel, pitch, attack))
            continue

        running = None
        if status in (0xf0, 0xf7):
            reader.take(reader.vlq())
            continue
        if status != 0xff:
            raise ValueError(f"Unsupported MIDI event status 0x{status:02x}")
        kind = reader.byte()
        payload = reader.take(reader.vlq())
        if kind == 0x2f:
            if payload or reader.pos != len(data):
                raise ValueError("Invalid MIDI End of Track event")
            return {"index": index, "name": name or "", "note_count": len(notes)}, notes, tempos, meters, event_budget
        if kind == 0x03 and name is None:
            name = bytes(payload).decode("utf-8", "replace")
        elif kind == 0x51:
            if len(payload) != 3:
                raise ValueError("Invalid MIDI Set Tempo event")
            tempo = int.from_bytes(payload, "big")
            if not tempo:
                raise ValueError("Invalid MIDI Set Tempo event")
            tempos.append((tick, tempo))
        elif kind == 0x58:
            if len(payload) < 4 or not payload[0] or payload[1] > 7:
                raise ValueError("Invalid MIDI Time Signature event")
            meters.append((tick, (payload[0], 1 << payload[1])))
    raise ValueError("MIDI track is missing its End of Track event")


def _read_file(path):
    path = Path(path).expanduser()
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("MIDI input must be a regular file")
    # Nonblocking open avoids waiting on a FIFO swapped in after the path check.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError("MIDI input must be a regular file")
        if opened.st_size > MAX_FILE_BYTES:
            raise ValueError(f"MIDI exceeds the {MAX_FILE_BYTES:,} byte file size limit")
        data = read_bounded(stream, MAX_FILE_BYTES, opened.st_size)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"MIDI exceeds the {MAX_FILE_BYTES:,} byte file size limit")
    return data


def read_midi(path, track=None, channel_filter=None, offset_bars=0.0, max_bars=None):
    """Read SMF 0/1 notes using the first tempo and meter in chronological order.

    Apply a signed bar offset, then intersect notes with the interval [0, max_bars).
    Track summaries count all completed notes before filtering. Track and channel
    filters are zero-based. Unpaired notes are ignored.
    """
    offset_bars = _finite(offset_bars, "offset_bars")
    if max_bars is not None and _finite(max_bars, "max_bars") <= 0:
        raise ValueError("max_bars must be positive")
    if channel_filter is not None and (type(channel_filter) is not int or not 0 <= channel_filter <= 15):
        raise ValueError("MIDI channel_filter must be 0..15")

    reader = _Reader(_read_file(path))
    name, header = reader.chunk()
    if name != b"MThd" or len(header) < 6:
        raise ValueError("Invalid MIDI header: expected an MThd chunk")
    fmt, count, ppq = struct.unpack_from(">HHH", header)
    if fmt not in (0, 1):
        raise ValueError(f"Unsupported MIDI format {fmt}; expected format 0 or 1")
    if not count or (fmt == 0 and count != 1):
        raise ValueError("Invalid MIDI header track count")
    if ppq & 0x8000:
        raise ValueError("MIDI SMPTE time division is unsupported; expected PPQ")
    if not ppq:
        raise ValueError("MIDI PPQ must be positive")
    if track is not None and (type(track) is not int or not 0 <= track < count):
        raise ValueError(f"MIDI track index must be 0..{count - 1}")

    tracks, raw_notes, tempos, meters = [], [], [], []
    event_budget, note_budget = MAX_EVENTS, MAX_NOTES
    while reader.pos < len(reader.data):
        name, data = reader.chunk()
        if name != b"MTrk":
            continue
        index = len(tracks)
        try:
            summary, notes, track_tempos, track_meters, event_budget = _read_track(
                data, index, event_budget, note_budget)
        except ValueError as exc:
            raise ValueError(f"MIDI track {index}: {exc}") from exc
        tracks.append(summary)
        note_budget -= len(notes)
        if track is None or index == track:
            raw_notes.extend(notes)
        tempos.extend(track_tempos)
        meters.extend(track_meters)
    if len(tracks) != count:
        raise ValueError(f"MIDI header declares {count} tracks, found {len(tracks)}")

    tempo = min(tempos, key=lambda event: event[0], default=(0, 500_000))[1]
    meter = min(meters, key=lambda event: event[0], default=(0, (4, 4)))[1]
    bar = ppq * meter[0] * 4 / meter[1]
    notes = []
    for start, _, _, end, channel, pitch, velocity in sorted(raw_notes):
        if channel_filter is not None and channel != channel_filter:
            continue
        low = max(0.0, start / bar + offset_bars)
        high = end / bar + offset_bars
        if max_bars is not None:
            high = min(high, max_bars)
        if high > low:
            notes.append({"midi": pitch, "time_bars": low,
                          "duration_bars": high - low, "velocity": velocity / 127, "color": channel})
    return {"notes": notes, "tracks": tracks, "bpm": 60_000_000 / tempo,
            "time_signature": meter, "ppq": ppq, "format": fmt}


_CAPTURED_CCS = frozenset({1, 7, 11})


def _read_track_multitrack(data, index: int, event_budget: int, note_budget: int):
    """Parse one SMF MTrk chunk capturing notes, tempos, meters, CC1/CC7/CC11, track name, and program changes."""
    reader = _Reader(data)
    name = None
    active = defaultdict(deque)
    notes: list[tuple[int, int, int, int, int, int]] = []
    tempos: list[tuple[int, int, int, int]] = []
    meters: list[tuple[int, int, int, tuple[int, int]]] = []
    control_changes: list[tuple[int, int, int, int, int]] = []
    channel_programs: dict[int, int] = {}
    first_program: int | None = None
    tick, running, order = 0, None, 0
    while reader.pos < len(data):
        if event_budget == 0:
            raise ValueError(f"MIDI exceeds the {MAX_EVENTS:,} event limit")
        event_budget -= 1
        order += 1
        tick += reader.vlq()
        status = reader.byte()
        if status < 0x80:
            if running is None:
                raise ValueError("MIDI data byte without running status")
            reader.pos -= 1
            status = running
        if status < 0xf0:
            running = status
            kind = status >> 4
            channel = status & 0xf
            args = reader.take(1 if kind in (0xc, 0xd) else 2)
            if any(value >= 0x80 for value in args):
                raise ValueError("Invalid MIDI channel event data")
            if kind == 0xb:
                controller, value = int(args[0]), int(args[1])
                if controller in _CAPTURED_CCS:
                    control_changes.append((tick, order, channel, controller, value))
            elif kind == 0xc:
                prog = int(args[0])
                if channel not in channel_programs:
                    channel_programs[channel] = prog
                if first_program is None:
                    first_program = prog
            elif kind in (0x8, 0x9):
                pitch, velocity = int(args[0]), int(args[1])
                key = (channel, pitch)
                if kind == 0x9 and velocity:
                    active[key].append((tick, velocity, order))
                elif active.get(key):
                    if len(notes) == note_budget:
                        raise ValueError(f"MIDI exceeds the {MAX_NOTES:,} note limit")
                    start, attack, start_order = active[key].popleft()
                    notes.append((start, start_order, tick, channel, pitch, attack))
            continue

        running = None
        if status in (0xf0, 0xf7):
            reader.take(reader.vlq())
            continue
        if status != 0xff:
            raise ValueError(f"Unsupported MIDI event status 0x{status:02x}")
        kind = reader.byte()
        payload = reader.take(reader.vlq())
        if kind == 0x2f:
            if payload or reader.pos != len(data):
                raise ValueError("Invalid MIDI End of Track event")
            return (
                {
                    "track_index": index,
                    "name": name or "",
                    "channel_programs": channel_programs,
                    "first_program": first_program,
                    "control_changes": control_changes,
                },
                notes,
                tempos,
                meters,
                event_budget,
            )
        if kind == 0x03 and name is None:
            name = bytes(payload).decode("utf-8", "replace")
        elif kind == 0x51:
            if len(payload) != 3:
                raise ValueError("Invalid MIDI Set Tempo event")
            tempo = int.from_bytes(payload, "big")
            if not tempo:
                raise ValueError("Invalid MIDI Set Tempo event")
            tempos.append((tick, index, order, tempo))
        elif kind == 0x58:
            if len(payload) < 4 or not payload[0] or payload[1] > 7:
                raise ValueError("Invalid MIDI Time Signature event")
            meters.append((tick, index, order, (int(payload[0]), 1 << int(payload[1]))))
    raise ValueError("MIDI track is missing its End of Track event")


def _build_meter_timeline(
    ppq: int,
    raw_meters: list[tuple[int, int, int, tuple[int, int]]],
):
    """Build piecewise-linear tick -> bar converter and `time_signature_map`."""
    collapsed: dict[int, tuple[int, int]] = {}
    for tick, _track_idx, _order, meter in sorted(raw_meters):
        collapsed[tick] = meter
    if 0 not in collapsed:
        collapsed[0] = (4, 4)

    seg_ticks: list[int] = []
    seg_bars: list[float] = []
    seg_tpb: list[float] = []
    time_signature_map: list[dict[str, Any]] = []

    for tick in sorted(collapsed):
        num, den = collapsed[tick]
        if not seg_ticks:
            bar = 0.0
        else:
            bar = seg_bars[-1] + (tick - seg_ticks[-1]) / seg_tpb[-1]
        tpb = ppq * num * 4.0 / den
        seg_ticks.append(tick)
        seg_bars.append(bar)
        seg_tpb.append(tpb)
        time_signature_map.append({
            "tick": int(tick),
            "bar": float(bar),
            "numerator": int(num),
            "denominator": int(den),
        })

    def tick_to_bar(tick: int) -> float:
        idx = bisect_right(seg_ticks, tick) - 1
        if idx < 0:
            idx = 0
        return seg_bars[idx] + (tick - seg_ticks[idx]) / seg_tpb[idx]

    return time_signature_map, tick_to_bar


def read_midi_multitrack(path: str | Path) -> dict[str, Any]:
    """Parse an SMF format 0 or 1 file preserving all tracks, tempo map, and time-signature map.

    Properly converts ticks to 0-based musical bars across mid-song time-signature
    changes (including 3/4, 6/8, 7/8, 5/4, etc.) and tempo changes.
    """
    reader = _Reader(_read_file(path))
    name, header = reader.chunk()
    if name != b"MThd" or len(header) < 6:
        raise ValueError("Invalid MIDI header: expected an MThd chunk")
    fmt, count, ppq = struct.unpack_from(">HHH", header)
    if fmt not in (0, 1):
        raise ValueError(f"Unsupported MIDI format {fmt}; expected format 0 or 1")
    if not count or (fmt == 0 and count != 1):
        raise ValueError("Invalid MIDI header track count")
    if ppq & 0x8000:
        raise ValueError("MIDI SMPTE time division is unsupported; expected PPQ")
    if not ppq:
        raise ValueError("MIDI PPQ must be positive")

    raw_tracks: list[tuple[dict[str, Any], list[tuple[int, int, int, int, int, int]]]] = []
    all_tempos: list[tuple[int, int, int, int]] = []
    all_meters: list[tuple[int, int, int, tuple[int, int]]] = []
    event_budget, note_budget = MAX_EVENTS, MAX_NOTES

    while reader.pos < len(reader.data):
        chunk_name, data = reader.chunk()
        if chunk_name != b"MTrk":
            continue
        index = len(raw_tracks)
        try:
            meta, notes, track_tempos, track_meters, event_budget = _read_track_multitrack(
                data, index, event_budget, note_budget,
            )
        except ValueError as exc:
            raise ValueError(f"MIDI track {index}: {exc}") from exc
        raw_tracks.append((meta, notes))
        note_budget -= len(notes)
        all_tempos.extend(track_tempos)
        all_meters.extend(track_meters)

    if len(raw_tracks) != count:
        raise ValueError(f"MIDI header declares {count} tracks, found {len(raw_tracks)}")

    time_signature_map, tick_to_bar = _build_meter_timeline(ppq, all_meters)

    collapsed_tempos: dict[int, int] = {}
    for tick, _track_idx, _order, tempo_us in sorted(all_tempos):
        collapsed_tempos[tick] = tempo_us
    if 0 not in collapsed_tempos:
        collapsed_tempos[0] = 500_000
    tempo_map: list[dict[str, Any]] = [
        {
            "tick": int(tick),
            "bar": float(tick_to_bar(tick)),
            "bpm": float(60_000_000 / tempo_us),
        }
        for tick, tempo_us in sorted(collapsed_tempos.items())
    ]
    initial_bpm = tempo_map[0]["bpm"]

    tracks_out: list[dict[str, Any]] = []
    max_end_bar = 0.0
    for meta, raw_notes in raw_tracks:
        track_notes: list[dict[str, Any]] = []
        for start_tick, _order, end_tick, channel, pitch, velocity in sorted(raw_notes):
            if end_tick <= start_tick:
                continue
            start_bar = tick_to_bar(start_tick)
            end_bar = tick_to_bar(end_tick)
            length_bars = end_bar - start_bar
            if length_bars <= 0.0:
                continue
            if end_bar > max_end_bar:
                max_end_bar = end_bar
            track_notes.append({
                "midi": pitch,
                "start_bar": start_bar,
                "length_bars": length_bars,
                "velocity": velocity / 127.0,
                "channel": channel,
                "start_tick": start_tick,
                "length_ticks": end_tick - start_tick,
            })

        channels = sorted({n["channel"] for n in track_notes})
        ch_programs: dict[int, int] = dict(meta["channel_programs"])
        is_drum = bool(channels) and channels == [9]
        primary_program: int | None = None
        if is_drum:
            primary_program = ch_programs.get(9)
        elif channels:
            for ch in channels:
                if ch != 9 and ch in ch_programs:
                    primary_program = ch_programs[ch]
                    break
            if primary_program is None:
                primary_program = meta["first_program"]
        else:
            primary_program = meta["first_program"]

        track_ccs: list[dict[str, Any]] = [
            {
                "tick": int(cc_tick),
                "bar": float(tick_to_bar(cc_tick)),
                "channel": int(cc_ch),
                "controller": int(cc_num),
                "value": int(cc_val),
                "normalized": round(cc_val / 127.0, 4),
            }
            for cc_tick, _cc_order, cc_ch, cc_num, cc_val in sorted(meta.get("control_changes") or ())
        ]

        tracks_out.append({
            "track_index": meta["track_index"],
            "name": meta["name"],
            "channels": channels,
            "program": primary_program,
            "channel_programs": ch_programs,
            "is_drum": is_drum,
            "note_count": len(track_notes),
            "notes": track_notes,
            "control_changes": track_ccs,
        })

    if max_end_bar == 0.0:
        max_end_bar = max(
            [0.0, *(e["bar"] for e in tempo_map), *(e["bar"] for e in time_signature_map)]
        )

    return {
        "format": fmt,
        "ppq": ppq,
        "initial_bpm": initial_bpm,
        "tempo_map": tempo_map,
        "time_signature_map": time_signature_map,
        "tracks": tracks_out,
        "total_bars": float(max_end_bar),
    }


def _finite(value, label):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _vlq(value):
    if not 0 <= value <= 0x0fff_ffff:
        raise ValueError("MIDI event length or delta exceeds the four-byte VLQ range")
    result = bytearray([value & 0x7f])
    value >>= 7
    while value:
        result.append((value & 0x7f) | 0x80)
        value >>= 7
    return bytes(reversed(result))


def _note_ticks(note, field, ppq, bar, default):
    if field + "_bars" in note:
        return _finite(note[field + "_bars"], field + "_bars") * bar
    return _finite(note.get(field, default), field) * ppq


def valid_time_signature(meter):
    if not isinstance(meter, (list, tuple)) or len(meter) != 2:
        return False
    num, den = meter
    return type(num) is int and 1 <= num <= 255 and type(den) is int and den in _MIDI_DENOMINATORS


def validate_output_path(output_path):
    path = Path(output_path).expanduser()
    raw = re.sub(r"^[/\\]{2}[?.][/\\]", "", str(path))
    raw = re.sub(r"^[A-Za-z]:", "", raw)
    for segment in re.split(r"[/\\]", raw):
        if ":" in segment:
            raise ValueError("MIDI destination cannot use an alternate data stream")
        stem = segment.split(".", 1)[0].rstrip(" ").upper()
        if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", stem):
            raise ValueError("MIDI destination cannot use a reserved Windows device name")
    if path.suffix.lower() not in (".mid", ".midi"):
        raise ValueError("MIDI destination must have a .mid or .midi extension")
    if path.is_dir():
        raise ValueError("MIDI destination must be a file path, not a directory")
    return path.absolute()


def write_midi(output_path, notes, bpm=120.0, time_signature=(4, 4),
               ppq=480, track_name="fLMCP Export", *, diagnostics=None):
    """Atomically write SMF format 0 and return its byte size.

    If provided, diagnostics receives the count of durations changed by FIFO pairing.
    """
    path = validate_output_path(output_path)
    if type(ppq) is not int or not 1 <= ppq <= 0x7fff:
        raise ValueError("MIDI PPQ must be an integer in 1..32767")
    if not valid_time_signature(time_signature):
        raise ValueError("MIDI time signature requires a numerator in 1..255 and a power-of-two denominator in 1..128")
    num, den = time_signature
    if _finite(bpm, "bpm") <= 0:
        raise ValueError("MIDI bpm must be positive")
    tempo = 60_000_000 / bpm
    if not 1 <= tempo <= 0xff_ffff:
        raise ValueError("MIDI bpm is outside the Set Tempo range")

    bar = ppq * num * 4 / den
    events = []
    spans = defaultdict(list)
    for note in notes:
        pitch = note.get("midi")
        if type(pitch) is not int or not 0 <= pitch <= 127:
            raise ValueError("MIDI note pitch must be an integer in 0..127")
        channel = note.get("color", 0)
        if type(channel) is not int or not 0 <= channel <= 15:
            raise ValueError("MIDI note color (channel) must be an integer in 0..15")
        start = _note_ticks(note, "time", ppq, bar, 0)
        duration = _note_ticks(note, "duration", ppq, bar, 1.0)
        if start < 0 or duration <= 0 or not math.isfinite(start + duration):
            raise ValueError("MIDI notes require a non-negative time and a positive, finite duration")
        first = round(start)
        last = max(first + 1, round(start + duration))
        velocity = _finite(note.get("velocity", 0.8), "velocity")
        if not 0 <= velocity <= 127:
            raise ValueError("MIDI note velocity must be in 0..127")
        attack = max(1, round(velocity * 127 if velocity <= 1 else velocity))
        events.extend(((first, 0x90 | channel, pitch, attack), (last, 0x80 | channel, pitch, 0)))
        if diagnostics is not None:
            spans[channel, pitch].append((first, last))

    label = track_name.encode("utf-8")
    track = bytearray(b"\x00\xff\x03" + _vlq(len(label)) + label)
    track.extend(b"\x00\xff\x51\x03" + round(tempo).to_bytes(3, "big"))
    track.extend(bytes((0, 0xff, 0x58, 4, num, den.bit_length() - 1, 24, 8)))
    previous = 0
    # Stable sorting preserves the onset order of simultaneous same-pitch notes.
    for tick, status, pitch, velocity in sorted(events, key=lambda event: event[:2]):
        track.extend(_vlq(tick - previous))
        track.extend((status, pitch, velocity))
        previous = tick
    track.extend(b"\x00\xff\x2f\x00")

    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, ppq, b"MTrk", len(track))
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header)
            stream.write(track)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if diagnostics is not None:
        changed = 0
        for group in spans.values():
            ends = [end for _, end in sorted(group, key=lambda span: span[0])]
            changed += sum(actual != intended for actual, intended in zip(sorted(ends), ends))
        diagnostics["overlap_affected_note_count"] = changed
        diagnostics["warnings"] = ([
            f"MIDI FIFO note-off pairing changes the durations of {changed} overlapping same-channel, same-pitch notes."
        ] if changed else [])
    return len(header) + len(track)
