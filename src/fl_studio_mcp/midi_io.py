"""Read and write Standard MIDI Files with the Python standard library."""

from __future__ import annotations

import math
import os
import struct
from collections import defaultdict, deque
from pathlib import Path
from tempfile import NamedTemporaryFile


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


def _read_track(data, index):
    reader = _Reader(data)
    name = None
    active = defaultdict(deque)
    notes, tempos, meters = [], [], []
    tick, running = 0, None
    while reader.pos < len(data):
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
            return {"index": index, "name": name or "", "note_count": len(notes)}, notes, tempos, meters
        if kind == 0x03 and name is None:
            name = bytes(payload).decode("utf-8", "replace")
        elif kind == 0x51:
            tempo = int.from_bytes(payload, "big")
            if len(payload) != 3 or not tempo:
                raise ValueError("Invalid MIDI Set Tempo event")
            tempos.append((tick, tempo))
        elif kind == 0x58:
            if len(payload) != 4 or not payload[0] or payload[1] > 7:
                raise ValueError("Invalid MIDI Time Signature event")
            meters.append((tick, (payload[0], 1 << payload[1])))
    raise ValueError("MIDI track is missing its End of Track event")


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

    reader = _Reader(Path(path).expanduser().read_bytes())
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
    while reader.pos < len(reader.data):
        name, data = reader.chunk()
        if name != b"MTrk":
            continue
        index = len(tracks)
        try:
            summary, notes, track_tempos, track_meters = _read_track(data, index)
        except ValueError as exc:
            raise ValueError(f"MIDI track {index}: {exc}") from exc
        tracks.append(summary)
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
                          "duration_bars": high - low, "velocity": velocity / 127})
    return {"notes": notes, "tracks": tracks, "bpm": 60_000_000 / tempo,
            "time_signature": meter, "ppq": ppq, "format": fmt}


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


def write_midi(output_path, notes, bpm=120.0, time_signature=(4, 4),
               ppq=480, track_name="fLMCP Export"):
    """Atomically write a single-track SMF format 0 file and return its byte size."""
    if type(ppq) is not int or not 1 <= ppq <= 0x7fff:
        raise ValueError("MIDI PPQ must be an integer in 1..32767")
    num, den = time_signature
    if type(num) is not int or not 1 <= num <= 255 or type(den) is not int or den not in (
            1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("MIDI time signature requires a numerator in 1..255 and a power-of-two denominator in 1..128")
    if _finite(bpm, "bpm") <= 0:
        raise ValueError("MIDI bpm must be positive")
    tempo = 60_000_000 / bpm
    if not 1 <= tempo <= 0xff_ffff:
        raise ValueError("MIDI bpm is outside the Set Tempo range")

    bar = ppq * num * 4 / den
    events = []
    for note in notes:
        pitch = note.get("midi")
        if type(pitch) is not int or not 0 <= pitch <= 127:
            raise ValueError("MIDI note pitch must be an integer in 0..127")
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
        events.extend(((first, 0x90, pitch, attack), (last, 0x80, pitch, 0)))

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

    path = Path(output_path).expanduser()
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
    return len(header) + len(track)
