"""Multitrack MIDI-to-FLP compiler with GM role mapping and Patch Mine auto-grafting.

Compiles any Standard MIDI File (SMF format 0 or 1) into a round-trip verified
FL Studio `.flp` project (fresh or copy-on-write enriched) with:
- Separate Channel Rack channels per populated MIDI track (and per channel for
  multi-channel format-0 / multi-channel tracks when `split_by_channel=True`)
- Dedicated named Patterns (`1..N`) and Playlist lanes (`1..N`)
- Exact project-tick note placement preserving mid-song meter changes
- Tempo & time-signature timeline markers plus explicit `time_sig_num`/`time_sig_den`
- GM program / channel-9 drum / track-name musical role classification with
  role-coded colors and sequential Mixer insert routing
- Optional Patch Mine `.fst`/`.flp` generator auto-grafting plus automatic
  installed FL Studio factory `.fst` grafting (`auto_graft_factory=True`) so
  compiled stock generators (`FPC`, `3x Osc`, `FLEX`) play audibly out of the box

Pure stdlib plus offline FLP modules. Never prints to stdout.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import flp_builder, flp_parser, midi_io

log = logging.getLogger(__name__)

# General MIDI Level 1 program names (0..127, 0-based).
_GM_PROGRAM_NAMES: tuple[str, ...] = (
    # 0..7 Piano
    "Acoustic Grand Piano", "Bright Acoustic Piano", "Electric Grand Piano", "Honky-tonk Piano",
    "Electric Piano 1", "Electric Piano 2", "Harpsichord", "Clavinet",
    # 8..15 Chromatic Percussion
    "Celesta", "Glockenspiel", "Music Box", "Vibraphone",
    "Marimba", "Xylophone", "Tubular Bells", "Dulcimer",
    # 16..23 Organ
    "Drawbar Organ", "Percussive Organ", "Rock Organ", "Church Organ",
    "Reed Organ", "Accordion", "Harmonica", "Tango Accordion",
    # 24..31 Guitar
    "Acoustic Guitar (nylon)", "Acoustic Guitar (steel)", "Electric Guitar (jazz)", "Electric Guitar (clean)",
    "Electric Guitar (muted)", "Overdriven Guitar", "Distortion Guitar", "Guitar Harmonics",
    # 32..39 Bass
    "Acoustic Bass", "Electric Bass (finger)", "Electric Bass (pick)", "Fretless Bass",
    "Slap Bass 1", "Slap Bass 2", "Synth Bass 1", "Synth Bass 2",
    # 40..47 Strings
    "Violin", "Viola", "Cello", "Contrabass",
    "Tremolo Strings", "Pizzicato Strings", "Orchestral Harp", "Timpani",
    # 48..55 Ensemble
    "String Ensemble 1", "String Ensemble 2", "SynthStrings 1", "SynthStrings 2",
    "Choir Aahs", "Voice Oohs", "Synth Voice", "Orchestra Hit",
    # 56..63 Brass
    "Trumpet", "Trombone", "Tuba", "Muted Trumpet",
    "French Horn", "Brass Section", "SynthBrass 1", "SynthBrass 2",
    # 64..71 Reed
    "Soprano Sax", "Alto Sax", "Tenor Sax", "Baritone Sax",
    "Oboe", "English Horn", "Bassoon", "Clarinet",
    # 72..79 Pipe
    "Piccolo", "Flute", "Recorder", "Pan Flute",
    "Blown Bottle", "Shakuhachi", "Whistle", "Ocarina",
    # 80..87 Synth Lead
    "Lead 1 (square)", "Lead 2 (sawtooth)", "Lead 3 (calliope)", "Lead 4 (chiff)",
    "Lead 5 (charang)", "Lead 6 (voice)", "Lead 7 (fifths)", "Lead 8 (bass + lead)",
    # 88..95 Synth Pad
    "Pad 1 (new age)", "Pad 2 (warm)", "Pad 3 (polysynth)", "Pad 4 (choir)",
    "Pad 5 (bowed)", "Pad 6 (metallic)", "Pad 7 (halo)", "Pad 8 (sweep)",
    # 96..103 Synth Effects
    "FX 1 (rain)", "FX 2 (soundtrack)", "FX 3 (crystal)", "FX 4 (atmosphere)",
    "FX 5 (brightness)", "FX 6 (goblins)", "FX 7 (echoes)", "FX 8 (sci-fi)",
    # 104..111 Ethnic
    "Sitar", "Banjo", "Shamisen", "Koto",
    "Kalimba", "Bagpipe", "Fiddle", "Shanai",
    # 112..119 Percussive
    "Tinkle Bell", "Agogo", "Steel Drums", "Woodblock",
    "Taiko Drum", "Melodic Tom", "Synth Drum", "Reverse Cymbal",
    # 120..127 Sound Effects
    "Guitar Fret Noise", "Breath Noise", "Seashore", "Bird Tweet",
    "Telephone Ring", "Helicopter", "Applause", "Gunshot",
)

ROLE_COLORS: dict[str, str] = {
    "drums": "#F08C28",
    "bass": "#9858E0",
    "piano": "#4480E8",
    "keys": "#4480E8",
    "synth": "#30B8E0",
    "lead": "#E04040",
    "pad": "#28A898",
    "strings": "#E6C838",
    "guitar": "#48B858",
    "brass": "#E07030",
    "pluck": "#60C8A8",
    "vocal": "#E058A8",
    "fx": "#707880",
}

ROLE_STOCK_PLUGINS: dict[str, str] = {
    "drums": "FPC",
    "bass": "3x Osc",
    "piano": "FLEX",
    "keys": "FLEX",
    "synth": "3x Osc",
    "lead": "3x Osc",
    "pad": "FLEX",
    "strings": "FLEX",
    "guitar": "FLEX",
    "brass": "FLEX",
    "pluck": "FLEX",
    "vocal": "FLEX",
    "fx": "3x Osc",
}

# Ordered (query, patch_mine_role) lookup chain for each musical role.
_PATCH_MINE_QUERIES: dict[str, tuple[tuple[str, str | None], ...]] = {
    "drums": (("", "drums"),),
    "bass": (("", "bass"), ("", "808")),
    "piano": (("piano", None), ("", "keys")),
    "keys": (("", "keys"), ("piano", None)),
    "synth": (("", "synth"), ("", "lead")),
    "lead": (("", "lead"), ("", "synth")),
    "pad": (("", "pad"),),
    "strings": (("strings", None), ("", "pad")),
    "guitar": (("guitar", None), ("", "pluck")),
    "brass": (("brass", None), ("", "lead")),
    "pluck": (("", "pluck"), ("", "keys")),
    "vocal": (("", "vocal"), ("", "pad")),
    "fx": (("", "fx"), ("", "synth")),
}

_NAME_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern, re.IGNORECASE))
    for role, pattern in (
        ("bass", r"808|\bbass(?![\s_-]?drum)|\bsub\b|reese|boobass"),
        ("piano", r"piano|rhodes|wurli|\be-?piano\b|\bepiano\b|clav|harpsichord|fl keys"),
        ("keys", r"\bkeys?\b|\borgan\b|\be\.?p\b|accordion"),
        ("guitar", r"guitar|\bgtr\b|acoustic\s+gtr|electric\s+gtr"),
        ("strings", r"string|violin|viola|cello|contrabass|orchestr"),
        ("brass", r"brass|trumpet|trombone|tuba|\bhorns?\b|\bsax"),
        ("pad", r"\bpads?\b|atmos|ambien|drone|swell|texture"),
        ("pluck", r"pluck|marimba|vibra|kalimba|\bharps?\b|\bbells?\b|mallet|\barp\b|pizz"),
        ("vocal", r"vocal|\bvox\b|voice|choir|acap"),
        ("lead", r"\blead\b|melody|hook|\bsolo\b|flute|whistle|oboe|clarinet"),
        ("drums", r"drum|kick|\bkik\b|snare|\bsnr\b|\bclaps?\b|hi[\s_-]?hat|hihat|\bhats?\b|\bperc|\bcymbals?\b|\btoms?\b|\bfpc\b|\bkit\b"),
        ("fx", r"\bfx\b|\bsfx\b|riser|sweep|impact|noise|whoosh|sound\s*effect"),
        ("synth", r"synth|\bsaw\b|square|\bosc\b|polysynth"),
    )
)

_DEFAULT_INSERT_NAME_RE = re.compile(r"^(?:insert\s+\d+|current)$", re.IGNORECASE)

_FL_TS_DENOMINATORS = (2, 4, 8, 16)
_FL_MARKER_DENOMINATORS = (1, 2, 4, 8, 16, 32)
_MAX_MIXER_INSERT = 125


def gm_program_name(program: int | None) -> str | None:
    """Human-readable General MIDI instrument name for program 0..127."""
    if program is None or isinstance(program, bool) or not 0 <= int(program) <= 127:
        return None
    return _GM_PROGRAM_NAMES[int(program)]


def role_from_gm_program(program: int | None) -> str | None:
    """Map a General MIDI program number (0..127) to a musical role."""
    if program is None or isinstance(program, bool) or not 0 <= int(program) <= 127:
        return None
    p = int(program)
    if 0 <= p <= 7:
        return "piano"
    if 8 <= p <= 15:
        return "pluck"
    if 16 <= p <= 23:
        return "keys"
    if 24 <= p <= 31:
        return "guitar"
    if 32 <= p <= 39:
        return "bass"
    if 40 <= p <= 51:
        return "strings"
    if 52 <= p <= 54:
        return "vocal"
    if p == 55:
        return "strings"
    if 56 <= p <= 63:
        return "brass"
    if 64 <= p <= 79:
        return "lead"
    if 80 <= p <= 87:
        return "lead"
    if 88 <= p <= 95:
        return "pad"
    if 96 <= p <= 103:
        return "synth"
    if 104 <= p <= 111:
        return "pluck"
    if 112 <= p <= 119:
        return "drums"
    return "fx"


def infer_midi_track_role(
    *,
    name: str = "",
    program: int | None = None,
    is_drum: bool = False,
    notes: list[dict[str, Any]] | None = None,
) -> str:
    """Classify a MIDI track/voice into a musical role (`drums`, `bass`, `piano`, ...)."""
    if is_drum:
        return "drums"
    cleaned = (name or "").strip()
    if cleaned:
        for role, pattern in _NAME_ROLE_PATTERNS:
            if pattern.search(cleaned):
                return role
    prog_role = role_from_gm_program(program)
    if prog_role is not None:
        return prog_role
    if notes:
        pitches = sorted(int(n["midi"]) for n in notes)
        median_pitch = pitches[len(pitches) // 2]
        if median_pitch < 48:
            return "bass"
        if median_pitch >= 68:
            return "lead"
    return "synth"


def _normalize_fl_time_signature(num: int, den: int) -> tuple[int, int, str | None]:
    """Normalize a MIDI `(numerator, denominator)` into FL's project header bounds."""
    if 1 <= num <= 16 and den in _FL_TS_DENOMINATORS:
        return num, den, None
    # Try exact equivalent scaling first (e.g. 2/1 -> 4/2, 6/32 -> 3/16).
    n_try, d_try = num, den
    while d_try < 2 and n_try * 2 <= 16:
        n_try *= 2
        d_try *= 2
    while d_try > 16 and d_try % 2 == 0 and n_try % 2 == 0:
        n_try //= 2
        d_try //= 2
    if 1 <= n_try <= 16 and d_try in _FL_TS_DENOMINATORS:
        return n_try, d_try, (
            f"Normalized MIDI time signature {num}/{den} to equivalent FL signature {n_try}/{d_try}"
        )
    clamped_num = max(1, min(16, num))
    clamped_den = den if den in _FL_TS_DENOMINATORS else 4
    return clamped_num, clamped_den, (
        f"MIDI time signature {num}/{den} exceeds FL header limits (1..16 / 2,4,8,16); "
        f"using {clamped_num}/{clamped_den}"
    )


def _split_voices(parsed: dict[str, Any], *, split_by_channel: bool) -> list[dict[str, Any]]:
    """Extract populated voices from `read_midi_multitrack` output."""
    voices: list[dict[str, Any]] = []
    used_names: dict[str, int] = defaultdict(int)

    def _unique(base: str) -> str:
        clean = base.strip() or "MIDI Track"
        key = clean.casefold()
        used_names[key] += 1
        return clean if used_names[key] == 1 else f"{clean} {used_names[key]}"

    for track in parsed["tracks"]:
        notes = track.get("notes") or []
        if not notes:
            continue
        t_name = (track.get("name") or "").strip()
        ch_progs: dict[int, int] = dict(track.get("channel_programs") or {})
        channels: list[int] = list(track.get("channels") or [])

        if split_by_channel and len(channels) > 1:
            by_ch: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for n in notes:
                by_ch[int(n["channel"])].append(n)
            for midi_ch in sorted(by_ch):
                ch_notes = by_ch[midi_ch]
                is_drum = midi_ch == 9
                prog = ch_progs.get(midi_ch)
                gm_name = gm_program_name(prog)
                if is_drum:
                    base_name = f"{t_name} Drums" if t_name and "drum" not in t_name.lower() else (t_name or "Drums")
                elif gm_name:
                    base_name = gm_name
                elif t_name:
                    base_name = f"{t_name} (Ch {midi_ch + 1})"
                else:
                    base_name = f"Channel {midi_ch + 1}"
                voices.append({
                    "source_track_index": track["track_index"],
                    "name": _unique(base_name),
                    "midi_channels": [midi_ch],
                    "program": prog,
                    "is_drum": is_drum,
                    "notes": ch_notes,
                })
        else:
            is_drum = bool(track.get("is_drum"))
            prog = track.get("program")
            gm_name = gm_program_name(prog)
            if t_name:
                base_name = t_name
            elif is_drum:
                base_name = "Drums"
            elif gm_name:
                base_name = gm_name
            else:
                base_name = f"Track {track['track_index'] + 1}"
            voices.append({
                "source_track_index": track["track_index"],
                "name": _unique(base_name),
                "midi_channels": channels,
                "program": prog,
                "is_drum": is_drum,
                "notes": notes,
            })

    return voices


def _match_patch_mine(
    role: str,
    *,
    target_version: tuple[int, ...] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Find and extract a Patch Mine generator graft for `role`.

    Returns `(graft, match_meta, reason_if_unmatched)`.
    """
    from . import patch_mine

    queries = _PATCH_MINE_QUERIES.get(role, (("", role), ("", "synth")))
    no_index_hint: str | None = None

    for query_text, pm_role in queries:
        try:
            search = patch_mine.search_patches(query=query_text, kind="channel", role=pm_role, limit=10)
        except Exception as exc:  # noqa: BLE001 - corrupt/unavailable index must degrade cleanly
            return None, None, f"patch_mine search error: {exc}"
        if search.get("hint") and "no patch index" in str(search["hint"]).lower():
            no_index_hint = "Patch Mine index not built yet"
            break
        results = search.get("results") or []
        if not results:
            continue
        # Prefer standalone generator `.fst` presets over `.flp` channel rips.
        ordered = sorted(
            results,
            key=lambda r: (0 if r.get("source_kind") == "fst_generator" else 1, r.get("id", 0)),
        )
        for cand in ordered:
            try:
                eff_target = target_version if target_version is not None else patch_mine.DEFAULT_TARGET_VERSION
                graft = patch_mine.get_patch_graft(int(cand["id"]), target_version=eff_target)
            except Exception as exc:  # noqa: BLE001 - skip stale/incompatible candidates
                log.debug("Skipping Patch Mine candidate %s: %s", cand.get("id"), exc)
                continue
            return (
                graft,
                {
                    "patch_id": int(cand["id"]),
                    "patch_name": cand.get("name"),
                    "plugin": graft.get("plugin") or cand.get("plugin"),
                    "source_kind": cand.get("source_kind"),
                    "source_path": cand.get("source_path"),
                },
                None,
            )

    return None, None, no_index_hint or f"no indexed generator patch matched role {role!r}"


def _build_timeline_markers(
    tempo_map: list[dict[str, Any]],
    time_signature_map: list[dict[str, Any]],
    *,
    tick_scale: float,
    initial_bpm: float,
    ts_num: int,
    ts_den: int,
    warnings: list[str],
) -> list[dict[str, Any]]:
    """Build FL Playlist timeline markers for initial and mid-song tempo/meter changes."""
    tempo_by_tick: dict[int, dict[str, Any]] = {int(e["tick"]): e for e in tempo_map}
    meter_by_tick: dict[int, dict[str, Any]] = {int(e["tick"]): e for e in time_signature_map}
    all_ticks = sorted(set(tempo_by_tick) | set(meter_by_tick))

    markers: list[dict[str, Any]] = []
    for tick in all_ticks:
        fl_tick = int(round(tick * tick_scale))
        t_ev = tempo_by_tick.get(tick)
        m_ev = meter_by_tick.get(tick)
        bar_0 = float(m_ev["bar"] if m_ev is not None else t_ev["bar"])  # type: ignore[index]

        if tick == 0:
            marker: dict[str, Any] = {
                "name": f"Start ({round(initial_bpm, 2):g} BPM, {ts_num}/{ts_den})",
                "position_ticks": 0,
                "bar": 1.0,
                "numerator": ts_num,
                "denominator": ts_den,
            }
            markers.append(marker)
            continue

        parts: list[str] = []
        marker = {"position_ticks": fl_tick, "bar": round(bar_0 + 1.0, 4)}
        if t_ev is not None:
            parts.append(f"Tempo {round(float(t_ev['bpm']), 2):g} BPM")
        if m_ev is not None:
            num, den = int(m_ev["numerator"]), int(m_ev["denominator"])
            parts.append(f"{num}/{den}" if parts else f"Time Sig {num}/{den}")
            if 1 <= num <= 32 and den in _FL_MARKER_DENOMINATORS:
                marker["numerator"] = num
                marker["denominator"] = den
            else:
                warnings.append(
                    f"Mid-song time signature {num}/{den} at bar {bar_0 + 1.0:g} exceeds FL marker limits; "
                    "emitted as text marker only"
                )
        marker["name"] = " ".join(parts)
        markers.append(marker)
    return markers


def compile_midi_to_flp(
    midi_path: str | Path,
    output_path: str | Path,
    *,
    source_path: str | Path | None = None,
    patch_mine_match: bool = False,
    auto_graft_factory: bool = True,
    split_by_channel: bool = True,
    assign_mixer_tracks: bool = True,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compile a multitrack MIDI file into a round-trip verified FL Studio `.flp` project.

    Splits populated tracks (and optionally multi-channel tracks) into separate
    Channel Rack instruments, dedicated Patterns (`1..N`), dedicated Playlist lanes,
    role-coded colors, sequential Mixer inserts, tempo/time-signature markers, and
    explicit project `time_sig_num`/`time_sig_den`. When `auto_graft_factory=True`
    (default) and Patch Mine does not supply a patch, grafts installed FL Studio
    factory `.fst` states for stock generators so the compiled project plays audibly
    right out of the box. Never overwrites `source_path`.
    """
    midi_file = Path(midi_path).expanduser().resolve()
    out_file = Path(output_path).expanduser().resolve()
    if out_file.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")

    src_file: Path | None = None
    base_ch_offset = 0
    base_pat_offset = 0
    base_lane_offset = 0
    base_mixer_offset = 0
    fl_ppq = flp_builder._DEFAULT_PPQ
    target_version: tuple[int, ...] | None = (
        flp_builder.default_target_version() if source_path is None else None
    )

    if source_path is not None:
        src_file = Path(source_path).expanduser().resolve()
        if not src_file.is_file():
            raise ValueError(f"source_path not found: {src_file}")
        if src_file == out_file:
            raise ValueError("Refusing to overwrite source_path in place; choose a distinct output_path")
        base_info = flp_parser.inspect_flp(src_file)
        if not base_info.get("ok"):
            raise ValueError(f"source_path could not be parsed as an FLP: {base_info.get('error')}")
        fl_ppq = int(base_info.get("ppq") or fl_ppq)
        base_ch_offset = max((int(c["index"]) for c in base_info.get("channels") or []), default=-1) + 1
        base_pat_offset = max((int(p["index"]) for p in base_info.get("patterns") or []), default=0)
        arr0 = (base_info.get("arrangements") or [{}])[0]
        max_clip_lane = max(
            (int(c["track"]) for c in arr0.get("clips") or [] if isinstance(c.get("track"), int)),
            default=0,
        )
        max_named_lane = max(
            (int(t["index"]) for t in arr0.get("tracks") or [] if t.get("name")),
            default=0,
        )
        base_lane_offset = max(max_clip_lane, max_named_lane)

        occupied_inserts: set[int] = {
            int(c["mixer_track"])
            for c in base_info.get("channels") or []
            if isinstance(c.get("mixer_track"), int) and 1 <= int(c["mixer_track"]) <= _MAX_MIXER_INSERT
        }
        base_mixer_list = base_info.get("mixer_tracks") or []
        hidden_current = len(base_mixer_list) - 1 if len(base_mixer_list) >= 3 else -1
        for mt in base_mixer_list:
            mt_idx = mt.get("index")
            if not isinstance(mt_idx, int) or isinstance(mt_idx, bool):
                continue
            if mt_idx <= 0 or mt_idx == hidden_current or mt_idx > _MAX_MIXER_INSERT:
                continue
            mt_name = (mt.get("name") or "").strip()
            has_custom_name = bool(mt_name) and not _DEFAULT_INSERT_NAME_RE.match(mt_name)
            has_slots = bool(mt.get("slots"))
            if has_custom_name or has_slots:
                occupied_inserts.add(mt_idx)
        try:
            from . import flp_routing

            routing_info = flp_routing.decode_mixer_routing(src_file.read_bytes())
            r_track_count = int(routing_info.get("track_count") or 0)
            r_hidden = r_track_count - 1 if r_track_count >= 3 else -1
            for route in routing_info.get("routes") or []:
                r_src = int(route["src"])
                r_dst = int(route["dst"])
                is_default_master = (
                    r_dst == 0 and route.get("level") is None and not route.get("sidechain")
                )
                if not is_default_master:
                    if 1 <= r_src <= _MAX_MIXER_INSERT and r_src != r_hidden:
                        occupied_inserts.add(r_src)
                    if 1 <= r_dst <= _MAX_MIXER_INSERT and r_dst != r_hidden:
                        occupied_inserts.add(r_dst)
        except (ValueError, OSError):
            pass
        base_mixer_offset = max(occupied_inserts, default=0)
        ver_str = base_info.get("fl_version") or ""
        nums = tuple(int(v) for v in re.findall(r"\d+", ver_str)[:3])
        if nums:
            target_version = nums

    parsed = midi_io.read_midi_multitrack(midi_file)
    voices = _split_voices(parsed, split_by_channel=split_by_channel)
    if not voices:
        raise ValueError(f"MIDI file contains no notes to compile: {midi_file}")

    warnings: list[str] = []
    midi_ppq = int(parsed["ppq"])
    tick_scale = fl_ppq / float(midi_ppq)

    raw_bpm = float(parsed["initial_bpm"])
    initial_bpm = max(10.0, min(999.0, raw_bpm))
    if not math.isclose(initial_bpm, raw_bpm, rel_tol=1e-6):
        warnings.append(f"Initial MIDI BPM {raw_bpm:g} clamped to FL range ({initial_bpm:g} BPM)")

    init_meter = parsed["time_signature_map"][0]
    ts_num, ts_den, ts_warn = _normalize_fl_time_signature(
        int(init_meter["numerator"]),
        int(init_meter["denominator"]),
    )
    if ts_warn:
        warnings.append(ts_warn)

    init_ticks_per_bar = fl_ppq * ts_num * 4.0 / ts_den

    channel_specs: list[dict[str, Any]] = []
    channel_summaries: list[dict[str, Any]] = []
    pattern_specs: list[dict[str, Any]] = []
    pattern_summaries: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    placement_summaries: list[dict[str, Any]] = []
    track_names: dict[str, str] = {}
    mixer_tracks: dict[str, str] = {"0": "Master"} if assign_mixer_tracks else {}
    patch_mine_matches: list[dict[str, Any]] = []
    logged_no_index = False
    warned_mixer_limit = False

    for i, voice in enumerate(voices):
        ch_idx = base_ch_offset + i
        pat_idx = base_pat_offset + 1 + i
        lane_idx = base_lane_offset + 1 + i
        if pat_idx > 999:
            warnings.append(f"Skipping voice {voice['name']!r}: FL Studio supports at most 999 patterns")
            break
        if lane_idx > 500:
            warnings.append(f"Skipping voice {voice['name']!r}: FL Studio supports at most 500 Playlist lanes")
            break

        role = infer_midi_track_role(
            name=voice["name"],
            program=voice["program"],
            is_drum=voice["is_drum"],
            notes=voice["notes"],
        )
        color = ROLE_COLORS.get(role, "#30B8E0")
        stock_plugin = ROLE_STOCK_PLUGINS.get(role, "3x Osc")

        mixer_overflow = False
        if assign_mixer_tracks:
            cand_mixer = base_mixer_offset + 1 + i
            if cand_mixer <= _MAX_MIXER_INSERT:
                mixer_track: int | None = cand_mixer
                mixer_tracks[str(mixer_track)] = voice["name"]
            else:
                mixer_track = None
                mixer_overflow = True
                if not warned_mixer_limit:
                    warnings.append(
                        f"No free Mixer inserts remain past insert {_MAX_MIXER_INSERT}; "
                        "leaving remaining voices unrouted (mixer_track=None)."
                    )
                    warned_mixer_limit = True
        else:
            mixer_track = None

        matched = False
        factory_grafted = False
        factory_preset_path: str | None = None
        chosen_plugin = stock_plugin
        ch_spec: dict[str, Any] | None = None
        pm_entry: dict[str, Any] | None = None
        if patch_mine_match:
            graft, match_meta, reason = _match_patch_mine(role, target_version=target_version)
            if graft is not None and match_meta is not None:
                matched = True
                chosen_plugin = str(match_meta["plugin"] or stock_plugin)
                for w in graft.get("warnings") or ():
                    if isinstance(w, str) and w and w not in warnings:
                        warnings.append(w)
                ch_spec = {
                    "patch_graft": graft,
                    "name": voice["name"],
                    "color": color,
                }
                if mixer_track is not None:
                    ch_spec["mixer_track"] = mixer_track
                patch_mine_matches.append({
                    "channel_index": ch_idx,
                    "track_name": voice["name"],
                    "role": role,
                    "matched": True,
                    **match_meta,
                })
            else:
                pm_entry = {
                    "channel_index": ch_idx,
                    "track_name": voice["name"],
                    "role": role,
                    "matched": False,
                    "fallback_plugin": stock_plugin,
                    "reason": reason,
                }
                patch_mine_matches.append(pm_entry)
                if reason and "not built yet" in reason.lower() and not logged_no_index:
                    if auto_graft_factory:
                        warnings.append(
                            "Patch Mine index not found; trying installed FL Studio factory presets "
                            "for stock generators (FPC / 3x Osc / FLEX)."
                        )
                    else:
                        warnings.append(
                            "Patch Mine index not found and auto_graft_factory=False; bare stock "
                            "generators without .fst state will load silent in FL Studio 2026."
                        )
                    logged_no_index = True

        if ch_spec is None and auto_graft_factory:
            from . import factory_patches

            fg = factory_patches.load_factory_generator_graft(
                stock_plugin,
                role=role,
                character=role,
                target_version=target_version,
            )
            if fg is not None:
                factory_grafted = True
                factory_preset_path = str(fg["source_path"]) if fg.get("source_path") else None
                chosen_plugin = str(fg.get("plugin") or stock_plugin)
                for w in fg.get("warnings") or ():
                    if isinstance(w, str) and w and w not in warnings:
                        warnings.append(w)
                ch_spec = {
                    "patch_graft": fg,
                    "name": voice["name"],
                    "color": color,
                    "role": role,
                    "character": role,
                }
                if mixer_track is not None:
                    ch_spec["mixer_track"] = mixer_track
                if pm_entry is not None:
                    pm_entry["factory_grafted"] = True
                    pm_entry["factory_preset_path"] = factory_preset_path

        if ch_spec is None:
            ch_spec = {
                "name": voice["name"],
                "kind": "generator",
                "plugin": stock_plugin,
                "role": role,
                "character": role,
                "color": color,
            }
            if mixer_track is not None:
                ch_spec["mixer_track"] = mixer_track
            warnings.append(
                f"Channel '{voice['name']}' (generator '{stock_plugin}') has no .fst plugin state (ev 213) "
                "and will load silent in FL Studio 2026; ensure FL Studio factory presets are installed "
                "or index presets with Patch Mine (patch_mine_match=True)."
            )

        channel_specs.append(ch_spec)

        fl_notes: list[dict[str, Any]] = []
        max_end_tick = 0
        max_end_bar = 0.0
        for n in voice["notes"]:
            start_fl = int(round(int(n["start_tick"]) * tick_scale))
            end_fl = int(round((int(n["start_tick"]) + int(n["length_ticks"])) * tick_scale))
            length_fl = max(1, end_fl - start_fl)
            if start_fl + length_fl > max_end_tick:
                max_end_tick = start_fl + length_fl
            note_end_bar = float(n["start_bar"]) + float(n["length_bars"])
            if note_end_bar > max_end_bar:
                max_end_bar = note_end_bar
            fl_notes.append({
                "channel": ch_idx,
                "midi": int(n["midi"]),
                "position_ticks": start_fl,
                "length_ticks": length_fl,
                "velocity": round(max(0.01, min(1.0, float(n["velocity"]))), 4),
            })

        pattern_specs.append({
            "index": pat_idx,
            "name": voice["name"],
            "notes": fl_notes,
        })
        clip_len_ticks = max(fl_ppq, max_end_tick)
        placements.append({
            "pattern": pat_idx,
            "track": lane_idx,
            "position_ticks": 0,
            "length_ticks": clip_len_ticks,
        })
        track_names[str(lane_idx)] = voice["name"]

        channel_summaries.append({
            "index": ch_idx,
            "name": voice["name"],
            "role": role,
            "color": color,
            "plugin": chosen_plugin,
            "mixer_track": None if mixer_overflow else (mixer_track if mixer_track is not None else 0),
            "is_drum": voice["is_drum"],
            "midi_channels": voice["midi_channels"],
            "program": voice["program"],
            "note_count": len(fl_notes),
            "patch_mine_matched": matched,
            "factory_grafted": factory_grafted,
            "factory_preset_path": factory_preset_path,
        })
        pattern_summaries.append({
            "index": pat_idx,
            "name": voice["name"],
            "channel": ch_idx,
            "note_count": len(fl_notes),
        })
        placement_summaries.append({
            "pattern": pat_idx,
            "track": lane_idx,
            "position_ticks": 0,
            "length_ticks": clip_len_ticks,
            "start_bar": 1.0,
            "length_bars": round(max_end_bar if max_end_bar > 0 else clip_len_ticks / init_ticks_per_bar, 4),
        })

    markers = _build_timeline_markers(
        parsed["tempo_map"],
        parsed["time_signature_map"],
        tick_scale=tick_scale,
        initial_bpm=initial_bpm,
        ts_num=ts_num,
        ts_den=ts_den,
        warnings=warnings,
    )
    # Strip the informational `bar` key when `position_ticks` is present before passing to flp_builder.
    builder_markers = [
        {k: v for k, v in m.items() if k != "bar"}
        for m in markers
    ]

    build_res = flp_builder.build_flp(
        out_file,
        source_path=src_file,
        tempo=initial_bpm,
        ppq=fl_ppq,
        title=midi_file.stem if src_file is None else None,
        channels=channel_specs,
        patterns=pattern_specs,
        placements=placements,
        markers=builder_markers,
        track_names=track_names,
        mixer_tracks=mixer_tracks if (src_file is None and assign_mixer_tracks) else None,
        beats_per_bar=None,
        time_sig_num=ts_num,
        time_sig_den=ts_den,
        overwrite=overwrite,
        dry_run=dry_run,
        auto_graft_factory=False,
    )

    return {
        "ok": True,
        "dry_run": dry_run,
        "midi_path": str(midi_file),
        "source_path": str(src_file) if src_file is not None else None,
        "output_path": build_res["output_path"],
        "tempo": initial_bpm,
        "tempo_map": parsed["tempo_map"],
        "time_signature": [ts_num, ts_den],
        "time_signature_map": parsed["time_signature_map"],
        "total_bars": parsed["total_bars"],
        "ppq": fl_ppq,
        "channels": channel_summaries,
        "patterns": pattern_summaries,
        "placements": placement_summaries,
        "markers": markers,
        "track_names": track_names,
        "mixer_tracks": mixer_tracks,
        "patch_mine_matches": patch_mine_matches,
        "verified": build_res["verified"],
        "bytes": build_res["bytes"],
        "warnings": warnings,
    }


__all__ = [
    "ROLE_COLORS",
    "ROLE_STOCK_PLUGINS",
    "compile_midi_to_flp",
    "gm_program_name",
    "infer_midi_track_role",
    "role_from_gm_program",
]
