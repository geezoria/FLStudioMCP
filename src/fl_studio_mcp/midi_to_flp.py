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
from .flp_writer._events import _paths_refer_to_same_file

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
    "percussion": "#D87828",
    "bass": "#9858E0",
    "piano": "#4480E8",
    "keys": "#4480E8",
    "synth": "#30B8E0",
    "lead": "#E04040",
    "pad": "#28A898",
    "strings": "#E6C838",
    "woodwinds": "#58C878",
    "guitar": "#48B858",
    "brass": "#E07030",
    "pluck": "#60C8A8",
    "vocal": "#E058A8",
    "fx": "#707880",
}

ROLE_STOCK_PLUGINS: dict[str, str] = {
    "drums": "FPC",
    "percussion": "Sytrus",
    "bass": "3x Osc",
    "piano": "FLEX",
    "keys": "FLEX",
    "synth": "3x Osc",
    "lead": "3x Osc",
    "pad": "FLEX",
    "strings": "Sytrus",
    "woodwinds": "Sytrus",
    "guitar": "FLEX",
    "brass": "Sytrus",
    "pluck": "Sytrus",
    "vocal": "Sytrus",
    "fx": "3x Osc",
}

_ORCHESTRAL_SYTRUS_ROLES: frozenset[str] = frozenset({
    "strings", "brass", "woodwinds", "percussion", "pluck", "vocal",
})

_ORCHESTRAL_BUS_BY_ROLE: dict[str, str] = {
    "strings": "Strings",
    "brass": "Brass",
    "woodwinds": "Woodwinds",
    "percussion": "Percussion",
    "drums": "Percussion",
    "vocal": "Choir",
}
_ORCHESTRAL_BUS_ORDER: tuple[str, ...] = ("Strings", "Brass", "Woodwinds", "Percussion", "Choir")

# Ordered (query, patch_mine_role) lookup chain for each musical role.
_PATCH_MINE_QUERIES: dict[str, tuple[tuple[str, str | None], ...]] = {
    "drums": (("", "drums"),),
    "percussion": (("timpani", None), ("perc", None), ("", "drums")),
    "bass": (("", "bass"), ("", "808")),
    "piano": (("piano", None), ("", "keys")),
    "keys": (("", "keys"), ("piano", None)),
    "synth": (("", "synth"), ("", "lead")),
    "lead": (("", "lead"), ("", "synth")),
    "pad": (("", "pad"),),
    "strings": (("strings", None), ("", "pad")),
    "woodwinds": (("flute", None), ("wind", None), ("", "lead")),
    "guitar": (("guitar", None), ("", "pluck")),
    "brass": (("brass", None), ("", "lead")),
    "pluck": (("", "pluck"), ("", "keys")),
    "vocal": (("", "vocal"), ("", "pad")),
    "fx": (("", "fx"), ("", "synth")),
}

_NAME_ROLE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (role, re.compile(pattern, re.IGNORECASE))
    for role, pattern in (
        # Check specific orchestral woodwinds, percussion, brass, and strings BEFORE generic
        # `bass` / `orchestr` so Contrabassoon, Orchestral Bass Drum, Bass Trombone, and
        # Double Bass / Contrabass never misclassify!
        ("woodwinds", r"\b(?:contrabassoons?|bassoons?|flutes?|piccolos?|oboes?|english\s+horn|clarinets?|woodwinds?|recorders?|pan\s+flute|shakuhachi|ocarina|fife|cor\s+anglais)\b"),
        ("percussion", r"\b(?:timpani|kettledrum|taiko|tubular\s+bells?|(?:orchestral|concert|symphonic)\s+bass[\s_-]?drums?|gran\s+cassa|orchestral\s+perc\w*|concert\s+perc\w*|glockenspiel|xylophone|celesta|gong|tam[\s_-]?tam|chimes?)\b"),
        ("brass", r"\b(?:brass|trumpets?|trombones?|tuba|french\s+horns?|horns?|sax\w*)\b"),
        ("strings", r"\b(?:double[\s_-]+bass|contra[\s_-]?bass|string[\s_-]+bass|upright[\s_-]+bass)\b|string|violin|viola|cello|orchestr"),
        ("pluck", r"pluck|marimba|vibra|\bharps?\b|kalimba|\bbells?\b|mallet|\barp\b|pizz"),
        ("bass", r"808|\bbass\b(?![\s_-]?drum)|\bsub\b|reese|boobass"),
        ("piano", r"piano|rhodes|wurli|\be-?piano\b|\bepiano\b|clav|harpsichord|fl keys"),
        ("keys", r"\bkeys?\b|\borgan\b|\be\.?p\b|accordion"),
        ("guitar", r"guitar|\bgtr\b|acoustic\s+gtr|electric\s+gtr"),
        ("pad", r"\bpads?\b|atmos|ambien|drone|swell|texture"),
        ("vocal", r"vocal|\bvox\b|voice|choir|acap|soprano|alto|tenor|baritone"),
        ("lead", r"\blead\b|melody|hook|\bsolo\b|whistle"),
        ("drums", r"drum|kick|\bkik\b|snare|\bsnr\b|\bclaps?\b|hi[\s_-]?hat|hihat|\bhats?\b|\bperc|\bcymbals?\b|\btoms?\b|\bfpc\b|\bkit\b"),
        ("fx", r"\bfx\b|\bsfx\b|riser|sweep|impact|noise|whoosh|sound\s*effect"),
        ("synth", r"synth|\bsaw\b|square|\bosc\b|polysynth"),
    )
)

_DEFAULT_INSERT_NAME_RE = re.compile(r"^(?:insert\s+\d+|current)$", re.IGNORECASE)

_FL_TS_DENOMINATORS = (2, 4, 8, 16)
_FL_MARKER_DENOMINATORS = (1, 2, 4, 8, 16, 32)
_MAX_MIXER_INSERT = 125
_MAX_MIXER_INSERT_DYNAMIC = 500
_FL_CHAN_VOL_UNITY = 10000.0 / 12800.0  # 0.78125 = 0 dB default FL channel rack volume

_VOICE_INSTRUMENT_TOKENS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(rx, re.IGNORECASE), hints)
    for rx, hints in (
        (r"violin", ("violin", "string")),
        (r"viola", ("violin", "cello", "string")),
        (r"cello", ("cello", "string")),
        (r"\b(?:double[\s_-]+bass|contra[\s_-]?bass|upright[\s_-]+bass)\b", ("cello", "string", "bass")),
        (r"bassoon|contrabassoon", ("bassoon", "wind", "flute")),
        (r"piccolo|flute|recorder", ("flute", "pan flute", "wind")),
        (r"oboe|english\s+horn|clarinet", ("flute", "wind", "pan flute")),
        (r"trumpet", ("trumpet", "brass")),
        (r"french\s+horn|\bhorn", ("brass", "synhornz", "horn")),
        (r"trombone|tuba", ("brass", "trumpet", "horn")),
        (r"timpani|kettledrum", ("timpani", "percussion")),
        (r"harp", ("harp", "pluck", "mallet")),
        (r"celesta|glockenspiel|bell", ("celesta", "glocken", "bell")),
        (r"marimba|xylophone|vibra", ("marimba", "mallet", "pluck")),
        (r"choir|vocal|vox|voice", ("choir", "pad", "string")),
        (r"organ", ("organ", "hammond", "drawbar")),
    )
)


def bpm_to_fl_tempo_auto(bpm: float) -> float:
    """Convert BPM to FL Studio's verified `ev 227` (`target={'kind': 'tempo'}`) normalized 0..1 value."""
    return max(0.0, min(1.0, (float(bpm) - 10.0) / 512.0))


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
    if 40 <= p <= 45:
        return "strings"
    if p == 46:
        return "pluck"
    if p == 47:
        return "percussion"
    if 48 <= p <= 51:
        return "strings"
    if 52 <= p <= 54:
        return "vocal"
    if p == 55:
        return "strings"
    if 56 <= p <= 63:
        return "brass"
    if 64 <= p <= 79:
        return "woodwinds"
    if 80 <= p <= 87:
        return "lead"
    if 88 <= p <= 95:
        return "pad"
    if 96 <= p <= 103:
        return "synth"
    if 104 <= p <= 111:
        return "pluck"
    if 112 <= p <= 119:
        return "percussion"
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
        track_ccs: list[dict[str, Any]] = list(track.get("control_changes") or [])

        if split_by_channel and len(channels) > 1:
            by_ch: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for n in notes:
                by_ch[int(n["channel"])].append(n)
            cc_by_ch: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for cc in track_ccs:
                cc_by_ch[int(cc["channel"])].append(cc)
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
                    "control_changes": cc_by_ch.get(midi_ch, []),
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
                "control_changes": track_ccs,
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
            # Header ev 17 / ev 18 already encodes (ts_num, ts_den) with clock-scaled FLhd.ppq;
            # emitting a redundant bar-0 ev 34=16 marker slows FL Studio 2026 down 4x on /16 meters.
            marker: dict[str, Any] = {
                "name": f"Start ({round(initial_bpm, 2):g} BPM, {ts_num}/{ts_den})",
                "position_ticks": 0,
                "bar": 1.0,
            }
            if ts_den != 16:
                marker["numerator"] = ts_num
                marker["denominator"] = ts_den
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


def _select_factory_graft_for_voice(
    voice: dict[str, Any],
    *,
    role: str,
    stock_plugin: str,
    target_version: tuple[int, ...] | None,
    allow_version_bump: bool,
    used_paths: set[str],
) -> dict[str, Any] | None:
    """Pick a distinct, instrument-matched FL factory generator graft without dumping everything on bare System/FLEX.fst."""
    from . import factory_patches

    label_hay = f"{voice.get('name') or ''} {gm_program_name(voice.get('program')) or ''}".strip()
    extra_hints: list[str] = []
    for rx, hints in _VOICE_INSTRUMENT_TOKENS:
        if rx.search(label_hay):
            for h in hints:
                if h not in extra_hints:
                    extra_hints.append(h)

    if role in _ORCHESTRAL_SYTRUS_ROLES or stock_plugin == "Sytrus":
        queries: list[str] = [*extra_hints, role]
        if role == "woodwinds":
            queries.extend(("flute", "wind"))
        elif role == "percussion":
            queries.extend(("timpani", "percussion", "mallet"))
        elif role == "strings":
            queries.extend(("cello", "violin", "string"))
        elif role == "brass":
            queries.extend(("brass", "trumpet"))
        elif role == "pluck":
            queries.extend(("harp", "pluck", "mallet"))
        elif role == "vocal":
            queries.extend(("choir", "pad"))

        tv_candidates: list[tuple[int, ...] | None] = [target_version]
        if allow_version_bump and target_version != (26, 99, 99):
            tv_candidates.append((26, 99, 99))

        seen_q: set[str] = set()
        candidates: list[Path] = []
        for q in queries:
            q_low = q.casefold()
            if q_low in seen_q:
                continue
            seen_q.add(q_low)
            for row in factory_patches.list_factory_presets("Sytrus", character=q, limit=12):
                raw_p = str(row.get("path") or "")
                if not raw_p or flp_builder._is_generic_init_fst_path(raw_p, "Sytrus"):
                    continue
                pth = Path(raw_p)
                if pth not in candidates:
                    candidates.append(pth)

        # Prefer distinct presets not yet used by sibling sections in this compilation.
        ordered = [p for p in candidates if str(p).casefold() not in used_paths] + [
            p for p in candidates if str(p).casefold() in used_paths
        ]
        for cand in ordered[:16]:
            if not cand.is_file():
                continue
            for tv in tv_candidates:
                graft = factory_patches._extract_valid_graft(
                    cand,
                    target_version=tv,
                    compact_plugin="sytrus",
                )
                if graft is not None:
                    used_paths.add(str(cand).casefold())
                    return graft

    # Standard factory lookup for stock plugin (preserves FPC / 3x Osc / FLEX behavior).
    char_query = extra_hints[0] if extra_hints and role in _ORCHESTRAL_SYTRUS_ROLES else role
    fg = factory_patches.load_factory_generator_graft(
        stock_plugin,
        role=role,
        character=char_query,
        target_version=target_version,
    )
    if fg is None and stock_plugin == "Sytrus":
        fg = factory_patches.load_factory_generator_graft(
            "FLEX",
            role=role,
            character=role,
            target_version=target_version,
        )
    if fg is not None and fg.get("source_path"):
        used_paths.add(str(fg["source_path"]).casefold())
    return fg


def _build_tempo_automation_points(
    tempo_map: list[dict[str, Any]],
    *,
    midi_ppq: int,
    song_end_quarters: float,
) -> list[dict[str, Any]]:
    """Build hold-segmented `ev 234` points for FL Studio's `target={'kind': 'tempo'}` link."""
    ordered = sorted(tempo_map, key=lambda e: int(e["tick"]))
    points: list[dict[str, Any]] = []
    for entry in ordered:
        pos_q = max(0.0, float(entry["tick"]) / float(midi_ppq))
        val = round(bpm_to_fl_tempo_auto(float(entry["bpm"])), 6)
        if not points:
            if pos_q > 0.0:
                points.append({"position_beats": 0.0, "value": val, "mode": "hold"})
            points.append({"position_beats": pos_q, "value": val, "mode": "hold"})
        else:
            if pos_q <= points[-1]["position_beats"]:
                points[-1]["value"] = val
            else:
                points.append({"position_beats": pos_q, "value": val, "mode": "hold"})
    end_q = max(song_end_quarters, points[-1]["position_beats"] + 1.0)
    if end_q > points[-1]["position_beats"]:
        points.append({"position_beats": round(end_q, 6), "value": points[-1]["value"], "mode": "hold"})
    return points


def _build_cc_automation_points(
    cc_events: list[dict[str, Any]],
    *,
    midi_ppq: int,
    clip_end_quarters: float,
    value_scale: float = 1.0,
    default_start_val: float | None = None,
) -> list[dict[str, Any]]:
    """Build monotonic `ev 234` automation points from MIDI CC events (`0..127`)."""
    collapsed: dict[int, int] = {}
    for ev in cc_events:
        collapsed[int(ev["tick"])] = max(0, min(127, int(ev["value"])))
    if not collapsed:
        return []
    points: list[dict[str, Any]] = []
    for tick in sorted(collapsed):
        pos_q = max(0.0, float(tick) / float(midi_ppq))
        val = round(max(0.0, min(1.0, (collapsed[tick] / 127.0) * value_scale)), 6)
        if not points and pos_q > 0.0:
            start_v = val if default_start_val is None else round(max(0.0, min(1.0, default_start_val)), 6)
            points.append({"position_beats": 0.0, "value": start_v, "mode": "single_curve"})
        points.append({"position_beats": round(pos_q, 6), "value": val, "mode": "single_curve"})
    end_q = max(clip_end_quarters, points[-1]["position_beats"] + 0.25)
    if end_q > points[-1]["position_beats"]:
        points.append({"position_beats": round(end_q, 6), "value": points[-1]["value"], "mode": "single_curve"})
    return points


def compile_midi_to_flp(
    midi_path: str | Path,
    output_path: str | Path,
    *,
    source_path: str | Path | None = None,
    patch_mine_match: bool = False,
    auto_graft_factory: bool = True,
    split_by_channel: bool = True,
    assign_mixer_tracks: bool = True,
    automate_tempo: bool = False,
    automate_cc: bool = True,
    emit_expression_clips: bool = False,
    orchestral_buses: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compile a multitrack MIDI file into a round-trip verified FL Studio `.flp` project.

    Splits populated tracks (and optionally multi-channel tracks) into separate
    Channel Rack instruments, dedicated Patterns (`1..N`), dedicated Playlist lanes,
    role-coded colors, sequential Mixer inserts with headroom gain staging (`-6 dB`
    for ensemble/orchestral scores), tempo/time-signature markers, and explicit project
    `time_sig_num`/`time_sig_den` respecting FL Studio's `ev 18` binary clock law.
    When `automate_tempo=True` and the MIDI has mid-song tempo changes, compiles a
    real linked `ev 227` (`target={"kind": "tempo"}`) + `ev 234` automation clip.
    When `automate_cc=True`, compiles MIDI CC7 (Volume) events into linked
    `channel_volume` automation clips and reports extracted CC1/CC11 counts.
    When `orchestral_buses=True`, routes orchestral families (`Strings`, `Brass`,
    `Woodwinds`, `Percussion`, `Choir`) into dedicated section buses routed to Master.
    Never overwrites `source_path`.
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
    max_mixer_insert = _MAX_MIXER_INSERT_DYNAMIC
    src_existing_inserts: int | None = None
    insert_limit = max_mixer_insert

    if source_path is not None:
        src_file = Path(source_path).expanduser().resolve()
        if not src_file.is_file():
            raise ValueError(f"source_path not found: {src_file}")
        if _paths_refer_to_same_file(src_file, out_file):
            raise ValueError("Refusing to overwrite source_path in place; choose a distinct output_path")
        base_info = flp_parser.inspect_flp(src_file)
        if not base_info.get("ok"):
            raise ValueError(f"source_path could not be parsed as an FLP: {base_info.get('error')}")
        src_raw = flp_builder._read_flp_bytes(src_file)
        fl_ppq = max(1, int(round(flp_builder.effective_quarter_ppq(src_raw))))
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

        ver_str = base_info.get("fl_version") or ""
        nums = tuple(int(v) for v in re.findall(r"\d+", ver_str)[:3])
        if nums:
            target_version = nums
        base_mixer_list = base_info.get("mixer_tracks") or []
        is_dynamic_src = (target_version is not None and target_version >= (25, 0)) or len(base_mixer_list) > 127
        max_mixer_insert = _MAX_MIXER_INSERT_DYNAMIC if is_dynamic_src else _MAX_MIXER_INSERT
        if len(base_mixer_list) >= 3:
            # Master (0) + inserts (1..N) + trailing hidden Current (N+1) -> valid inserts are 1..N.
            src_existing_inserts = len(base_mixer_list) - 2
        elif len(base_mixer_list) == 2:
            src_existing_inserts = 1
        else:
            src_existing_inserts = 0
        insert_limit = min(max_mixer_insert, src_existing_inserts)

        occupied_inserts: set[int] = {
            int(c["mixer_track"])
            for c in base_info.get("channels") or []
            if isinstance(c.get("mixer_track"), int) and 1 <= int(c["mixer_track"]) <= insert_limit
        }
        hidden_current = len(base_mixer_list) - 1 if len(base_mixer_list) >= 3 else -1
        for mt in base_mixer_list:
            mt_idx = mt.get("index")
            if not isinstance(mt_idx, int) or isinstance(mt_idx, bool):
                continue
            if mt_idx <= 0 or mt_idx == hidden_current or mt_idx > insert_limit:
                continue
            mt_name = (mt.get("name") or "").strip()
            has_custom_name = bool(mt_name) and not _DEFAULT_INSERT_NAME_RE.match(mt_name)
            has_slots = bool(mt.get("slots"))
            if has_custom_name or has_slots:
                occupied_inserts.add(mt_idx)
        try:
            from . import flp_routing

            routing_info = flp_routing.decode_mixer_routing(src_raw)
            r_track_count = int(routing_info.get("track_count") or 0)
            r_hidden = r_track_count - 1 if r_track_count >= 3 else -1
            for route in routing_info.get("routes") or []:
                r_src = int(route["src"])
                r_dst = int(route["dst"])
                is_default_master = (
                    r_dst == 0 and route.get("level") is None and not route.get("sidechain")
                )
                if not is_default_master:
                    if 1 <= r_src <= insert_limit and r_src != r_hidden:
                        occupied_inserts.add(r_src)
                    if 1 <= r_dst <= insert_limit and r_dst != r_hidden:
                        occupied_inserts.add(r_dst)
        except (ValueError, OSError):
            pass
        base_mixer_offset = max(occupied_inserts, default=0)

    parsed = midi_io.read_midi_multitrack(midi_file)
    voices = _split_voices(parsed, split_by_channel=split_by_channel)
    if not voices:
        raise ValueError(f"MIDI file contains no notes to compile: {midi_file}")

    warnings: list[str] = []

    # Preflight available pattern IDs (1..999) and playlist lanes (1..max_playlist_lanes) BEFORE mutating anything.
    max_playlist_lanes = (
        199
        if (src_file is not None and target_version is not None and target_version < (12, 9, 1))
        else 500
    )
    avail_patterns = max(0, 999 - base_pat_offset)
    avail_lanes = max(0, max_playlist_lanes - base_lane_offset)
    voice_capacity = min(avail_patterns, avail_lanes)
    if voice_capacity <= 0:
        reasons: list[str] = []
        if avail_patterns <= 0:
            reasons.append(f"no free patterns remain (base_pat_offset={base_pat_offset}, max 999)")
        if avail_lanes <= 0:
            reasons.append(
                f"no free Playlist lanes remain (base_lane_offset={base_lane_offset}, max {max_playlist_lanes})"
            )
        raise ValueError(
            f"Cannot compile {len(voices)} MIDI voice(s) into project: {'; '.join(reasons)}"
        )

    omitted_voices: list[dict[str, Any]] = []
    if len(voices) > voice_capacity:
        reason_msg = (
            f"FL Studio supports at most 999 patterns (base_pat_offset={base_pat_offset})"
            if avail_patterns <= avail_lanes
            else f"FL Studio supports at most {max_playlist_lanes} Playlist lanes (base_lane_offset={base_lane_offset})"
        )
        for dropped in voices[voice_capacity:]:
            omitted_voices.append({
                "name": dropped["name"],
                "source_track_index": dropped["source_track_index"],
                "midi_channels": dropped["midi_channels"],
                "note_count": len(dropped["notes"]),
                "reason": reason_msg,
            })
            warnings.append(f"Skipping voice {dropped['name']!r}: {reason_msg}")
        voices = voices[:voice_capacity]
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

    # Headroom staging: -6 dB per track for 3-8 voice scores, gently deeper (-6..-8 dB) for 9-14+ tracks
    # so orchestral/multitrack MIDI builds preview cleanly below 0 dBFS without clipping.
    n_voices = len(voices)
    if n_voices >= 3:
        extra_trim = min(2.0, max(0.0, (n_voices - 8) * 0.35))
        headroom_db = round(-6.0 - extra_trim, 2)
    else:
        headroom_db = -3.0

    channel_specs: list[dict[str, Any]] = []
    channel_summaries: list[dict[str, Any]] = []
    pattern_specs: list[dict[str, Any]] = []
    pattern_summaries: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    placement_summaries: list[dict[str, Any]] = []
    track_names: dict[str, str] = {}
    mixer_tracks: dict[str, str] = {"0": "Master"} if assign_mixer_tracks else {}
    mixer_tracks_spec: dict[str, Any] = {"0": "Master"} if (src_file is None and assign_mixer_tracks) else {}
    patch_mine_matches: list[dict[str, Any]] = []
    used_factory_paths: set[str] = set()
    logged_no_index = False
    warned_mixer_limit = False
    max_song_end_tick = 0
    highest_lane_used = base_lane_offset
    highest_mixer_used = base_mixer_offset

    # Track per-voice metadata for CC automation and optional orchestral section buses.
    voice_compiled_meta: list[dict[str, Any]] = []

    for i, voice in enumerate(voices):
        ch_idx = base_ch_offset + i
        pat_idx = base_pat_offset + 1 + i
        lane_idx = base_lane_offset + 1 + i
        highest_lane_used = max(highest_lane_used, lane_idx)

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
            if 1 <= cand_mixer <= insert_limit:
                mixer_track: int | None = cand_mixer
                mixer_tracks[str(mixer_track)] = voice["name"]
                mixer_tracks_spec[str(mixer_track)] = {
                    "name": voice["name"],
                    "volume_db": headroom_db,
                }
                highest_mixer_used = max(highest_mixer_used, mixer_track)
            else:
                mixer_track = None
                mixer_overflow = True
                if not warned_mixer_limit:
                    warnings.append(
                        f"No free Mixer inserts remain past insert {insert_limit}; "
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
                            "for stock generators (FPC / 3x Osc / Sytrus / FLEX)."
                        )
                    else:
                        warnings.append(
                            "Patch Mine index not found and auto_graft_factory=False; bare stock "
                            "generators without .fst state will load silent in FL Studio 2026."
                        )
                    logged_no_index = True

        if ch_spec is None and auto_graft_factory:
            fg = _select_factory_graft_for_voice(
                voice,
                role=role,
                stock_plugin=stock_plugin,
                target_version=target_version,
                allow_version_bump=(src_file is None),
                used_paths=used_factory_paths,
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
        if clip_len_ticks > max_song_end_tick:
            max_song_end_tick = clip_len_ticks
        placements.append({
            "pattern": pat_idx,
            "track": lane_idx,
            "position_ticks": 0,
            "length_ticks": clip_len_ticks,
        })
        track_names[str(lane_idx)] = voice["name"]

        voice_ccs = list(voice.get("control_changes") or [])
        voice_compiled_meta.append({
            "channel_index": ch_idx,
            "name": voice["name"],
            "role": role,
            "color": color,
            "mixer_track": mixer_track,
            "clip_len_ticks": clip_len_ticks,
            "control_changes": voice_ccs,
        })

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

    # Optional orchestral section buses (Strings, Brass, Woodwinds, Percussion, Choir -> Master).
    mixer_routes: list[dict[str, Any]] | None = None
    bus_summary: dict[str, dict[str, Any]] = {}
    if orchestral_buses and assign_mixer_tracks:
        grouped_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for vm in voice_compiled_meta:
            mt = vm.get("mixer_track")
            bus_name = _ORCHESTRAL_BUS_BY_ROLE.get(vm["role"])
            if mt is not None and bus_name is not None:
                grouped_members[bus_name].append(vm)
        if grouped_members:
            routes_out: list[dict[str, Any]] = []
            bus_limit = insert_limit
            next_bus = highest_mixer_used + 1
            for bus_name in _ORCHESTRAL_BUS_ORDER:
                members = grouped_members.get(bus_name)
                if not members:
                    continue
                if next_bus > bus_limit:
                    warnings.append(
                        f"No free Mixer insert for orchestral bus '{bus_name}' past insert {bus_limit}."
                    )
                    break
                bus_idx = next_bus
                next_bus += 1
                highest_mixer_used = max(highest_mixer_used, bus_idx)
                bus_label = f"{bus_name} Bus"
                mixer_tracks[str(bus_idx)] = bus_label
                mixer_tracks_spec[str(bus_idx)] = {"name": bus_label, "volume_db": 0.0}
                member_tracks: list[int] = []
                for vm in members:
                    m_mt = int(vm["mixer_track"])
                    member_tracks.append(m_mt)
                    routes_out.append({"src": m_mt, "dst": 0, "enabled": False})
                    routes_out.append({"src": m_mt, "dst": bus_idx, "enabled": True, "level": 0.8})
                routes_out.append({"src": bus_idx, "dst": 0, "enabled": True, "level": 0.8})
                bus_summary[bus_name] = {
                    "mixer_track": bus_idx,
                    "name": bus_label,
                    "member_tracks": member_tracks,
                    "member_names": [vm["name"] for vm in members],
                }
            if routes_out:
                mixer_routes = routes_out

    # Compile MIDI CC7 (channel_volume) automation clips & report CC1/CC11 counts.
    cc_summary: dict[str, Any] = {
        "cc1_count": 0,
        "cc7_count": 0,
        "cc11_count": 0,
        "cc7_clips": [],
        "expression_clips": [],
    }
    next_extra_lane = highest_lane_used + 1

    for vm in voice_compiled_meta:
        ccs = vm["control_changes"]
        if not ccs:
            continue
        cc1_evs = [c for c in ccs if c["controller"] == 1]
        cc7_evs = [c for c in ccs if c["controller"] == 7]
        cc11_evs = [c for c in ccs if c["controller"] == 11]
        cc_summary["cc1_count"] += len(cc1_evs)
        cc_summary["cc7_count"] += len(cc7_evs)
        cc_summary["cc11_count"] += len(cc11_evs)
        clip_end_q = max(1.0, vm["clip_len_ticks"] / float(fl_ppq))

        if automate_cc and cc7_evs and next_extra_lane <= max_playlist_lanes:
            pts = _build_cc_automation_points(
                cc7_evs,
                midi_ppq=midi_ppq,
                clip_end_quarters=clip_end_q,
                value_scale=_FL_CHAN_VOL_UNITY,
                default_start_val=_FL_CHAN_VOL_UNITY,
            )
            if pts:
                auto_ch = base_ch_offset + len(channel_specs)
                auto_lane = next_extra_lane
                next_extra_lane += 1
                auto_len_ticks = max(fl_ppq, int(round(pts[-1]["position_beats"] * fl_ppq)))
                clip_name = f"{vm['name']} Volume (CC7)"
                channel_specs.append({
                    "name": clip_name,
                    "kind": "automation_clip",
                    "points": pts,
                    "target": {"kind": "channel_volume", "channel": vm["channel_index"]},
                    "color": vm["color"],
                })
                placements.append({
                    "channel": auto_ch,
                    "track": auto_lane,
                    "position_ticks": 0,
                    "length_ticks": auto_len_ticks,
                })
                track_names[str(auto_lane)] = clip_name
                cc_summary["cc7_clips"].append({
                    "channel_index": auto_ch,
                    "target_channel": vm["channel_index"],
                    "track_name": vm["name"],
                    "playlist_track": auto_lane,
                    "point_count": len(pts),
                })

        if cc1_evs or cc11_evs:
            if emit_expression_clips:
                for cc_num, label, evs in ((1, "Mod Wheel (CC1)", cc1_evs), (11, "Expression (CC11)", cc11_evs)):
                    if not evs or next_extra_lane > max_playlist_lanes:
                        continue
                    pts = _build_cc_automation_points(
                        evs,
                        midi_ppq=midi_ppq,
                        clip_end_quarters=clip_end_q,
                        value_scale=1.0,
                    )
                    if pts:
                        auto_ch = base_ch_offset + len(channel_specs)
                        auto_lane = next_extra_lane
                        next_extra_lane += 1
                        auto_len_ticks = max(fl_ppq, int(round(pts[-1]["position_beats"] * fl_ppq)))
                        clip_name = f"{vm['name']} {label}"
                        channel_specs.append({
                            "name": clip_name,
                            "kind": "automation_clip",
                            "points": pts,
                            "color": vm["color"],
                        })
                        placements.append({
                            "channel": auto_ch,
                            "track": auto_lane,
                            "position_ticks": 0,
                            "length_ticks": auto_len_ticks,
                        })
                        track_names[str(auto_lane)] = clip_name
                        cc_summary["expression_clips"].append({
                            "channel_index": auto_ch,
                            "controller": cc_num,
                            "track_name": vm["name"],
                            "playlist_track": auto_lane,
                            "point_count": len(pts),
                            "linked": False,
                        })
            else:
                parts: list[str] = []
                if cc1_evs:
                    parts.append(f"{len(cc1_evs)} CC1 (Mod Wheel)")
                if cc11_evs:
                    parts.append(f"{len(cc11_evs)} CC11 (Expression)")
                warnings.append(
                    f"Track '{vm['name']}' contains {' and '.join(parts)} MIDI events; CC1/CC11 are "
                    "VST-specific and not automatically linked to a native FL parameter "
                    "(pass emit_expression_clips=True to create unlinked automation clips)."
                )

    # Compile real linked `ev 227` (`target={'kind': 'tempo'}`) + `ev 234` automation clip for mid-song tempo changes.
    tempo_automation: dict[str, Any] | None = None
    distinct_tempos = []
    for entry in parsed["tempo_map"]:
        b_val = max(10.0, min(999.0, float(entry["bpm"])))
        if not distinct_tempos or not math.isclose(distinct_tempos[-1], b_val, abs_tol=1e-3):
            distinct_tempos.append(b_val)
    if automate_tempo and len(distinct_tempos) > 1 and next_extra_lane <= max_playlist_lanes:
        song_end_q = max(1.0, max_song_end_tick / float(fl_ppq))
        tempo_pts = _build_tempo_automation_points(
            parsed["tempo_map"],
            midi_ppq=midi_ppq,
            song_end_quarters=song_end_q,
        )
        tempo_ch = base_ch_offset + len(channel_specs)
        tempo_lane = next_extra_lane
        next_extra_lane += 1
        tempo_len_ticks = max(fl_ppq, int(round(tempo_pts[-1]["position_beats"] * fl_ppq)))
        channel_specs.append({
            "name": "Tempo Automation",
            "kind": "automation_clip",
            "points": tempo_pts,
            "target": {"kind": "tempo"},
            "color": "#E04040",
        })
        placements.append({
            "channel": tempo_ch,
            "track": tempo_lane,
            "position_ticks": 0,
            "length_ticks": tempo_len_ticks,
        })
        track_names[str(tempo_lane)] = "Tempo Automation"
        tempo_automation = {
            "enabled": True,
            "channel_index": tempo_ch,
            "playlist_track": tempo_lane,
            "point_count": len(tempo_pts),
            "length_ticks": tempo_len_ticks,
            "changes": [
                {"tick": int(e["tick"]), "bar": round(float(e["bar"]) + 1.0, 4), "bpm": round(float(e["bpm"]), 3)}
                for e in parsed["tempo_map"]
            ],
        }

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

    effective_mixer_tracks: dict[str, Any] | None = None
    if assign_mixer_tracks and mixer_tracks_spec:
        effective_mixer_tracks = mixer_tracks_spec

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
        mixer_tracks=effective_mixer_tracks,
        mixer_routes=mixer_routes,
        beats_per_bar=None,
        time_sig_num=ts_num,
        time_sig_den=ts_den,
        overwrite=overwrite,
        dry_run=dry_run,
        auto_graft_factory=False,
        spare_mixer_inserts=8,
    )

    return {
        "ok": True,
        "dry_run": dry_run,
        "midi_path": str(midi_file),
        "source_path": str(src_file) if src_file is not None else None,
        "output_path": build_res["output_path"],
        "tempo": initial_bpm,
        "tempo_map": parsed["tempo_map"],
        "tempo_automation": tempo_automation,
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
        "headroom_db": headroom_db if assign_mixer_tracks else None,
        "orchestral_buses": bus_summary,
        "cc_summary": cc_summary,
        "patch_mine_matches": patch_mine_matches,
        "verified": build_res["verified"],
        "bytes": build_res["bytes"],
        "omitted_voices": omitted_voices,
        "warnings": warnings,
    }


__all__ = [
    "ROLE_COLORS",
    "ROLE_STOCK_PLUGINS",
    "bpm_to_fl_tempo_auto",
    "compile_midi_to_flp",
    "gm_program_name",
    "infer_midi_track_role",
    "role_from_gm_program",
]
