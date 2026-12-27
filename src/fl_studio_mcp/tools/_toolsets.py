"""Startup and dynamic selection and discovery of fLMCP tool groups."""

from __future__ import annotations

import difflib
import inspect
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache, partial
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin, get_type_hints

from mcp.server.mcpserver import MCPServer
from pydantic.fields import FieldInfo

from ..action_journal import ActionJournal
from . import (
    arrangement, audio, automation, channels, dnb, generators, meta, mixer, patterns,
    piano_roll, playlist, plugins, project, transport, ui, voice,
)
from ._compact import (
    COMPACT_ROUTER_NAMES,
    ROUTER_DEFS,
    _SCRIPT_STUDIO_TOOL_NAMES,
    build_router_lookup,
    compact_args_schema,
    register_compact_routers,
)
from ._meta import ResponseOption, ToolRegistrar, ToolSpec

log = logging.getLogger(__name__)

GROUPS = (
    ("meta", "Bridge health, reconnection, raw access, rollback journal and tool discovery", meta),
    ("transport", "Playback, recording, tempo and time signature", transport),
    ("patterns", "Pattern selection and management", patterns),
    ("channels", "Channel Rack, channel settings and step sequencer", channels),
    ("mixer", "Mixer inserts, routing, EQ, FX slots, live listening and workflows", mixer),
    ("plugins", "Plugin parameters, factory/user presets and editors", plugins),
    ("playlist", "Playlist tracks, clip capabilities and timeline markers", playlist),
    ("arrangement", "Arrangement and timeline navigation", arrangement),
    ("automation", "Record parameter automation", automation),
    ("project", "Project metadata, offline FLP inspection/patching, saving, undo and rendering", project),
    ("ui", "FL Studio windows and Channel Rack focus", ui),
    ("piano_roll", "Read and edit notes using ComposeWithLLM", piano_roll),
    ("generators", "Scales, chords, melodies, basslines and drum patterns", generators),
    ("voice", "Microphone recording and audio-to-MIDI transcription", voice),
    ("audio", "Live loopback capture, 4-stem separation, offline remix FLPs, sample indexing, analysis and DnB workflows", audio),
)

# Extensions are toolsets for one kind of work. They stay out of every preset and of the search
# results until somebody names them, so they cost nothing to anyone who doesn't need them.
EXTENSIONS = (
    ("dnb", "Drum & bass tracks from an idea, a hummed melody or beat, or a song, tuned together on a shared page (jam) and built as FL projects", dnb),
)
_EXTENSION_WORDS = {
    "dnb": re.compile(
        r"\b(d ?(n|&|'n') ?b|drum ?(and|n|&|'n') ?bass|jungle|neuro(funk)?|liquid|rollers?|jump[ -]?up|ragga|foghorn|growls?|jam)\b", re.I),
}

PRESETS = {
    "compact": "11 domain router tools + 4 discovery tools = 15 tools (~7k tokens, >90% smaller; default)",
    "all": "Every supported flat tool group (292 individual typed tools)",
    "unsupported": "Opt in to legacy placeholders for actions the public API cannot perform",
    "mix": "Playback, mixer and plugin controls, live listening, checkpoints and reference mastering",
    "core": "Bridge tools, transport and essential project operations",
    "lean": "Bridge diagnostics and common tools for composing in patterns",
}
DISCOVERY_TOOLS = {"fl_ping", "fl_list_toolsets", "fl_search_tools", "fl_enable_toolsets"}
CORE_PROJECT_TOOLS = {
    "project_metadata", "project_inspect_flp", "project_audit_flp", "project_diff_flp",
    "project_save", "project_undo", "project_redo", "project_undo_history",
    # v1.0: project memory, batched FLP transactions and the version store.
    "project_memory_get", "project_memory_update",
    "project_tx_begin", "project_tx_queue", "project_tx_preview", "project_tx_commit", "project_tx_abort",
    "project_versions", "project_version_diff", "project_version_rollback",
}
LEAN_TOOLS = {
    "project_undo", "project_snapshot", "project_memory_get", "project_memory_update", "mixer_diagnose", "mixer_peak_watch", "mixer_listen",
    "mixer_set_volume_db", "mixer_load_effect", "mixer_fx_slots", "mixer_set_slot",
    "plugin_search", "plugin_search_presets", "plugin_set_param_value",
    "fl_bridge_info", "fl_reconnect", "fl_history", "fl_rollback",
    "transport_play", "transport_stop", "transport_status", "transport_set_position",
    "transport_set_tempo", "transport_set_loop_mode", "transport_set_time_signature",
    "pattern_current", "pattern_list", "pattern_create", "pattern_select",
    "channel_all", "channel_info", "channel_load_instrument", "channel_select", "channel_set_volume",
    "channel_get_step_sequence", "channel_set_step_sequence",
    "mixer_all_tracks", "mixer_track_info", "mixer_set_volume",
    "piano_roll_status", "piano_roll_read", "piano_roll_add_notes", "piano_roll_add_chord",
    "piano_roll_quantize", "piano_roll_edit_notes",
}


UNSUPPORTED = {
    "playlist_place_pattern", "playlist_delete_clip", "playlist_list_clips", "playlist_delete_marker",
    "arrangement_list", "arrangement_select", "project_new", "project_open", "plugin_set_preset",
}
MIX_TOOLS = {
    "fl_bridge_info", "fl_batch", "fl_history", "fl_rollback",
    "transport_play", "transport_stop", "transport_status",
    "transport_set_position", "arrangement_set_selection", "arrangement_clear_selection",
    "project_snapshot", "project_inspect_flp", "project_undo", "project_render",
    "project_memory_get", "project_memory_update",
    "audio_loudness_report", "audio_delivery_check", "audio_compare_reference", "audio_list_loopback_devices", "audio_capture_live",
    "plugin_search", "plugin_search_presets", "plugin_find_param", "plugin_params",
    "plugin_get_param", "plugin_set_param", "plugin_set_param_value",
}


_ROUTER_ORDER = [r.name for r in ROUTER_DEFS]

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ALPHA_NUM_RE = re.compile(r"^([a-z]{2,})(\d+)$")

_STOPWORDS = frozenset({
    "a", "an", "the", "my", "your", "our", "their", "this", "that", "these", "those",
    "to", "for", "in", "on", "of", "with", "and", "or", "by", "from", "into", "onto",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "if",
    "it", "its", "me", "i", "we", "you", "they", "them",
    "how", "can", "could", "should", "would", "will", "do", "does", "did", "want", "need",
    "make", "change", "add", "get", "put", "give", "use", "using", "run", "set", "check",
    "under", "over", "last", "first", "two", "three", "four", "one", "some", "any", "all",
    "without", "before", "after", "new", "more", "less", "very", "too", "just", "please",
    "up", "down", "out", "off", "back", "like", "about", "so", "than", "then", "now", "here",
    "fl", "studio", "song", "project", "track",
})

# Keep domain words like "song"/"project"/"track" when paired with few other words?
# Only strip structural filler words unconditionally; keep musical nouns ("track", "project", "song")
# out of hard stopwords so "rename track" or "save project" still scores them cleanly!
_STOPWORDS = _STOPWORDS - {"fl", "studio", "song", "project", "track"}

_VERB_HINT_MAP: dict[str, tuple[str, ...]] = {
    "set": ("_set_",),
    "add": ("_add_", "_emit_", "_create_"),
    "get": ("_get_", "_read_", "_info", "_status", "_list_"),
    "change": ("_set_", "_edit_"),
    "delete": ("_delete_", "_clear_", "_remove_"),
    "remove": ("_delete_", "_clear_"),
    "list": ("_list_", "_all"),
}

_CANONICAL_STEMS: dict[str, str] = {
    "melodies": "melody", "melodic": "melody",
    "harmonies": "harmony", "harmonize": "harmony", "harmonise": "harmony", "harmonizer": "harmony",
    "arpeggiator": "arp", "arpeggiators": "arp", "arpeggio": "arp", "arpeggios": "arp", "arps": "arp",
    "equalizer": "eq", "equaliser": "eq", "equalization": "eq", "eqing": "eq",
    "compressor": "compress", "compression": "compress", "compressing": "compress", "compressed": "compress",
    "deesser": "deess", "deessing": "deess", "sibilance": "deess",
    "humanize": "humanize", "humanise": "humanize", "humanizer": "humanize", "humanizing": "humanize",
    "quantize": "quantize", "quantise": "quantize", "quantizer": "quantize", "quantizing": "quantize",
    "transcribe": "transcribe", "transcribing": "transcribe", "transcription": "transcribe",
    "separate": "separate", "separating": "separate", "separation": "separate", "splitter": "separate",
    "automate": "automate", "automating": "automate", "automation": "automate", "automations": "automate",
    "arrange": "arrange", "arranging": "arrange", "arrangement": "arrange", "arrangements": "arrange", "arranger": "arrange",
    "synthesize": "synth", "synthesise": "synth", "synthesizer": "synth", "synthesis": "synth", "synths": "synth",
    "mastering": "master", "masters": "master",
    "mixing": "mix", "mixes": "mix",
    "ducking": "duck", "ducks": "duck",
    "pumping": "pump", "pumps": "pump",
    "clipping": "clip", "clipped": "clip", "clips": "clip",
    "vocals": "vocal", "vocalist": "vocal", "vox": "vocal",
    "hihats": "hihat", "hats": "hat",
    "glides": "glide", "gliding": "glide", "slides": "slide", "sliding": "slide",
    "rolls": "roll", "rolling": "roll",
    "warmer": "warm", "warmth": "warm",
    "brighter": "bright", "brightness": "bright",
    "punchier": "punch", "punchy": "punch",
    "darker": "dark", "wider": "wide", "width": "wide", "tighter": "tight", "fatter": "fat",
    "louder": "loud", "loudness": "loud", "quieter": "quiet",
    "muddy": "mud", "muddiness": "mud", "boxy": "boxy", "harshness": "harsh",
    "unmasking": "unmask", "masking": "mask", "clashing": "clash", "clashes": "clash",
    "recording": "record", "recorded": "record", "records": "record",
    "rendering": "render", "rendered": "render", "renders": "render",
    "bouncing": "bounce", "bounced": "bounce", "bounces": "bounce",
    "exporting": "export", "exported": "export", "exports": "export",
    "importing": "import", "imported": "import", "imports": "import",
    "previewing": "preview", "previews": "preview",
    "auditioning": "audition", "auditions": "audition",
    "listening": "listen", "listens": "listen",
    "humming": "hum", "hummed": "hum", "singing": "sing", "sung": "sing",
    "strumming": "strum", "strummer": "strum", "strums": "strum",
    "grooves": "groove", "groovy": "groove",
    "swinging": "swing", "swung": "swing",
    "samples": "sample", "sampler": "sample", "sampling": "sample",
    "presets": "preset", "patches": "patch", "plugins": "plugin",
    "versions": "version", "checkpoints": "checkpoint",
    "effects": "effect", "risers": "riser", "uplifters": "uplifter",
    "sweeps": "sweep", "fills": "fill", "transitions": "transition",
    "dropouts": "dropout", "buildups": "buildup", "variations": "variation",
    "patterns": "pattern", "channels": "channel", "tracks": "track",
    "stems": "stem", "chords": "chord", "scales": "scale", "notes": "note",
    "drums": "drum", "beats": "beat", "kits": "kit", "kicks": "kick", "snares": "snare",
    "sections": "section", "markers": "marker", "scripts": "script", "takes": "take",
    "jobs": "job", "oneshots": "oneshot", "progressions": "progression",
    "basslines": "bassline", "sends": "send", "bands": "band", "slots": "slot",
    "meters": "meter", "peaks": "peak", "levels": "level", "faders": "fader",
    "tools": "tool", "colors": "color", "colours": "color", "colour": "color",
    "transposing": "transpose", "transposed": "transpose", "transposition": "transpose",
    "pitching": "pitch", "shifted": "shift", "shifting": "shift",
    "muting": "mute", "muted": "mute", "soloing": "solo", "soloed": "solo",
    "freezing": "freeze", "frozen": "freeze", "swapping": "swap", "swapped": "swap",
    "replacing": "replace", "replaced": "replace",
    "detecting": "detect", "detected": "detect",
    "analyzing": "analyze", "analysing": "analyze", "analyse": "analyze", "analyzed": "analyze",
    "triplets": "triplet", "reverbs": "reverb", "delays": "delay",
    "chopping": "chop", "chopped": "chop", "chops": "chop",
    "slicing": "slice", "sliced": "slice", "slices": "slice",
    "panning": "pan", "panned": "pan",
    "breakbeats": "breakbeat", "stealing": "steal", "stolen": "steal",
    "harvesting": "harvest", "harvested": "harvest",
    "voicings": "voicing", "leases": "lease",
    "motifs": "motif", "countermelodies": "countermelody",
    "snapshots": "snapshot", "histories": "history",
    "diffs": "diff", "diffing": "diff", "diffed": "diff",
    "comparing": "compare", "compared": "compare",
    "flps": "flp",
}

_PROTECTED_TOKENS = frozenset({
    "bass", "bus", "pass", "brass", "class", "glass", "less", "mass", "cross", "loss",
    "boss", "lufs", "focus", "status", "chorus", "alias", "series", "reese", "blues",
    "press", "compress", "deess", "yes", "this", "plus", "minus", "radius",
})

# Producer phrase & single-token synonym expansions (expanded tokens get moderate BM25 weight).
_PRODUCER_SYNONYMS: dict[str, tuple[str, ...]] = {
    "duck": ("sidechain", "unmask", "compress"),
    "pump": ("sidechain", "compress"),
    "sidechain": ("duck", "unmask", "compress"),
    "bpm": ("tempo", "bpm"),
    "tempo": ("bpm", "tempo"),
    "eq": ("eq", "eq2", "band", "frequency", "tone"),
    "low cut": ("eq", "band", "frequency", "hpf"),
    "lowcut": ("eq", "band", "frequency", "hpf"),
    "high pass": ("eq", "band", "frequency", "hpf"),
    "highpass": ("eq", "band", "frequency", "hpf"),
    "hpf": ("eq", "band", "frequency"),
    "lpf": ("eq", "band", "frequency", "cutoff"),
    "low pass": ("eq", "band", "frequency", "cutoff"),
    "trap": ("trap", "drum", "808", "kit", "hihat", "pattern"),
    "drill": ("drill", "trap", "808", "glide", "slide", "drum", "kit"),
    "uk drill": ("drill", "trap", "808", "glide", "slide", "drum", "kit"),
    "hihat": ("hat", "drum", "pattern", "oneshot", "kit"),
    "hi hat": ("hat", "drum", "pattern", "oneshot", "kit"),
    "hat": ("hihat", "drum", "pattern", "oneshot", "sample"),
    "roll": ("drum", "pattern", "hihat", "note", "variation"),
    "808": ("808", "bass", "sub", "glide", "slide", "kit", "oneshot"),
    "glide": ("slide", "808", "bass", "porta"),
    "slide": ("glide", "808", "bass", "porta", "note"),
    "arp": ("arpeggio", "arp", "chord", "vfx"),
    "buildup": ("riser", "transition", "automate", "arrange", "oneshot"),
    "build up": ("riser", "transition", "automate", "arrange", "oneshot"),
    "riser": ("riser", "oneshot", "synth", "transition"),
    "uplifter": ("riser", "oneshot", "transition", "automate"),
    "sweep": ("automate", "riser", "filter", "transition"),
    "fill": ("drum", "transition", "arrange", "companion"),
    "dropout": ("arrange", "transition", "section"),
    "transition": ("arrange", "riser", "automate", "fill"),
    "reese": ("reese", "bass", "synth", "shape", "sound", "design"),
    "supersaw": ("synth", "lead", "shape", "sound", "design"),
    "wobble": ("bass", "synth", "shape", "sound", "automate"),
    "warm": ("shape", "sound", "intent", "eq", "tone"),
    "bright": ("shape", "sound", "intent", "eq", "tone"),
    "punch": ("shape", "sound", "intent", "mix", "diagnose"),
    "sound design": ("shape", "design", "semantic", "plugin", "patch", "morph"),
    "mud": ("diagnose", "critique", "eq", "intent", "unmask"),
    "boxy": ("diagnose", "critique", "eq", "intent"),
    "harsh": ("diagnose", "critique", "eq", "intent", "deess"),
    "clip": ("diagnose", "peak", "headroom", "gain", "limiter"),
    "hit harder": ("diagnose", "critique", "section", "master", "loud", "converge"),
    "chorus": ("section", "arrange", "energy", "critique", "master"),
    "loud": ("lufs", "loudness", "master", "limiter", "reference"),
    "lufs": ("loudness", "master", "limiter", "reference", "ceiling"),
    "spotify": ("lufs", "loudness", "master", "reference", "streaming"),
    "apple": ("lufs", "loudness", "master", "reference", "streaming"),
    "youtube": ("lufs", "loudness", "master", "reference", "streaming"),
    "master": ("master", "eq2", "limiter", "loudness", "reference", "converge"),
    "sub": ("sub", "bass", "mono", "phase", "critique", "low"),
    "mono": ("mono", "phase", "correlation", "stereo", "critique", "loudness"),
    "phase": ("phase", "mono", "correlation", "critique", "stereo"),
    "vocal": ("vocal", "chain", "balance", "pocket", "deess"),
    "deess": ("vocal", "chain", "sibilance"),
    "harmony": ("companion", "chord", "harmonizer", "script"),
    "pocket": ("vocal", "balance", "converge", "groove"),
    "verse": ("arrange", "section", "structure", "tx"),
    "structure": ("structure", "section", "arrange", "blueprint"),
    "arrange": ("arrange", "section", "structure", "placement", "flp"),
    "copy": ("duplicate", "clone", "section", "note"),
    "stem": ("stem", "bounce", "separate", "export", "render"),
    "client": ("stem", "bounce", "render", "export", "zip"),
    "export": ("render", "bounce", "export", "wav", "mp3"),
    "mp3": ("render", "export", "format"),
    "wav": ("render", "export", "bounce", "preview"),
    "preview": ("preview", "flp", "listen", "audition"),
    "hear": ("preview", "listen", "capture", "audition"),
    "closing": ("preview", "flp", "listen", "capture"),
    "without closing": ("preview", "flp", "listen", "capture"),
    "audition": ("preview", "listen", "trigger", "note"),
    "undo": ("undo", "rollback", "revert", "checkpoint"),
    "revert": ("undo", "rollback", "version", "restore"),
    "compare": ("diff", "version", "reference", "checkpoint"),
    "version": ("version", "diff", "rollback", "tx"),
    "find": ("search", "index", "sample", "preset", "patch"),
    "crate": ("sample", "search", "index", "library"),
    "digger": ("sample", "search", "index", "library"),
    "sample": ("sample", "search", "index", "oneshot"),
    "preset": ("preset", "patch", "plugin", "search", "mine"),
    "serum": ("plugin", "preset", "patch", "search", "synth"),
    "reverb": ("effect", "send", "intent", "chain", "mixer"),
    "delay": ("effect", "send", "intent", "chain", "mixer"),
    "fx": ("effect", "slot", "chain", "intent", "send", "mixer"),
    "effect": ("fx", "slot", "load", "chain", "intent", "send"),
    "hum": ("voice", "record", "transcribe", "melody", "microphone"),
    "mic": ("voice", "microphone", "record", "transcribe"),
    "sing": ("voice", "record", "transcribe", "melody"),
    "voice": ("voice", "microphone", "record", "transcribe", "melody"),
    "swing": ("swing", "groove", "humanize", "timing"),
    "groove": ("groove", "swing", "humanize", "timing", "transfer"),
    "humanize": ("humanize", "groove", "swing", "jitter", "script"),
    "strum": ("strum", "chord", "script", "vfx", "humanize"),
    "dnb": ("dnb", "drum", "bass", "flip", "groove", "remix"),
    "drum and bass": ("dnb", "drum", "bass", "flip", "groove", "remix"),
    "jump up": ("dnb", "growl", "drum", "bass"),
    "ragga": ("dnb", "growl", "bass"),
    "foghorn": ("dnb", "bass", "sound"),
    "growl": ("growl", "dnb", "bass", "sound", "design"),
    "lfo": ("automate", "formula", "vfx", "script", "envelope"),
    "vfx": ("vfx", "script", "generate", "install"),
    "patcher": ("vfx", "script", "generate", "list"),
    "trance gate": ("vfx", "script", "generate", "automate"),
    "lfo controller": ("vfx", "script", "generate", "lfo"),
    "snare roll": ("buildup", "script", "generate", "drum", "roll"),
    "acapella": ("acapella", "vocal", "bpm", "key", "match"),
    "freeze": ("bounce", "stem", "render", "export"),
    "swap": ("replace", "sample", "tx", "queue"),
    "replace": ("swap", "sample", "tx", "queue"),
    "transpose": ("transpose", "pitch", "note", "pattern"),
    "pitch shift": ("pitch", "transpose", "channel", "sample"),
    "mute": ("mute", "mixer", "channel", "track"),
    "solo": ("solo", "mixer", "channel", "track"),
    "console": ("session", "console", "ui"),
    "session console": ("session", "console", "ui"),
    "delivery": ("delivery", "loudness", "lufs", "streaming", "clip"),
    "compliance": ("delivery", "loudness", "lufs", "streaming", "clip"),
    "broadcast": ("delivery", "loudness", "lufs", "streaming"),
    "tidal": ("delivery", "loudness", "lufs", "streaming"),
    "connected": ("ping", "bridge", "status", "health", "online"),
    "connection": ("ping", "bridge", "status", "health", "online"),
    "online": ("ping", "bridge", "status", "health", "connected"),
    "alive": ("ping", "bridge", "status", "health", "connected"),
    "reachable": ("ping", "bridge", "status", "health", "connected"),
    "health": ("ping", "bridge", "status", "connected"),
    "split": ("separate", "stem", "isolate"),
    "stereo": ("stereo", "separation", "width", "wide", "mono", "pan"),
    "wide": ("stereo", "separation", "width", "wider"),
    "shaper": ("stereo", "separation", "shape", "sound"),
    "choke": ("cut", "kit", "hihat", "drum", "channel"),
    "cut group": ("choke", "kit", "hihat", "drum", "channel"),
    "chop": ("slice", "transient", "audio", "sample"),
    "breakbeat": ("drum", "transcribe", "midi", "groove", "dnb"),
    "steal": ("patch", "mine", "graft", "preset", "flp"),
    "harvest": ("patch", "mine", "index", "search", "flp"),
    "pan": ("pan", "mixer", "stereo", "left", "right"),
    "amapiano": ("amapiano", "log", "drum", "beat", "sketch", "bass", "groove", "pattern"),
    "log drum": ("amapiano", "log", "drum", "bass", "pattern", "sketch", "oneshot", "synth"),
    "afrobeat": ("afrobeats", "drum", "beat", "sketch", "groove", "pattern"),
    "afrobeats": ("afrobeats", "drum", "beat", "sketch", "groove", "pattern"),
    "uk_garage": ("uk_garage", "ukg", "garage", "drum", "beat", "sketch", "groove", "pattern"),
    "uk garage": ("uk_garage", "ukg", "garage", "drum", "beat", "sketch", "groove", "pattern"),
    "ukg": ("uk_garage", "garage", "drum", "beat", "sketch", "groove", "pattern"),
    "2 step": ("uk_garage", "ukg", "drum", "beat", "sketch", "groove", "pattern"),
    "2step": ("uk_garage", "ukg", "drum", "beat", "sketch", "groove", "pattern"),
    "melodic techno": ("melodic_techno", "techno", "arp", "beat", "sketch", "drum", "bass"),
    "melodic_techno": ("melodic_techno", "techno", "arp", "beat", "sketch", "drum", "bass"),
    "neosoul": ("neosoul", "rnb", "chord", "voicing", "beat", "sketch", "progression"),
    "neo soul": ("neosoul", "rnb", "chord", "voicing", "beat", "sketch", "progression"),
    "rnb": ("rnb", "neosoul", "chord", "voicing", "beat", "sketch", "progression"),
    "r b": ("rnb", "neosoul", "chord", "voicing", "beat", "sketch", "progression"),
    "phonk": ("phonk", "808", "beat", "sketch", "drum", "kit", "trap"),
    "slash chord": ("chord", "progression", "voicing", "inversion", "harmony"),
    "slash chords": ("chord", "progression", "voicing", "inversion", "harmony"),
    "extended voicing": ("chord", "progression", "voicing", "harmony"),
    "extended voicings": ("chord", "progression", "voicing", "harmony"),
    "voicing": ("chord", "progression", "voicing", "inversion", "harmony"),
    "patcher script": ("vfx", "script", "generate", "list", "install", "patcher"),
    "vfx script": ("vfx", "script", "generate", "list", "install", "patcher"),
    "match reference": ("reference", "match", "mix", "master", "eq2", "loudness", "compare"),
    "reference mix": ("reference", "match", "mix", "master", "eq2", "loudness", "compare"),
    "reference track": ("reference", "match", "mix", "master", "eq2", "loudness", "compare"),
    "delivery pack": ("delivery", "pack", "export", "stem", "midi", "render", "bounce"),
    "beat lease": ("delivery", "pack", "export", "stem", "midi", "render", "bounce"),
    "lease pack": ("delivery", "pack", "export", "stem", "midi", "render", "bounce"),
    "stems midi": ("delivery", "pack", "export", "stem", "midi", "render", "bounce"),
    "motif": ("melody", "variation", "compose", "companion", "note", "pattern"),
    "countermelody": ("melody", "companion", "variation", "compose"),
    "musical variation": ("compose", "variation", "take", "audition", "motif", "melody"),
    "motif variation": ("compose", "variation", "take", "audition", "motif", "melody"),
    "variations audition": ("compose", "variation", "take", "audition", "motif", "melody"),
    "variation audition": ("compose", "variation", "take", "audition", "motif", "melody"),
    "plugin variation": ("plugin", "patch", "synth", "preset", "mutate", "variation"),
    "patch variation": ("plugin", "patch", "synth", "preset", "mutate", "variation"),
    "flp diff": ("diff", "flp", "compare", "file", "project"),
    "diff flp": ("diff", "flp", "compare", "file", "project"),
    "snapshot diff": ("version", "diff", "history", "snapshot"),
    "history diff": ("version", "diff", "history", "snapshot"),
}

# Exact query alias boosts (router-action / shorthand aliases -> canonical tool name).
_EXACT_QUERY_ALIASES: dict[str, dict[str, float]] = {
    "flp_versions": {"project_versions": 160.0},
    "version_list": {"project_versions": 160.0},
    "versions_list": {"project_versions": 160.0},
    "list_versions": {"project_versions": 160.0},
    "acid_303": {"plugin_design_to_target": 120.0, "plugin_shape_sound": 95.0},
}

# Extra flagship literal slugs indexed directly into key tools' searchable corpus.
_EXTRA_LITERAL_TOKENS: dict[str, tuple[str, ...]] = {
    "plugin_design_to_target": (
        "acid_303",
        "reese_bass",
        "reese_mid",
        "sub_pure",
        "neuro_growl",
        "wobble_sub",
        "sub_drop",
        "chord_stab",
        "supersaw",
        "warm_pad",
        "plucky_lead",
        "bright_lead",
        "dark_pad",
        "punchy_bass",
    ),
    "plugin_shape_sound": (
        "acid_303",
        "reese_mid",
        "sub_pure",
        "neuro_growl",
        "wobble_sub",
        "sub_drop",
        "chord_stab",
        "supersaw",
        "fm_pluck",
    ),
    "fl_script_generate": (
        "pr_buildup_snare_roll",
        "vfx_sidechain_lfo",
        "vfx_trance_gate_ctrl",
        "vfx_wobble_lfo",
        "vfx_macro_morph",
        "pr_chord_arp_progression",
        "vfx_euclidean_arp",
        "vfx_chord_strummer",
        "vfx_scale_harmonizer",
        "vfx_velocity_humanizer",
        "vfx_probability_gate",
        "vfx_octave_doubler",
        "pr_euclidean_rhythm",
        "pr_chord_strum",
        "pr_scale_quantize_humanize",
        "pr_bass_slide_generator",
        "pr_velocity_crescendo",
        "pr_call_response_echo",
        "patcher",
    ),
    "fl_script_list": (
        "pr_buildup_snare_roll",
        "vfx_sidechain_lfo",
        "vfx_trance_gate_ctrl",
        "vfx_wobble_lfo",
        "vfx_macro_morph",
        "pr_chord_arp_progression",
        "patcher",
    ),
    "project_tx_queue": (
        "replace_sample",
        "set_mixer_routing",
        "graft_channel",
        "graft_mixer_chain",
        "add_automation_clip",
    ),
    "project_flp_sketch_beat": (
        "dark_trap",
        "uk_drill",
        "boom_bap",
        "lofi",
        "house",
        "dnb",
        "amapiano",
        "log_drum",
        "afrobeats",
        "uk_garage",
        "ukg",
        "2_step",
        "melodic_techno",
        "neosoul",
        "rnb",
        "phonk",
    ),
    "gen_emit_drum_pattern_notes": (
        "amapiano",
        "log_drum",
        "afrobeats",
        "uk_garage",
        "ukg",
        "2_step",
        "melodic_techno",
        "neosoul",
        "rnb",
        "phonk",
    ),
    "gen_emit_chord_progression": (
        "slash_chords",
        "extended_voicings",
        "neosoul",
        "rnb",
        "amapiano",
        "afrobeats",
        "melodic_techno",
    ),
    "mixer_auto_match_reference": (
        "match_reference",
        "reference_mix",
        "reference_track",
    ),
    "audio_compare_reference": (
        "analyze_reference",
        "match_reference",
        "reference_mix",
        "reference_track",
    ),
    "project_render": (
        "delivery_pack",
        "beat_lease",
        "export_stems_midi",
    ),
    "mixer_bounce_stems": (
        "delivery_pack",
        "beat_lease",
        "export_stems_midi",
    ),
    "gen_compose_variations": (
        "motif",
        "musical_variations",
        "variations_audition",
        "variation_audition",
        "offline_audition",
        "bass_locked",
        "countermelody",
        "harmony_pad",
        "drum_variation",
    ),
    "plugin_variations": (
        "plugin_patch_variations",
        "patch_variations",
        "synth_variations",
        "preset_variations",
    ),
    "project_diff_flp": (
        "flp_diff",
        "diff_flp",
        "compare_flp",
    ),
    "project_version_diff": (
        "version_diff",
        "snapshot_diff",
        "history_diff",
    ),
}

_PLUGIN_VARIATION_CONTEXT_TERMS = frozenset({
    "plugin", "synth", "preset", "patch", "vst", "fx", "sound",
    "knob", "param", "parameter", "serum", "vital", "sytrus", "harmor",
})
_MUSICAL_VARIATION_CONTEXT_TERMS = frozenset({
    "motif", "melody", "chord", "bass", "bassline", "drum", "beat",
    "groove", "pattern", "note", "companion", "countermelody", "harmony",
    "compose", "musical", "part", "offline",
})
_VERSION_DIFF_CONTEXT_TERMS = frozenset({
    "version", "snapshot", "history", "archived", "revision",
})

# FL Studio runtime availability metadata surfaced in `fl_search_tools` alongside
# MCP registration `availability` and `call_now` so models never mistake a
# `live_fl_required` tool (e.g. `plugin_variations`) for an offline-capable one
# (e.g. `gen_compose_variations`, `project_diff_flp`).
_OFFLINE_ONLY_FL_TOOLS = frozenset({
    "project_render",
})
_OFFLINE_AND_LIVE_FL_TOOLS = frozenset({
    # Offline FLP inspection, diff, compilation, transactions, versions, memory, sync & Style DNA
    "project_inspect_flp", "project_audit_flp", "project_diff_flp",
    "project_flp_arrange", "project_flp_build", "project_flp_add_automation",
    "project_flp_preview", "project_flp_sketch_beat", "project_export_delivery_pack",
    "project_midi_to_flp", "project_arrange_song",
    "project_tx_begin", "project_tx_queue", "project_tx_preview", "project_tx_commit",
    "project_tx_abort", "project_tx_status",
    "project_versions", "project_version_diff", "project_version_rollback",
    "project_memory_get", "project_memory_update", "project_style_dna",
    "project_sync_status", "project_sync_handoff",
    # Offline & dual-mode musical generators / theory / variations
    "gen_scale_notes", "gen_chord_notes", "gen_list_scales", "gen_list_chord_qualities",
    "gen_list_progressions", "gen_list_drum_patterns", "gen_analyze_musical_context",
    "gen_compose_companion", "gen_compose_variations", "gen_transfer_groove",
    "gen_emit_arpeggio", "gen_emit_bassline", "gen_emit_chord_progression",
    "gen_emit_drum_pattern_notes", "gen_emit_melody",
    # Offline & dual-mode audio DSP, stems, sample library, kits, DnB & voice
    "audio_analyze", "audio_analyze_reference", "audio_compare_reference", "audio_delivery_check",
    "audio_extract_groove", "audio_extract_structure", "audio_index_samples",
    "audio_loudness_report", "audio_musical_critique", "audio_remix_to_flp",
    "audio_search_samples", "audio_separate_stems", "audio_slice",
    "audio_synthesize_oneshot", "audio_transcribe_bass", "audio_transcribe_chords",
    "audio_transcribe_drums", "audio_acapella_match", "audio_build_kit",
    "audio_list_loopback_devices", "audio_capture_live",
    "gen_list_dnb_styles", "gen_emit_dnb_groove", "song_to_dnb_flip",
    "dnb_idea", "dnb_preview", "dnb_build", "dnb_analyze", "dnb_compare", "dnb_sound", "dnb_release",
    "dnb_listen", "dnb_jam", "dnb_jam_change",
    "voice_list_devices", "voice_open_gui", "voice_record_and_transcribe", "voice_transcribe_file",
    # Offline & dual-mode plugin tools (live parameter/patch tools stay `live_fl_required`)
    "plugin_patch_mine_index", "plugin_patch_mine_search", "plugin_search",
    "plugin_search_presets", "plugin_design_to_target", "plugin_semantic_map",
    "plugin_map_controls",
    # Offline Piano Roll `.fsc` & FL 2026 Script Studio
    "fl_script_list", "fl_script_generate", "fl_script_install",
    "piano_roll_export_fsc", "piano_roll_import_fsc", "piano_roll_status",
    # Offline / dual-mode mixer references & metadata
    "mixer_match_reference", "mixer_list_chains", "mixer_list_intents",
    "mix_checkpoint_list", "mix_checkpoint_delete",
    # Local server meta, discovery, diagnostics, benchmark, console, jobs & takes
    "fl_ping", "fl_list_toolsets", "fl_search_tools", "fl_enable_toolsets",
    "fl_setup", "fl_history", "fl_run_benchmark", "fl_session_console",
    "fl_job_status", "fl_job_list", "fl_job_cancel", "fl_job_result",
    "fl_take_list", "fl_take_keep",
})


def _fl_availability_for_tool(tool_name: str) -> str:
    """Return FL runtime requirement: `offline_and_live`, `offline_only`, or `live_fl_required`."""
    if tool_name in _OFFLINE_ONLY_FL_TOOLS:
        return "offline_only"
    if tool_name in _OFFLINE_AND_LIVE_FL_TOOLS:
        return "offline_and_live"
    return "live_fl_required"

_STREAMING_DELIVERY_TERMS = frozenset({
    "spotify", "apple", "youtube", "streaming", "delivery", "compliance", "tidal", "broadcast",
})
_DELIVERY_CHECK_TERMS = frozenset({
    "clip", "check", "ready", "release", "delivery", "compliance",
})
_ANALYZE_GATE_TERMS = frozenset({"detect", "analyze", "analyse", "find", "key"})
_FL_BRIDGE_CONTEXT_TERMS = frozenset({
    "fl", "studio", "midi", "fix", "broken", "install", "setup", "doctor",
    "script", "reconnect", "offline", "connect", "connected", "connection",
    "ping", "port", "loopmidi", "repair", "troubleshoot",
})
_SONG_BRIDGE_CONTEXT_TERMS = frozenset({
    "verse", "chorus", "intro", "outro", "section", "arrange", "structure",
    "drop", "hook", "prechorus", "bar", "bars",
})
_STEM_SPLIT_TARGET_TERMS = frozenset({
    "song", "track", "audio", "vocal", "drum", "bass", "stem",
    "instrumental", "music", "acapella", "guitar", "piano",
})
_CHORD_AUDIO_CONTEXT_TERMS = frozenset({
    "audio", "song", "wav", "mp3", "flac", "ogg", "stem", "sample",
    "recording", "extract", "transcribe", "detect",
})

def _as_name_list(value: Any) -> list[str] | None:
    """Accept one name, a comma-separated string or a list for `enable` / `disable`."""
    if value is None:
        return None
    if isinstance(value, str):
        return [part.strip() for part in re.split(r"[,\s]+", value) if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    raise ValueError(f"expected a tool group name or a list of names, got {type(value).__name__}")


def _accept_single_toolset_names(mcp: Any) -> None:
    """Let `fl_enable_toolsets(enable="mixer")` through argument validation.

    The tool is typed `list[str]`, so a bare string would be rejected with a pydantic
    error and a docs URL. Turn plain (non-JSON) strings into lists before validation.
    """
    try:
        tool = mcp._tool_manager.get_tool("fl_enable_toolsets")
        meta = tool.fn_metadata
        original = meta.pre_parse_json
    except Exception:
        log.debug("could not relax fl_enable_toolsets argument validation", exc_info=True)
        return

    def pre_parse(data: dict[str, Any]) -> dict[str, Any]:
        data = dict(data)
        for key in ("enable", "disable"):
            value = data.get(key)
            if isinstance(value, str) and not value.lstrip().startswith("["):
                data[key] = _as_name_list(value)
        return original(data)

    try:
        object.__setattr__(meta, "pre_parse_json", pre_parse)
    except Exception:
        log.debug("could not relax fl_enable_toolsets argument validation", exc_info=True)


_INSTRUMENT_TERMS = frozenset({
    "instrument", "synth", "vst", "generator", "piano", "sampler", "serum", "vital", "sytrus", "flex", "fpc",
    "harmor", "kontakt", "omnisphere",
})
_NOT_AN_INSTRUMENT_TERMS = frozenset({
    "effect", "fx", "reverb", "delay", "eq", "compressor", "limiter", "chain", "preset", "patch", "param", "knob",
    "roll", "note", "chord", "melody", "bassline", "arp", "riff", "midi", "pattern", "clip", "automation", "lfo",
    "script", "sample", "oneshot", "audio", "stem", "flp", "editor", "window", "acid", "303",
})

# Curated intent boosts: word-boundary triggers -> boosted canonical tools.
_INTENT_BOOSTS: tuple[tuple[tuple[str, ...], dict[str, float]], ...] = (
    (
        ("place a clip", "clip in playlist", "clip in the playlist", "put a clip", "clip on the playlist"),
        {"project_flp_arrange": 26.0, "project_flp_build": 8.0},
    ),
    (
        ("loudness of my", "loudness of the", "how loud is", "how loud"),
        {"audio_loudness_report": 30.0},
    ),
    (
        ("louder", "make it louder", "turn up"),
        {"mixer_set_volume_db": 30.0, "mixer_gain_stage": 28.0},
    ),
    (
        ("duck", "pump", "sidechain"),
        {"mixer_setup_sidechain": 17.0, "mixer_auto_unmask": 12.0, "mixer_converge_mix": 9.0},
    ),
    (
        ("bpm", "tempo"),
        {"transport_set_tempo": 17.0, "transport_status": 6.0, "transport_tap_tempo": 5.5},
    ),
    (
        ("eq", "eq2", "low cut", "lowcut", "high pass", "highpass", "hpf", "lpf", "low pass"),
        {
            "mixer_set_eq_band": 17.0,
            "mixer_get_eq": 12.5,
            "mixer_fit_eq2_master": 11.0,
            "mixer_apply_intent": 9.0,
        },
    ),
    (
        ("trap", "drill", "uk drill"),
        {
            "audio_build_kit": 12.0,
            "gen_emit_drum_pattern_notes": 11.5,
            "gen_emit_bassline": 10.5,
            "gen_compose_companion": 9.5,
            "project_flp_build": 8.5,
            "audio_search_samples": 8.0,
            "audio_synthesize_oneshot": 8.5,
        },
    ),
    (
        ("hihat", "hi hat", "hat", "roll"),
        {
            "gen_emit_drum_pattern_notes": 13.5,
            "gen_compose_companion": 10.5,
            "audio_synthesize_oneshot": 10.5,
            "audio_search_samples": 10.0,
            "gen_emit_drum_pattern_step_seq": 9.5,
        },
    ),
    (
        ("808", "glide", "slide"),
        {
            "gen_emit_bassline": 11.5,
            "gen_compose_companion": 12.0,
            "audio_synthesize_oneshot": 11.5,
            "audio_build_kit": 11.0,
            "piano_roll_edit_notes": 10.0,
            "fl_script_generate": 9.0,
            "audio_transcribe_bass": 8.5,
        },
    ),
    (
        ("arp",),
        {"gen_emit_arpeggio": 17.0, "piano_roll_add_arpeggio": 14.5, "fl_script_generate": 8.0},
    ),
    (
        ("buildup", "build up", "riser", "uplifter", "sweep", "fill", "dropout", "transition"),
        {
            "audio_synthesize_oneshot": 12.5,
            "project_arrange_song": 12.5,
            "project_flp_add_automation": 12.0,
            "gen_compose_companion": 9.5,
        },
    ),
    (
        ("reese", "supersaw", "wobble", "warm", "bright", "punch", "sound design", "snappier", "lush", "gritty", "dark"),
        {
            "plugin_shape_sound": 15.5,
            "plugin_design_to_target": 14.0,
            "plugin_semantic_map": 10.5,
            "mixer_apply_intent": 10.0,
        },
    ),
    (
        ("mud", "boxy", "harsh", "clip", "headroom"),
        {
            "mixer_diagnose": 16.5,
            "mixer_critique_mix": 12.5,
            "audio_musical_critique": 11.0,
            "mixer_auto_unmask": 11.0,
            "mixer_auto_fix": 10.0,
            "mixer_apply_intent": 9.0,
            "mixer_gain_stage": 8.5,
        },
    ),
    (
        ("hit harder", "chorus"),
        {
            "mixer_analyze_sections": 13.0,
            "mixer_diagnose": 12.5,
            "mixer_critique_mix": 12.0,
            "mixer_converge_mix": 12.0,
            "mixer_fit_eq2_master": 11.0,
            "mixer_auto_match_reference": 10.0,
        },
    ),
    (
        ("loud", "lufs", "spotify", "apple", "youtube", "streaming", "master", "limiter"),
        {
            "mixer_fit_eq2_master": 14.5,
            "audio_loudness_report": 14.0,
            "mixer_auto_match_reference": 13.5,
            "mixer_converge_mix": 11.0,
            "mixer_listen": 9.5,
        },
    ),
    (
        ("sub", "mono", "phase", "correlation"),
        {
            "mixer_critique_mix": 14.5,
            "audio_musical_critique": 14.0,
            "audio_loudness_report": 12.0,
            "mixer_apply_chain": 10.5,
            "mixer_set_stereo_separation": 9.5,
        },
    ),
    (
        ("vocal", "deess", "pocket"),
        {
            "mixer_vocal_chain": 15.5,
            "mixer_vocal_balance": 14.0,
            "mixer_converge_mix": 11.5,
            "audio_acapella_match": 8.5,
        },
    ),
    (
        ("harmony", "countermelody", "counter melody"),
        {"gen_compose_companion": 15.5, "fl_script_generate": 10.5, "gen_compose_variations": 9.5},
    ),
    (
        ("verse", "intro", "outro", "structure", "arrange"),
        {
            "project_arrange_song": 15.0,
            "audio_extract_structure": 12.5,
            "project_flp_arrange": 12.0,
            "project_tx_queue": 11.0,
        },
    ),
    (
        ("copy", "duplicate"),
        {
            "piano_roll_duplicate": 12.5,
            "project_tx_queue": 11.5,
            "pattern_clone": 11.0,
            "pattern_duplicate_data": 10.5,
        },
    ),
    (
        ("stem", "client"),
        {"mixer_bounce_stems": 15.0, "audio_separate_stems": 14.0, "project_render": 10.5},
    ),
    (
        ("separate", "demucs", "roformer", "bs roformer", "isolate"),
        {"audio_separate_stems": 17.0, "audio_remix_to_flp": 9.0},
    ),
    (
        ("export", "mp3", "wav", "flac", "ogg", "render"),
        {"project_render": 16.5, "mixer_bounce_stems": 11.5, "piano_roll_export_midi": 8.0},
    ),
    (
        ("preview", "hear", "closing", "without closing", "audition", "listen", "loopback"),
        {"project_flp_preview": 15.5, "mixer_listen": 13.5, "audio_capture_live": 11.5},
    ),
    (
        ("undo", "revert", "rollback"),
        {
            "project_undo": 17.5,
            "fl_rollback": 14.0,
            "project_version_rollback": 12.0,
            "mix_checkpoint_restore": 10.0,
        },
    ),
    (
        ("compare", "diff"),
        {
            "project_diff_flp": 13.5,
            "project_version_diff": 13.0,
            "project_versions": 10.0,
            "audio_compare_reference": 11.5,
            "mix_checkpoint_diff": 9.5,
        },
    ),
    (
        ("flp diff", "diff flp"),
        {"project_diff_flp": 24.0, "project_version_diff": 8.0},
    ),
    (
        ("version diff", "snapshot diff", "history diff"),
        {"project_version_diff": 24.0, "project_diff_flp": 8.0},
    ),
    (
        ("version",),
        {
            "project_versions": 15.0,
            "project_version_diff": 11.0,
            "project_version_rollback": 9.0,
        },
    ),
    (
        ("find", "crate", "digger", "sample"),
        {"audio_search_samples": 14.5, "audio_index_samples": 11.0},
    ),
    (
        ("preset", "serum", "vital", "sytrus", "patch"),
        {
            "plugin_patch_mine_search": 14.5,
            "plugin_search_presets": 14.0,
            "plugin_search": 10.5,
            "plugin_patch_morph": 9.0,
        },
    ),
    (
        ("reverb", "delay", "fx", "effect", "send", "parallel"),
        {
            "mixer_load_effect": 14.5,
            "mixer_setup_send": 13.5,
            "mixer_apply_intent": 11.5,
            "mixer_apply_chain": 10.5,
            "mixer_fx_slots": 8.5,
        },
    ),
    (
        ("hum", "mic", "microphone", "sing", "voice", "whistle"),
        {
            "voice_record_and_transcribe": 16.0,
            "voice_to_piano_roll": 14.5,
            "voice_transcribe_file": 13.0,
            "audio_melody_to_piano_roll": 11.5,
        },
    ),
    (
        ("swing", "groove", "humanize", "quantize"),
        {
            "channel_set_swing": 13.0,
            "gen_transfer_groove": 13.0,
            "audio_extract_groove": 12.5,
            "piano_roll_humanize": 12.5,
            "piano_roll_quantize": 10.5,
        },
    ),
    (
        ("strum",),
        {"fl_script_generate": 16.0, "piano_roll_humanize": 13.5, "gen_emit_chord_progression": 11.0},
    ),
    (
        ("dnb", "drum and bass", "jungle", "liquid", "neurofunk", "roller", "flip"),
        {
            "song_to_dnb_flip": 15.0,
            "gen_emit_dnb_groove": 13.5,
            "audio_remix_to_flp": 12.5,
            "gen_list_dnb_styles": 10.0,
            "dnb_build": 12.0,
            "dnb_idea": 11.5,
        },
    ),
    (
        ("jump up", "ragga", "foghorn", "neuro"),
        {"dnb_idea": 16.0, "dnb_build": 15.5, "dnb_sound": 12.0, "gen_emit_dnb_groove": 9.0},
    ),
    (
        ("growl", "talking bass"),
        {"dnb_sound": 22.0, "dnb_build": 8.0},
    ),
    (
        ("jam", "together"),
        {"dnb_jam": 24.0, "dnb_jam_change": 14.0},
    ),
    (
        ("hum", "sing", "beatbox"),
        {"dnb_listen": 16.0},
    ),
    (
        ("release", "finish"),
        {"dnb_release": 14.0},
    ),
    (
        ("lfo", "vfx", "pyscript", "euclidean", "patcher", "lfo controller", "trance gate", "snare roll"),
        {
            "fl_script_generate": 17.5,
            "project_flp_add_automation": 12.0,
            "automation_record_plugin_param": 10.0,
            "fl_script_list": 11.0,
        },
    ),
    (
        ("acapella",),
        {"audio_acapella_match": 17.5, "audio_analyze": 9.0},
    ),
    (
        ("mask", "unmask", "clash"),
        {"mixer_auto_unmask": 16.0, "mixer_compare_masking": 14.0, "mixer_converge_mix": 11.5},
    ),
    (
        ("gain stage", "gain staging", "balance"),
        {"mixer_gain_stage": 14.0, "mixer_balance": 13.5, "mixer_diagnose": 10.0},
    ),
    (
        ("morph", "mutate"),
        {"plugin_patch_morph": 15.0, "plugin_variations": 12.5},
    ),
    (
        ("variation",),
        {"gen_compose_variations": 15.0, "plugin_variations": 13.0, "plugin_patch_morph": 8.0},
    ),
    (
        ("kit", "drum kit"),
        {"audio_build_kit": 16.0, "audio_synthesize_oneshot": 10.5, "gen_emit_drum_pattern_notes": 9.5},
    ),
    (
        ("chord", "progression"),
        {
            "gen_emit_chord_progression": 14.5,
            "piano_roll_add_chord": 12.5,
            "gen_chord_notes": 11.5,
            "audio_transcribe_chords": 11.0,
        },
    ),
    (
        ("bassline",),
        {"gen_emit_bassline": 16.0, "gen_compose_companion": 11.5, "audio_transcribe_bass": 10.5},
    ),
    (
        ("melody",),
        {
            "gen_emit_melody": 13.5,
            "audio_melody_to_piano_roll": 12.5,
            "gen_compose_companion": 11.0,
            "voice_to_piano_roll": 10.5,
        },
    ),
    (
        ("volume", "fader", "db"),
        {"mixer_set_volume_db": 14.0, "mixer_set_volume": 11.5, "channel_set_volume": 9.0},
    ),
    (
        ("style dna", "producer profile"),
        {"project_style_dna": 17.0},
    ),
    (
        ("sketch", "full beat", "beat sketch"),
        {"project_flp_sketch_beat": 17.0, "project_flp_build": 11.0, "audio_build_kit": 10.0},
    ),
    (
        ("delivery", "compliance", "release ready", "tidal", "broadcast"),
        {"audio_delivery_check": 19.0, "audio_loudness_report": 12.0, "mixer_fit_eq2_master": 10.0},
    ),
    (
        ("session console", "console"),
        {"fl_session_console": 24.0},
    ),
    (
        ("freeze", "freeze track"),
        {"mixer_bounce_stems": 20.0, "project_render": 15.0},
    ),
    (
        ("pitch shift",),
        {"channel_set_pitch": 20.0, "piano_roll_transpose": 16.0},
    ),
    (
        ("transpose",),
        {"piano_roll_transpose": 20.0, "project_tx_queue": 14.0, "channel_set_pitch": 10.0},
    ),
    (
        ("connected", "connection", "online", "alive", "reachable", "health"),
        {"fl_ping": 26.0, "fl_bridge_info": 14.0, "fl_reconnect": 12.0},
    ),
    (
        ("stereo", "stereo width", "wider", "width"),
        {"mixer_set_stereo_separation": 18.0, "mixer_apply_intent": 9.0, "plugin_shape_sound": 8.0},
    ),
    (
        ("choke", "cut group", "cut self", "cut_self"),
        {
            "audio_build_kit": 28.0,
            "project_flp_build": 20.0,
            "gen_emit_drum_pattern_notes": 12.0,
            "project_flp_sketch_beat": 9.0,
        },
    ),
    (
        ("chop", "slice"),
        {"audio_slice": 22.0},
    ),
    (
        ("pan",),
        {"mixer_set_pan": 22.0, "channel_set_pan": 18.0},
    ),
    # Search 4.0 producer intents (Wave MP6+MP7 genres, voicings, VFX, reference matching & delivery packs)
    (
        ("amapiano", "log drum", "log_drum"),
        {
            "project_flp_sketch_beat": 20.0,
            "gen_emit_drum_pattern_notes": 17.5,
            "gen_emit_bassline": 14.0,
            "audio_build_kit": 11.0,
            "audio_synthesize_oneshot": 10.0,
        },
    ),
    (
        ("afrobeats", "afrobeat"),
        {
            "project_flp_sketch_beat": 20.0,
            "gen_emit_drum_pattern_notes": 17.5,
            "gen_emit_chord_progression": 13.0,
            "audio_build_kit": 11.0,
        },
    ),
    (
        ("uk_garage", "uk garage", "ukg", "2 step", "2step", "2_step"),
        {
            "project_flp_sketch_beat": 20.0,
            "gen_emit_drum_pattern_notes": 17.5,
            "gen_emit_bassline": 13.5,
            "audio_build_kit": 11.0,
        },
    ),
    (
        ("melodic_techno", "melodic techno"),
        {
            "project_flp_sketch_beat": 20.0,
            "gen_emit_drum_pattern_notes": 16.5,
            "gen_emit_arpeggio": 15.0,
            "gen_emit_bassline": 13.0,
        },
    ),
    (
        ("neosoul", "neo soul", "rnb", "r b"),
        {
            "gen_emit_chord_progression": 19.0,
            "project_flp_sketch_beat": 18.0,
            "gen_emit_drum_pattern_notes": 14.0,
            "gen_emit_bassline": 12.0,
        },
    ),
    (
        ("phonk",),
        {
            "project_flp_sketch_beat": 20.0,
            "gen_emit_drum_pattern_notes": 17.0,
            "audio_build_kit": 13.0,
            "gen_emit_bassline": 12.0,
        },
    ),
    (
        ("slash chord", "slash chords", "extended voicing", "extended voicings", "voicing"),
        {
            "gen_emit_chord_progression": 26.0,
            "gen_chord_notes": 16.0,
            "piano_roll_add_chord": 12.0,
        },
    ),
    (
        ("patcher script", "vfx script"),
        {
            "fl_script_generate": 24.0,
            "fl_script_list": 18.0,
            "fl_script_install": 14.0,
        },
    ),
    (
        ("match reference", "reference mix", "reference track"),
        {
            "mixer_match_reference": 28.0,
            "audio_analyze_reference": 24.0,
            "mixer_auto_match_reference": 22.0,
            "audio_compare_reference": 18.0,
            "mixer_fit_eq2_master": 12.0,
        },
    ),
    (
        ("delivery pack", "beat lease", "lease pack", "stems midi"),
        {
            "project_export_delivery_pack": 44.0,
            "project_render": 18.0,
            "mixer_bounce_stems": 16.0,
            "piano_roll_export_midi": 14.0,
        },
    ),
)

_AUTOMATION_EXEMPT_TERMS = frozenset({
    "automate", "automation", "envelope", "sweep", "ramp", "curve", "lfo", "modulate",
    "modulation", "buildup", "riser", "transition",
})

_META_PENALIZED_TOOLS = frozenset({
    "fl_setup", "fl_call_raw", "fl_batch", "fl_introspect", "fl_run_benchmark",
    "fl_enable_toolsets", "fl_list_toolsets", "fl_search_tools",
})

_META_EXEMPT_TERMS = frozenset({
    "setup", "install", "repair", "doctor", "bridge", "ping", "raw", "batch",
    "introspect", "benchmark", "flbench", "toolset", "toolsets", "catalog",
    "troubleshoot", "reconnect", "connected", "connection", "online", "alive",
    "reachable", "health",
})


def _damerau_distance(a: str, b: str) -> int:
    """Optimal string alignment (Damerau-Levenshtein) distance treating adjacent swaps as cost 1."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev1 = [1] + [0] * lb
    for j in range(1, lb + 1):
        prev1[j] = min(prev2[j] + 1, prev1[j - 1] + 1, prev2[j - 1] + (0 if a[0] == b[j - 1] else 1))
    for i in range(2, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(prev1[j] + 1, cur[j - 1] + 1, prev1[j - 1] + cost)
            if ai == b[j - 2] and j > 1 and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)
            cur[j] = best
        prev2, prev1 = prev1, cur
    return prev1[lb]


def _tokenize_raw(text: str) -> list[str]:
    if not text:
        return []
    expanded = _CAMEL_RE.sub(r"\1 \2", text)
    raw = _TOKEN_RE.findall(expanded.casefold())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        m = _ALPHA_NUM_RE.match(tok)
        if m:
            alpha = m.group(1)
            if alpha not in out:
                out.append(alpha)
    return out


def _stem(token: str) -> str:
    if not token:
        return token
    mapped = _CANONICAL_STEMS.get(token)
    if mapped is not None:
        return mapped
    if len(token) <= 3 or token.isdigit() or token in _PROTECTED_TOKENS:
        return token
    if len(token) >= 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) >= 6 and token.endswith("ing"):
        base = token[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in "bdgmnprt":
            base = base[:-1]
        return _CANONICAL_STEMS.get(base, base)
    if len(token) >= 5 and token.endswith("ed"):
        base = token[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in "bdgmnprt":
            base = base[:-1]
        return _CANONICAL_STEMS.get(base, base)
    if len(token) >= 5 and token.endswith(("ches", "shes", "xes", "zes", "sses")):
        return token[:-2]
    if len(token) >= 4 and token.endswith("s") and not token.endswith(("ss", "us", "is", "os", "as")):
        return _CANONICAL_STEMS.get(token[:-1], token[:-1])
    return token


def _extract_param_metadata(fn: Any) -> tuple[list[str], list[str], list[str]]:
    """Extract (param_names, literal_values, field_descriptions) from a tool function."""
    param_names: list[str] = []
    literal_values: list[str] = []
    field_descs: list[str] = []
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return param_names, literal_values, field_descs
    try:
        hints = get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}

    def _walk_ann(ann: Any) -> None:
        origin = get_origin(ann)
        if origin is Literal:
            for val in get_args(ann):
                if isinstance(val, str):
                    literal_values.append(val)
        elif origin is Annotated:
            args = get_args(ann)
            if args:
                _walk_ann(args[0])
                for item in args[1:]:
                    if isinstance(item, FieldInfo) and isinstance(item.description, str) and item.description:
                        field_descs.append(item.description)
        elif origin in (Union, UnionType, list, tuple, set, frozenset, dict):
            for sub in get_args(ann):
                _walk_ann(sub)

    for pname, param in sig.parameters.items():
        if pname == "ctx" or str(param.annotation).endswith("Context"):
            continue
        ann = hints.get(pname, param.annotation)
        if get_origin(ann) is Annotated and ResponseOption in get_args(ann)[1:]:
            continue
        param_names.append(pname)
        _walk_ann(ann)
    return param_names, literal_values, field_descs


@dataclass(frozen=True)
class _ToolDoc:
    name: str
    name_low: str
    short_action_low: str
    raw_name_tokens: frozenset[str]
    name_tf: Counter[str]
    title_tf: Counter[str]
    group_tf: Counter[str]
    param_tf: Counter[str]
    literal_tf: Counter[str]
    field_desc_tf: Counter[str]
    summary_tf: Counter[str]
    doc_tf: Counter[str]
    all_tokens: frozenset[str]
    dl: float


# These operations share vocabulary across three independent collections.
# Resolve an explicit subject before fuzzy matching can turn names into verbs.
_COLLECTION_OPS = {
    #             mute          solo          rename            color              count          list
    "playlist": ("mute_track", "solo_track", "set_track_name", "set_track_color", "track_count", "all_tracks"),
    "mixer":    ("mute",       "solo",       "set_name",       "set_color",       "count",       "all_tracks"),
    "channel":  ("mute",       "solo",       "set_name",       "set_color",       "count",       "all"),
}
_LIST_VERBS = frozenset({"list", "show", "display", "enumerate"})
# Search stopwords include verbs such as "add" and "set". They change the
# meaning of a request like "show me how to add effects" and must survive here.
_READ_FILLER = _LIST_VERBS | {
    "a", "an", "the", "my", "our", "this", "that", "me", "i", "we", "you",
    "can", "could", "would", "please", "give", "do", "does", "is", "are",
    "in", "on", "of", "for", "from", "all",
    "count", "many", "each", "every", "total", "altogether", "there", "have", "number", "project",
}
# Only complete, direct edit requests qualify. Keep the ordinary ranking when
# other words specify a different operation, destination, selector or preview.
_EDIT_FILLER = {"a", "an", "the", "my", "this", "that", "please", "just", "selected", "number"}
_EDIT_TARGETS = {
    "playlist": ("playlist", r"(?:track|lane)"),
    "mixer": ("mixer", r"(?:insert|track)"),
    "channel": ("channel rack", r"(?:rack )?channel"),
}
_SHORT_LABEL = r"[a-z][a-z0-9]*(?: [a-z][a-z0-9]*)?"


def _collection_read(tokens: list[str], subject: str, counting: bool) -> str | None:
    # Boost a generic list/count only when the collection itself is the object.
    # Extra nouns (including ones we don't know yet) should go to normal search.
    if subject == "channel" and tokens[-1] == "channel" and "of" in tokens:
        # A channel name can qualify the steps, e.g. "steps of the bass channel".
        owner = tokens.index("of")
        if (owner and tokens[owner - 1] in {"steps", "sequence"}
                and re.fullmatch(r"(?:the |my )?" + _SHORT_LABEL, " ".join(tokens[owner + 1:-1]))):
            tokens = tokens[:owner]
    objects = {_stem(t) for t in tokens if t not in _READ_FILLER and not t.isdigit()}
    if "many" in tokens:
        objects.discard("how")
    objects -= {subject, "rack" if subject == "channel" else "track"}
    if subject == "mixer":
        objects.discard("insert")
        if (not counting and set(tokens) & {"plugins", "effects", "fx", "slots"}
                and objects <= {"plugin", "effect", "fx", "slot"}):
            return "mixer_fx_slots"
    elif subject == "playlist":
        objects.discard("lane")
    elif not counting and (objects == {"step", "sequence"} or (objects == {"step"} and "steps" in tokens)):
        return "channel_get_step_sequence"
    if objects:
        return None
    *_, count, show = _COLLECTION_OPS[subject]
    if counting:
        return f"{subject}_{count}"
    if set(tokens) & {"every", "each", "tracks", "inserts", "channels", "lanes"}:
        return f"{subject}_{show}"
    return None


def _collection_intent(tokens: list[str]) -> str | None:
    words = {_stem(t) for t in tokens}
    subjects = words.intersection(_COLLECTION_OPS)
    listing = bool(words & _LIST_VERBS)
    counting = "count" in words or {"how", "many"} <= words
    # "Show the number of tracks" needs a count. Default lists skip unnamed
    # tracks, and "show track number 2" asks about a single item.
    if listing and ("total" in tokens or ("number", "of") in zip(tokens, tokens[1:])):
        counting = True
    if len(subjects) == 1 and (listing or counting):
        return _collection_read(tokens, subjects.pop(), counting)

    if not subjects or listing or counting:
        return None
    # Labels can be free text. Never consume a scope or mode as part of a name.
    if words & {"any", "all", "both", "each", "every", "dry", "preview", "offline", "flp", "regex"}:
        return None
    request = " ".join(t for t in tokens if t not in _EDIT_FILLER)
    request = re.sub(r"^(?:can|could|would) you ", "", request)
    if subjects == {"channel", "mixer"}:
        if re.fullmatch(r"route (?:[a-z]+ )?channel(?: \d+)? to mixer (?:insert|track) \d+", request):
            return "channel_route_to_mixer"
        return None
    if len(subjects) != 1 or sum(t.isdigit() for t in tokens) > 1:
        return None
    subject = subjects.pop()
    location, item = _EDIT_TARGETS[subject]
    # Require the domain on the item or in a location phrase, never just in its new name.
    command = request.removeprefix(f"in {location} ").removesuffix(f" in {location}").removesuffix(f" on {location}")
    if command == request and subject != "channel":
        item = rf"{location} {item}"
    target = rf"{item}(?: \d+| (?:called|named) {_SHORT_LABEL})?"
    if command != request:
        target = rf"(?:{target}|\d+)"
    mute, solo, rename, color, *_ = _COLLECTION_OPS[subject]
    toggle = re.fullmatch(
        rf"(mute|unmute|solo|unsolo) {target}(?: for (?:now|take|moment))?", command,
    )
    if toggle:
        action = solo if "solo" in toggle[1] else mute
    elif re.fullmatch(rf"i (?:need|want) (?:{_SHORT_LABEL} )?{target} (?:muted|soloed)", command):
        action = solo if command.endswith("soloed") else mute
    elif re.fullmatch(rf"{target} needs (?:muting|soloing)", command):
        action = solo if command.endswith("soloing") else mute
    elif re.fullmatch(rf"(?:rename|(?:set|change) name of) {target}(?: to {_SHORT_LABEL})?", command):
        action = rename
    elif re.fullmatch(rf"(?:set|change) {target} colou?r|(?:(?:set|change) )?{target} colou?r to {_SHORT_LABEL}", command):
        action = color
    elif re.fullmatch(rf"(?:make|set|change) colou?r of {target}(?: [a-z]+| to {_SHORT_LABEL})?", command):
        action = color
    else:
        return None
    return f"{subject}_{action}"


class _SearchIndex:
    """In-memory BM25 + field-weighted producer search index built lazily from the tool catalog."""

    def __init__(self, catalog: dict[str, ToolSpec]) -> None:
        router_lookup = build_router_lookup(
            catalog, disabled=set(), unsupported=set(), include_unsupported=True,
        )
        self.docs: dict[str, _ToolDoc] = {}
        df: Counter[str] = Counter()
        total_dl = 0.0
        # Repeated docstring words only. Discard this cache with the build,
        # and never retain producer input.
        stem = cache(_stem)

        def tokens(text: str) -> list[str]:
            return [stem(t) for t in _tokenize_raw(text)]

        for name, spec in catalog.items():
            r_info = router_lookup.get(name)
            r_name = r_info[0] if r_info else ""
            short_action = r_info[1] if r_info else name
            raw_name = _tokenize_raw(f"{name} {short_action}")
            name_tf = Counter(stem(t) for t in raw_name)
            title_tf = Counter(tokens(spec.title))
            group_text = f"{spec.group} {r_name.removeprefix('fl_')}"
            group_tf = Counter(tokens(group_text))
            p_names, lits, f_descs = _extract_param_metadata(spec.fn)
            param_tf = Counter(tokens(" ".join(p_names)))
            lit_tokens: list[str] = []
            for lv in (*lits, *_EXTRA_LITERAL_TOKENS.get(name, ())):
                lit_low = lv.strip().casefold()
                if lit_low:
                    lit_tokens.append(lit_low)
                lit_tokens.extend(tokens(lv))
            literal_tf = Counter(lit_tokens)
            field_desc_tf = Counter(tokens(" ".join(f_descs)))
            summary_tf = Counter(tokens(spec.summary))
            doc_tf = Counter(tokens(spec.description))
            all_toks = frozenset(
                name_tf.keys()
                | title_tf.keys()
                | group_tf.keys()
                | param_tf.keys()
                | literal_tf.keys()
                | field_desc_tf.keys()
                | summary_tf.keys()
                | doc_tf.keys()
            )
            dl = float(
                sum(name_tf.values())
                + sum(title_tf.values())
                + sum(literal_tf.values())
                + sum(param_tf.values())
                + sum(summary_tf.values())
                + 0.4 * sum(field_desc_tf.values())
                + 0.3 * sum(doc_tf.values())
            )
            total_dl += dl
            for tok in all_toks:
                df[tok] += 1
            self.docs[name] = _ToolDoc(
                name=name,
                name_low=name.casefold(),
                short_action_low=short_action.casefold(),
                raw_name_tokens=frozenset(raw_name),
                name_tf=name_tf,
                title_tf=title_tf,
                group_tf=group_tf,
                param_tf=param_tf,
                literal_tf=literal_tf,
                field_desc_tf=field_desc_tf,
                summary_tf=summary_tf,
                doc_tf=doc_tf,
                all_tokens=all_toks,
                dl=max(1.0, dl),
            )
        n_docs = max(1, len(self.docs))
        self.avg_dl = max(1.0, total_dl / n_docs)
        self.idf: dict[str, float] = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self.vocab: list[str] = sorted(tok for tok in df if len(tok) >= 4)
        syn_words = {k for k in _PRODUCER_SYNONYMS if " " not in k}
        trigger_words = {trig for triggers, _ in _INTENT_BOOSTS for trig in triggers if " " not in trig}
        self.known_tokens: frozenset[str] = (
            frozenset(self.idf)
            | syn_words
            | set(_CANONICAL_STEMS)
            | trigger_words
            | _STOPWORDS
        )
        self.priority_vocab: frozenset[str] = frozenset(syn_words | trigger_words | set(_CANONICAL_STEMS))
        fuzzy_pool = (
            set(self.vocab)
            | {w for w in syn_words if len(w) >= 4}
            | {w for w in _CANONICAL_STEMS if len(w) >= 4}
            | {w for w in trigger_words if len(w) >= 4}
        ) - _STOPWORDS
        self.fuzzy_vocab: list[str] = sorted(fuzzy_pool)
        self.identifier_map: dict[str, list[str]] = {}
        for doc in self.docs.values():
            self.identifier_map.setdefault(doc.name_low, []).append(doc.name)
            self.identifier_map.setdefault(doc.short_action_low, []).append(doc.name)
        self.identifiers: list[str] = sorted(self.identifier_map)

    def _phrase_matches(self, phrase: str, norm_query: str, q_token_set: set[str]) -> bool:
        if " " in phrase:
            return f" {phrase} " in f" {norm_query} "
        return phrase in q_token_set

    def _score_doc(
        self,
        doc: _ToolDoc,
        spec: ToolSpec,
        *,
        q_norm: str,
        raw_tokens: list[str],
        primary_tokens: list[str],
        expanded_tokens: set[str],
        verb_hints: set[str],
        intent_boosts: dict[str, float],
        has_auto_intent: bool,
        has_meta_intent: bool,
    ) -> float:
        score = 0.0
        # 1. Exact identifier or underscore-substring hits
        if q_norm == doc.name_low or q_norm == doc.short_action_low:
            score += 200.0
        elif "_" in q_norm and (q_norm in doc.name_low or q_norm in doc.short_action_low):
            score += 90.0
        elif len(raw_tokens) == 1 and raw_tokens[0] in doc.raw_name_tokens:
            score += 18.0

        # Also check exact literal token match (e.g. "vocal_pocket", "bs_roformer", "dnb_roller")
        if "_" in q_norm and q_norm in doc.literal_tf:
            score += 75.0

        # 2. BM25 field-weighted scoring
        k1 = 1.4
        b = 0.35
        dl_norm = 1.0 - b + b * (doc.dl / self.avg_dl)
        matched_primary = 0
        for tok in primary_tokens:
            if tok not in doc.all_tokens:
                continue
            tf = (
                5.5 * doc.name_tf.get(tok, 0)
                + 3.6 * doc.title_tf.get(tok, 0)
                + 3.0 * doc.literal_tf.get(tok, 0)
                + 2.2 * doc.param_tf.get(tok, 0)
                + 1.9 * doc.summary_tf.get(tok, 0)
                + 1.6 * doc.group_tf.get(tok, 0)
                + 1.3 * doc.field_desc_tf.get(tok, 0)
                + 0.7 * doc.doc_tf.get(tok, 0)
            )
            if tf > 0.0:
                matched_primary += 1
                idf = self.idf.get(tok, 1.0)
                score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * dl_norm))

        for tok in expanded_tokens:
            if tok not in doc.all_tokens:
                continue
            tf = (
                4.5 * doc.name_tf.get(tok, 0)
                + 3.0 * doc.title_tf.get(tok, 0)
                + 2.5 * doc.literal_tf.get(tok, 0)
                + 1.6 * doc.param_tf.get(tok, 0)
                + 1.4 * doc.summary_tf.get(tok, 0)
                + 1.2 * doc.group_tf.get(tok, 0)
                + 0.8 * doc.field_desc_tf.get(tok, 0)
                + 0.4 * doc.doc_tf.get(tok, 0)
            )
            if tf > 0.0:
                idf = self.idf.get(tok, 1.0)
                score += 0.42 * idf * ((tf * (k1 + 1.0)) / (tf + k1 * dl_norm))

        # 3. Query coverage bonus when multiple substantive tokens match the same tool
        if len(primary_tokens) >= 2 and matched_primary > 0:
            coverage = matched_primary / len(primary_tokens)
            score *= 0.68 + 0.32 * coverage
            if matched_primary == len(primary_tokens):
                score += 4.5

        # 4. Curated producer intent boosts
        boost = intent_boosts.get(doc.name, 0.0)
        if boost > 0.0:
            score += boost

        if score <= 0.0:
            return 0.0

        # 5. Mild verb hint tie-breaker ("set bpm" -> *_set_*, "add chord" -> *_add_*)
        if verb_hints:
            for pattern in verb_hints:
                if pattern in doc.name_low:
                    score += 1.2
                    break

        # 6. Prefer primary action tools over secondary automation-recording and meta/setup tools
        if spec.group == "automation" and not has_auto_intent and q_norm != doc.name_low:
            score *= 0.55
        if doc.name in _META_PENALIZED_TOOLS and not has_meta_intent and q_norm != doc.name_low:
            score *= 0.32

        return score

    def search(
        self,
        query: str,
        candidates: list[ToolSpec],
    ) -> list[tuple[float, ToolSpec]]:
        q_norm = query.strip().casefold()
        if not q_norm:
            return [(0.0, spec) for spec in sorted(candidates, key=lambda s: s.name)]

        raw_tokens = _tokenize_raw(q_norm)
        norm_phrase = " ".join(_TOKEN_RE.findall(q_norm))
        verb_hints: set[str] = set()
        for t in raw_tokens:
            if t in _VERB_HINT_MAP:
                verb_hints.update(_VERB_HINT_MAP[t])

        substantive_raw = [t for t in raw_tokens if t not in _STOPWORDS]
        if not substantive_raw:
            substantive_raw = list(raw_tokens)

        # Per-token fuzzy typo correction BEFORE scoring so multi-word typos hit
        # BM25, synonym expansion, and curated intent boosts on the first pass.
        primary_tokens: list[str] = []
        seen_primary: set[str] = set()
        expanded_tokens: set[str] = set()
        corrected_map: dict[str, str] = {}
        corrected_extras: set[str] = set()
        for tok in substantive_raw:
            st = _stem(tok)
            if (
                len(tok) >= 4
                and not tok.isdigit()
                and tok not in self.known_tokens
                and st not in self.known_tokens
            ):
                matches = difflib.get_close_matches(tok, self.fuzzy_vocab, n=6, cutoff=0.72)
                if not matches and st != tok and len(st) >= 4:
                    matches = difflib.get_close_matches(st, self.fuzzy_vocab, n=6, cutoff=0.72)
                if matches:
                    matches.sort(
                        key=lambda cand: (
                            _damerau_distance(tok, cand),
                            0 if cand in self.priority_vocab else 1,
                            -difflib.SequenceMatcher(None, tok, cand).ratio(),
                            abs(len(tok) - len(cand)),
                            cand,
                        )
                    )
                    best = matches[0]
                    corrected_map[tok] = best
                    corrected_extras.add(best)
                    best_stem = _stem(best)
                    corrected_extras.add(best_stem)
                    if best_stem not in seen_primary:
                        primary_tokens.append(best_stem)
                        seen_primary.add(best_stem)
                    if len(matches) > 1 and _damerau_distance(tok, matches[1]) <= _damerau_distance(tok, best):
                        alt_stem = _stem(matches[1])
                        if alt_stem not in seen_primary:
                            expanded_tokens.add(alt_stem)
                    continue
            if st not in seen_primary:
                primary_tokens.append(st)
                seen_primary.add(st)

        # Keep full underscore-separated literals like "vocal_pocket" as a primary query token too
        if "_" in q_norm and q_norm not in seen_primary:
            primary_tokens.append(q_norm)
            seen_primary.add(q_norm)

        if corrected_map:
            rebuilt_words = [corrected_map.get(w, w) for w in _TOKEN_RE.findall(q_norm)]
            corrected_phrase = " ".join(rebuilt_words)
            effective_raw = [corrected_map.get(t, t) for t in raw_tokens]
        else:
            corrected_phrase = norm_phrase
            effective_raw = raw_tokens

        q_match_set = set(effective_raw) | set(primary_tokens) | corrected_extras

        # Synonym expansion & curated intent boosts (word-boundary matched on corrected raw + stemmed + phrases)
        for phrase, syns in _PRODUCER_SYNONYMS.items():
            if self._phrase_matches(phrase, corrected_phrase, q_match_set):
                for s in syns:
                    st = _stem(s)
                    if st not in seen_primary:
                        expanded_tokens.add(st)

        intent_boosts: dict[str, float] = {}
        has_analyze_gate = bool(q_match_set & _ANALYZE_GATE_TERMS)
        has_chord_audio_copy = ("chord" in q_match_set) and bool(q_match_set & _CHORD_AUDIO_CONTEXT_TERMS)
        has_delivery_pack = (
            "delivery pack" in corrected_phrase
            or "beat lease" in corrected_phrase
            or "lease pack" in corrected_phrase
            or {"delivery", "pack"} <= q_match_set
            or {"export", "stem", "midi"} <= q_match_set
        )
        for triggers, boosts in _INTENT_BOOSTS:
            if triggers == ("bpm", "tempo") and has_analyze_gate:
                continue
            if triggers == ("copy", "duplicate") and has_chord_audio_copy:
                continue
            if triggers == ("delivery", "compliance", "release ready", "tidal", "broadcast") and has_delivery_pack:
                continue
            if any(self._phrase_matches(trig, corrected_phrase, q_match_set) for trig in triggers):
                for tname, weight in boosts.items():
                    intent_boosts[tname] = intent_boosts.get(tname, 0.0) + weight

        # Contextual Round-5 / Search 3.5 intent boosts (fast-model & audio-first precision)
        exact_alias_hits = _EXACT_QUERY_ALIASES.get(q_norm)
        if exact_alias_hits:
            for tname, weight in exact_alias_hits.items():
                intent_boosts[tname] = intent_boosts.get(tname, 0.0) + weight

        if "version" in q_match_set and not (q_match_set & {"compare", "diff", "rollback", "revert"}):
            intent_boosts["project_versions"] = intent_boosts.get("project_versions", 0.0) + 22.0
            if q_match_set & {"list", "saved", "history", "all", "show"}:
                intent_boosts["project_versions"] = intent_boosts.get("project_versions", 0.0) + 10.0

        if ("acid" in q_match_set or "303" in q_match_set) and "bassline" not in q_match_set:
            intent_boosts["plugin_design_to_target"] = intent_boosts.get("plugin_design_to_target", 0.0) + 34.0
            intent_boosts["plugin_shape_sound"] = intent_boosts.get("plugin_shape_sound", 0.0) + 26.0
        elif "plan" in q_match_set and (q_match_set & {"sound", "synth", "design", "target"}):
            intent_boosts["plugin_design_to_target"] = intent_boosts.get("plugin_design_to_target", 0.0) + 26.0
            intent_boosts["plugin_shape_sound"] = intent_boosts.get("plugin_shape_sound", 0.0) + 18.0

        if "dnb" in q_match_set or "drum and bass" in corrected_phrase:
            if q_match_set & {"compare", "versus", "vs"}:
                intent_boosts["dnb_compare"] = intent_boosts.get("dnb_compare", 0.0) + 40.0
            # "recreate" would be corrected to "create", so look at the words as typed.
            elif (q_match_set | set(raw_tokens)) & {"reference", "analyze", "analysis", "recreate", "transcribe"}:
                intent_boosts["dnb_analyze"] = intent_boosts.get("dnb_analyze", 0.0) + 40.0
            elif (q_match_set | set(raw_tokens)) & {"release", "finish", "master", "mp3", "stems"}:
                intent_boosts["dnb_release"] = intent_boosts.get("dnb_release", 0.0) + 40.0
            elif q_match_set & {"preview", "listen", "hear", "audition"}:
                intent_boosts["dnb_preview"] = intent_boosts.get("dnb_preview", 0.0) + 40.0
            elif not q_match_set & {"flip", "remix", "stem", "groove", "pattern"}:
                intent_boosts["dnb_build"] = intent_boosts.get("dnb_build", 0.0) + 14.0
                intent_boosts["dnb_idea"] = intent_boosts.get("dnb_idea", 0.0) + 12.0

        if (
            (q_match_set & {"drum", "breakbeat", "break"})
            and (q_match_set & {"midi", "transcribe", "extract"})
            and "groove" not in q_match_set
        ):
            intent_boosts["audio_transcribe_drums"] = intent_boosts.get("audio_transcribe_drums", 0.0) + 36.0

        if (q_match_set & {"patch", "preset", "steal", "harvest"}) and (
            q_match_set & {"flp", "another", "steal", "harvest", "mine", "project"}
        ):
            intent_boosts["plugin_patch_mine_search"] = intent_boosts.get("plugin_patch_mine_search", 0.0) + 34.0
            intent_boosts["plugin_patch_mine_index"] = intent_boosts.get("plugin_patch_mine_index", 0.0) + 24.0

        # "add a bass synth" / "load Serum" ask for a new channel; "add a bass synth pattern" doesn't.
        if (
            q_match_set & {"add", "load", "insert", "open", "new"}
            and q_match_set & _INSTRUMENT_TERMS
            and not q_match_set & _NOT_AN_INSTRUMENT_TERMS
        ):
            intent_boosts["channel_load_instrument"] = intent_boosts.get("channel_load_instrument", 0.0) + 34.0

        if (q_match_set & {"hum", "sing", "voice", "whistle"}) and (
            q_match_set & {"midi", "transcribe", "file"}
        ):
            intent_boosts["voice_transcribe_file"] = intent_boosts.get("voice_transcribe_file", 0.0) + 20.0
            intent_boosts["voice_to_piano_roll"] = intent_boosts.get("voice_to_piano_roll", 0.0) + 16.0

        if (
            "midi" in q_match_set
            and (q_match_set & {"flp", "project"})
            and (q_match_set & {"import", "convert"} or "into" in effective_raw or "to" in effective_raw)
        ):
            intent_boosts["project_midi_to_flp"] = intent_boosts.get("project_midi_to_flp", 0.0) + 34.0

        # Contextual Round-3 intent boosts (disambiguation & co-occurrence precision)
        if "running" in q_match_set and (q_match_set & {"fl", "studio", "bridge"}) and "job" not in q_match_set:
            intent_boosts["fl_ping"] = intent_boosts.get("fl_ping", 0.0) + 26.0
            intent_boosts["fl_bridge_info"] = intent_boosts.get("fl_bridge_info", 0.0) + 12.0

        if (
            (q_match_set & {"split", "splitting", "separate", "isolate"})
            and (q_match_set & _STEM_SPLIT_TARGET_TERMS)
            and not (q_match_set & {"chord", "structure", "groove"})
        ):
            intent_boosts["audio_separate_stems"] = intent_boosts.get("audio_separate_stems", 0.0) + 30.0
            intent_boosts["audio_remix_to_flp"] = intent_boosts.get("audio_remix_to_flp", 0.0) + 10.0

        if "bridge" in q_match_set:
            is_fl_bridge = bool(q_match_set & _FL_BRIDGE_CONTEXT_TERMS) and not bool(
                q_match_set & _SONG_BRIDGE_CONTEXT_TERMS
            )
            if is_fl_bridge:
                intent_boosts["fl_setup"] = intent_boosts.get("fl_setup", 0.0) + 32.0
                intent_boosts["fl_reconnect"] = intent_boosts.get("fl_reconnect", 0.0) + 22.0
                intent_boosts["fl_ping"] = intent_boosts.get("fl_ping", 0.0) + 16.0
                intent_boosts["fl_bridge_info"] = intent_boosts.get("fl_bridge_info", 0.0) + 14.0
                for s in ("setup", "repair", "doctor", "reconnect", "midi"):
                    if s not in seen_primary:
                        expanded_tokens.add(s)
            else:
                intent_boosts["project_arrange_song"] = intent_boosts.get("project_arrange_song", 0.0) + 16.0
                intent_boosts["audio_extract_structure"] = intent_boosts.get("audio_extract_structure", 0.0) + 12.5
                intent_boosts["project_flp_arrange"] = intent_boosts.get("project_flp_arrange", 0.0) + 12.0
                intent_boosts["project_tx_queue"] = intent_boosts.get("project_tx_queue", 0.0) + 11.0
                for s in ("arrange", "section", "structure", "tx"):
                    if s not in seen_primary:
                        expanded_tokens.add(s)

        if (q_match_set & {"stereo", "wide", "width", "wider"}) and (
            q_match_set & {"width", "wide", "wider", "shaper", "mono", "separation"}
        ):
            intent_boosts["mixer_set_stereo_separation"] = (
                intent_boosts.get("mixer_set_stereo_separation", 0.0) + 14.0
            )

        if (q_match_set & {"mud", "muddy", "clash", "mask", "unmask"}) and (
            "between" in q_match_set
            or bool(q_match_set & {"clash", "mask", "unmask"})
            or len(q_match_set & {"bass", "kick", "vocal", "lead", "synth", "guitar", "piano", "pad", "808"}) >= 2
        ):
            intent_boosts["mixer_auto_unmask"] = intent_boosts.get("mixer_auto_unmask", 0.0) + 22.0
            intent_boosts["mixer_compare_masking"] = intent_boosts.get("mixer_compare_masking", 0.0) + 12.0

        if has_chord_audio_copy:
            intent_boosts["audio_transcribe_chords"] = (
                intent_boosts.get("audio_transcribe_chords", 0.0) + 28.0
            )

        # Contextual Round-2 intent boosts (co-occurrence precision without breaking single-word queries)
        if has_delivery_pack:
            intent_boosts["project_export_delivery_pack"] = intent_boosts.get("project_export_delivery_pack", 0.0) + 36.0
            intent_boosts["project_render"] = intent_boosts.get("project_render", 0.0) + 14.0
            intent_boosts["mixer_bounce_stems"] = intent_boosts.get("mixer_bounce_stems", 0.0) + 12.0
            intent_boosts["piano_roll_export_midi"] = intent_boosts.get("piano_roll_export_midi", 0.0) + 10.0

        if "reference" in q_match_set and (q_match_set & {"match", "mix", "analyze", "compare", "master", "track"}):
            intent_boosts["mixer_match_reference"] = intent_boosts.get("mixer_match_reference", 0.0) + 24.0
            intent_boosts["audio_analyze_reference"] = intent_boosts.get("audio_analyze_reference", 0.0) + 20.0
            intent_boosts["mixer_auto_match_reference"] = intent_boosts.get("mixer_auto_match_reference", 0.0) + 18.0
            intent_boosts["audio_compare_reference"] = intent_boosts.get("audio_compare_reference", 0.0) + 15.0

        if not has_delivery_pack and (q_match_set & _STREAMING_DELIVERY_TERMS):
            if (
                (q_match_set & _DELIVERY_CHECK_TERMS)
                or "true peak" in corrected_phrase
                or ((q_match_set & {"loud", "lufs"}) and "master" not in q_match_set)
            ):
                intent_boosts["audio_delivery_check"] = intent_boosts.get("audio_delivery_check", 0.0) + 28.0

        if (
            "beat" in q_match_set
            and not (q_match_set & {"kit", "swing", "groove", "humanize", "quantize", "lease", "pack"})
            and (
                bool(
                    q_match_set
                    & {
                        "sketch", "make", "create", "trap", "drill", "house", "dark", "lofi", "dnb",
                        "amapiano", "afrobeat", "afrobeats", "ukg", "garage", "techno", "neosoul", "rnb", "phonk",
                    }
                )
                or "make beat" in corrected_phrase
                or "make a beat" in corrected_phrase
                or "beat sketch" in corrected_phrase
            )
        ):
            intent_boosts["project_flp_sketch_beat"] = intent_boosts.get("project_flp_sketch_beat", 0.0) + 26.0

        if (
            (q_norm == "dark_trap" or "dark trap" in corrected_phrase or {"dark", "trap"} <= q_match_set)
            and not (q_match_set & {"kit", "drum", "sample", "oneshot"})
        ):
            intent_boosts["project_flp_sketch_beat"] = intent_boosts.get("project_flp_sketch_beat", 0.0) + 28.0

        if (q_match_set & {"swap", "replace"}) and (
            q_match_set & {"sample", "kick", "snare", "hat", "hihat", "clap", "808", "drum", "oneshot", "perc"}
        ):
            intent_boosts["project_tx_queue"] = intent_boosts.get("project_tx_queue", 0.0) + 26.0

        if (
            ("buildup" in q_match_set or "build up" in corrected_phrase)
            and (q_match_set & {"snare", "roll", "generate", "script", "pyscript", "vfx", "patcher"})
        ) or ("lfo controller" in corrected_phrase):
            intent_boosts["fl_script_generate"] = intent_boosts.get("fl_script_generate", 0.0) + 24.0
            intent_boosts["fl_script_list"] = intent_boosts.get("fl_script_list", 0.0) + 8.0

        if (
            (q_match_set & {"detect", "analyze", "analyse", "find"})
            and (q_match_set & {"bpm", "tempo", "key"})
            and "acapella" not in q_match_set
        ):
            intent_boosts["audio_analyze"] = intent_boosts.get("audio_analyze", 0.0) + 24.0

        target = _collection_intent(raw_tokens)
        if target:
            intent_boosts[target] = intent_boosts.get(target, 0.0) + 32.0
        elif "mute" in q_match_set:
            if "channel" in q_match_set and "track" not in q_match_set:
                intent_boosts["channel_mute"] = intent_boosts.get("channel_mute", 0.0) + 20.0
                intent_boosts["mixer_mute"] = intent_boosts.get("mixer_mute", 0.0) + 12.0
            else:
                intent_boosts["mixer_mute"] = intent_boosts.get("mixer_mute", 0.0) + 18.0
                intent_boosts["channel_mute"] = intent_boosts.get("channel_mute", 0.0) + 14.0

        if not target and "solo" in q_match_set:
            if "channel" in q_match_set and "track" not in q_match_set:
                intent_boosts["channel_solo"] = intent_boosts.get("channel_solo", 0.0) + 20.0
                intent_boosts["mixer_solo"] = intent_boosts.get("mixer_solo", 0.0) + 12.0
            else:
                intent_boosts["mixer_solo"] = intent_boosts.get("mixer_solo", 0.0) + 18.0
                intent_boosts["channel_solo"] = intent_boosts.get("channel_solo", 0.0) + 14.0

        if (
            (q_match_set & {"roll", "triplet", "pattern"})
            and (q_match_set & {"hihat", "hat", "drum", "triplet"})
            and not ("buildup" in q_match_set or "build up" in corrected_phrase or "snare roll" in corrected_phrase)
        ):
            intent_boosts["gen_emit_drum_pattern_notes"] = intent_boosts.get("gen_emit_drum_pattern_notes", 0.0) + 10.0

        if "sidechain" in q_match_set:
            intent_boosts["mixer_setup_sidechain"] = intent_boosts.get("mixer_setup_sidechain", 0.0) + 10.0

        # Search 4.0 Round-8 disambiguation:
        # 1) Musical/motif/melody/audition variations -> gen_compose_variations #1;
        #    plugin/synth/preset patch variations -> plugin_variations #1.
        if "variation" in q_match_set:
            has_plugin_var_ctx = bool(q_match_set & _PLUGIN_VARIATION_CONTEXT_TERMS)
            has_musical_var_ctx = bool(q_match_set & _MUSICAL_VARIATION_CONTEXT_TERMS)
            if has_plugin_var_ctx and not has_musical_var_ctx:
                if "morph" not in q_match_set:
                    intent_boosts["plugin_variations"] = intent_boosts.get("plugin_variations", 0.0) + 28.0
                    intent_boosts["plugin_patch_morph"] = intent_boosts.get("plugin_patch_morph", 0.0) + 6.0
            else:
                intent_boosts["gen_compose_variations"] = intent_boosts.get("gen_compose_variations", 0.0) + 30.0
                if "audition" in q_match_set:
                    intent_boosts["plugin_variations"] = intent_boosts.get("plugin_variations", 0.0) + 8.0

        # 2) Direct FLP file diff/compare -> project_diff_flp #1;
        #    version/snapshot/history diff -> project_version_diff #1.
        if q_match_set & {"diff", "compare"}:
            has_version_diff_ctx = bool(q_match_set & _VERSION_DIFF_CONTEXT_TERMS)
            has_checkpoint_ctx = bool(q_match_set & {"checkpoint", "mix", "mixer"})
            has_reference_ctx = "reference" in q_match_set
            if has_version_diff_ctx and not has_checkpoint_ctx:
                intent_boosts["project_version_diff"] = intent_boosts.get("project_version_diff", 0.0) + 28.0
            elif (
                ("flp" in q_match_set or "file" in q_match_set)
                and not has_checkpoint_ctx
                and not has_reference_ctx
            ):
                intent_boosts["project_diff_flp"] = intent_boosts.get("project_diff_flp", 0.0) + 32.0

        has_auto_intent = bool(q_match_set & _AUTOMATION_EXEMPT_TERMS)
        has_meta_intent = bool(q_match_set & _META_EXEMPT_TERMS)

        scored: list[tuple[float, ToolSpec]] = []
        for spec in candidates:
            doc = self.docs.get(spec.name)
            if doc is None:
                continue
            sc = self._score_doc(
                doc,
                spec,
                q_norm=q_norm,
                raw_tokens=effective_raw,
                primary_tokens=primary_tokens,
                expanded_tokens=expanded_tokens,
                verb_hints=verb_hints,
                intent_boosts=intent_boosts,
                has_auto_intent=has_auto_intent,
                has_meta_intent=has_meta_intent,
            )
            if sc > 0.0:
                scored.append((sc, spec))

        # Edit-distance fuzzy fallback when primary search yields zero matches
        if not scored:
            fuzzy_boosts: dict[str, float] = {}
            for hit_id in difflib.get_close_matches(q_norm, self.identifiers, n=5, cutoff=0.62):
                ratio = difflib.SequenceMatcher(None, q_norm, hit_id).ratio()
                for tname in self.identifier_map.get(hit_id, ()):
                    fuzzy_boosts[tname] = max(fuzzy_boosts.get(tname, 0.0), 30.0 * ratio)
            fuzzy_tokens: set[str] = set()
            for tok in primary_tokens:
                if len(tok) >= 4:
                    for close in difflib.get_close_matches(tok, self.vocab, n=3, cutoff=0.78):
                        fuzzy_tokens.add(close)
            if fuzzy_boosts or fuzzy_tokens:
                for spec in candidates:
                    doc = self.docs.get(spec.name)
                    if doc is None:
                        continue
                    sc = self._score_doc(
                        doc,
                        spec,
                        q_norm=q_norm,
                        raw_tokens=raw_tokens,
                        primary_tokens=sorted(fuzzy_tokens),
                        expanded_tokens=set(),
                        verb_hints=verb_hints,
                        intent_boosts=fuzzy_boosts,
                        has_auto_intent=has_auto_intent,
                        has_meta_intent=has_meta_intent,
                    )
                    if sc > 0.0:
                        scored.append((sc, spec))

        scored.sort(key=lambda item: (-round(item[0], 6), item[1].name))
        return scored


_MCPB_PLACEHOLDER_RE = re.compile(r"^\$\{[^{}]+\}$")


def _env_names(key: str) -> set[str]:
    return _names(os.environ.get(key, ""))


def _names(raw: str) -> set[str]:
    out: set[str] = set()
    for raw_part in raw.split(","):
        token = raw_part.strip()
        if not token or _MCPB_PLACEHOLDER_RE.fullmatch(token):
            continue
        out.add(token.lower())
    return out


def _how_to_enable(extension: str) -> str:
    return f"fl_enable_toolsets(enable=['{extension}'])"


def extension_guides(toolsets: str | None) -> str:
    """How to use the extensions that `toolsets` (default: `FLMCP_TOOLSETS`) turns on, for the server's instructions."""
    requested = _env_names("FLMCP_TOOLSETS") if toolsets is None else _names(toolsets)
    return "".join(f"{module.GUIDE}\n\n" for name, _, module in EXTENSIONS if name in requested)


def register(mcp: MCPServer, *, journal: ActionJournal | None = None) -> None:
    requested = _env_names("FLMCP_TOOLSETS") or {"compact"}
    disabled = _env_names("FLMCP_DISABLE_TOOLS")
    groups: dict[str, dict[str, Any]] = {
        name: {"description": description, "enabled_tools": [], "tool_count": 0}
        for name, description, _ in (*GROUPS, *EXTENSIONS)
    }
    extensions = {name for name, _, _ in EXTENSIONS}
    catalog: dict[str, ToolSpec] = {}
    enabled_set: set[str] = set()
    compact_routers: list[str] = []
    known_tools: set[str] = set()
    unknown_groups = requested.difference(groups, PRESETS)
    if unknown_groups:
        log.warning("Unknown FLMCP_TOOLSETS entries: %s", ", ".join(sorted(unknown_groups)))

    def _selection_includes(selection: set[str], group: str, name: str) -> bool:
        if name in disabled:
            return False
        if name in UNSUPPORTED:
            return "unsupported" in selection
        if name in DISCOVERY_TOOLS:
            return True
        full_groups = selection | ({"meta", "transport"} if "core" in selection else set())
        included = (
            ("all" in selection and group not in extensions)
            or group in full_groups
            or ("core" in selection and name in CORE_PROJECT_TOOLS)
            or ("lean" in selection and (group == "generators" or name in LEAN_TOOLS))
        )
        if "mix" in selection and (group == "mixer" or name in MIX_TOOLS):
            included = True
        return included

    def include(group: str, name: str) -> bool:
        known_tools.add(name)
        details = groups[group]
        details["tool_count"] += 1
        enabled = _selection_includes(requested, group, name)
        if enabled:
            details["enabled_tools"].append(name)
            enabled_set.add(name)
        return enabled

    def _enrich_flat_tool_schema(name: str) -> None:
        if name != "project_memory_update":
            return
        tm = getattr(mcp, "_tool_manager", None)
        reg_tool = tm.get_tool(name) if tm is not None and hasattr(tm, "get_tool") else None
        if reg_tool is None or not isinstance(reg_tool.parameters, dict):
            return
        props = reg_tool.parameters.get("properties")
        if not isinstance(props, dict):
            return
        from .. import project_memory

        roles_enum = ", ".join(repr(r) for r in project_memory.ROLES)
        for role_param in ("channel_roles", "mixer_roles"):
            prop = props.get(role_param)
            if isinstance(prop, dict) and isinstance(prop.get("description"), str):
                if "Valid roles:" not in prop["description"]:
                    prop["description"] = f"{prop['description']} Valid roles: {roles_enum}."

    def on_spec(spec: ToolSpec, enabled: bool) -> None:
        catalog[spec.name] = spec
        if journal is not None and spec.annotations.read_only_hint:
            journal.mark_read_only(spec.name)

    def describe() -> dict[str, Any]:
        group_map = {
            name: {**details, "enabled_tools": list(details["enabled_tools"]),
                   "enabled_count": len(details["enabled_tools"])}
            for name, details in groups.items()
        }
        extra = {name: group_map.pop(name) for name in sorted(extensions)}
        for name, _, module in EXTENSIONS:
            extra[name]["how"] = module.GUIDE if extra[name]["enabled_tools"] else _how_to_enable(name)
        if compact_routers:
            group_map["compact"] = {
                "description": "Compact domain router tools wrapping the full catalog",
                "tool_count": len(COMPACT_ROUTER_NAMES),
                "enabled_tools": list(compact_routers),
                "enabled_count": len(compact_routers),
            }
        return {
            "selection": sorted(requested),
            "unsupported_tools": sorted(UNSUPPORTED),
            "presets": PRESETS,
            "groups": group_map,
            "extensions": extra,
            "disabled_tools": sorted(disabled & (known_tools | set(COMPACT_ROUTER_NAMES))),
            "enabled_tool_count": sum(d["enabled_count"] for d in (*group_map.values(), *extra.values())),
            "configuration": (
                "Defaults to 'compact' (11 domain routers + 4 discovery tools = 15 tools, ~7k tokens). "
                "Set FLMCP_TOOLSETS to a comma-separated list of groups or presets (e.g. 'all', 'mix', "
                "'lean', 'core', 'mixer,piano_roll'), or call fl_enable_toolsets at runtime. Selections "
                "combine. Use all,unsupported to include legacy placeholders. Extensions are off in every "
                "preset until named, e.g. compact,dnb. fl_ping, fl_list_toolsets, "
                "fl_search_tools and fl_enable_toolsets are included in every selection. "
                "FLMCP_DISABLE_TOOLS excludes comma-separated tool names from any selection."
            ),
        }

    search_index_cache: dict[tuple[int, frozenset[str]], _SearchIndex] = {}

    def _get_search_index(left_out: set[str]) -> _SearchIndex:
        # Without the extensions nobody asked for, so they don't weigh on the other results.
        key = (len(catalog), frozenset(left_out))
        cached = search_index_cache.get(key)
        if cached is None:
            if len(search_index_cache) >= 4:
                search_index_cache.clear()
            docs = {name: spec for name, spec in catalog.items() if spec.group not in left_out}
            cached = _SearchIndex(docs)
            search_index_cache[key] = cached
        return cached

    def search_tools(
        query: str = "",
        group: str | None = None,
        include_params: bool = True,
        include_unsupported: bool = False,
        limit: int = 6,
        full_schema: bool = False,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if group is not None and group not in groups:
            raise ValueError(f"Unknown tool group {group!r}. Choose from {', '.join(sorted(groups))}")
        left_out = {name for name in extensions if name != group and not groups[name]["enabled_tools"]}
        # Unsupported placeholders become searchable once the session enabled them.
        include_unsupported = include_unsupported or "unsupported" in requested
        router_map = (
            build_router_lookup(
                catalog,
                disabled=disabled,
                unsupported=UNSUPPORTED,
                include_unsupported=include_unsupported,
                active_routers=compact_routers,
            )
            if compact_routers
            else {}
        )
        candidates = [
            spec for spec in catalog.values()
            if (include_unsupported or spec.name not in UNSUPPORTED or spec.name in enabled_set)
            and (spec.group not in left_out if group is None else spec.group == group)
        ]
        if query.strip():
            scored = _get_search_index(left_out).search(query, candidates)
        else:
            scored = [(0.0, spec) for spec in sorted(candidates, key=lambda s: s.name)]
        untruncated = bool(full_schema) or limit <= 2
        total = len(scored)
        plugins_vfx_alias_active = "fl_plugins" in compact_routers and "fl_plugins" not in disabled
        matches: list[dict[str, Any]] = []
        for _score, spec in scored[:limit]:
            r_name: str | None = None
            r_action: str | None = None
            if spec.name in router_map:
                r_name, r_action = router_map[spec.name]
            blocked = spec.name in disabled
            flat_enabled = spec.name in enabled_set
            callable_via_router = bool(r_name and r_action) and not blocked
            if blocked:
                availability = "disabled"
                call_now: str | None = None
            elif flat_enabled and callable_via_router:
                availability = "direct_and_router"
                call_now = f"{spec.name}(...)"
            elif callable_via_router:
                availability = "via_router"
                call_now = f"{r_name}(action={r_action!r}, args={{...}})"
            elif flat_enabled:
                availability = "direct"
                call_now = f"{spec.name}(...)"
            else:
                availability = "unloaded"
                call_now = None
            fl_availability = _fl_availability_for_tool(spec.name)
            row: dict[str, Any] = {
                "name": spec.name,
                "group": spec.group,
                "title": spec.title,
                "enabled": flat_enabled,
                "flat_enabled": flat_enabled,
                "callable_via_router": callable_via_router,
                "availability": availability,
                "fl_availability": fl_availability,
                "read_only": bool(spec.annotations.read_only_hint),
                "destructive": bool(spec.annotations.destructive_hint),
                "summary": spec.summary,
            }
            if r_name and r_action:
                row["router"] = r_name
                row["router_action"] = r_action
                if (
                    r_name == "fl_piano_roll"
                    and spec.name in _SCRIPT_STUDIO_TOOL_NAMES
                    and plugins_vfx_alias_active
                ):
                    row["alias_routers"] = ["fl_plugins"]
            if call_now is not None:
                row["call_now"] = call_now
            if blocked:
                row["blocked_by_env"] = True
            elif spec.group in extensions and call_now is None:
                row["enable"] = _how_to_enable(spec.group)
            if include_params:
                row["args"] = compact_args_schema(
                    spec,
                    max_optional=None if untruncated else 12,
                    full_literals=untruncated,
                    include_descriptions=bool(full_schema),
                )
            matches.append(row)
        found: dict[str, Any] = {
            "total_matches": total,
            "returned": len(matches),
            "compact_active": bool(compact_routers),
            "tools": matches,
        }
        if fitting := [name for name in sorted(left_out) if _EXTENSION_WORDS[name].search(query)]:
            found["extensions"] = [
                {"name": name, "description": groups[name]["description"], "enable": _how_to_enable(name)} for name in fitting
            ]
        return found

    def _expand_targets(names: list[str]) -> tuple[set[str], bool, set[str]]:
        """Resolve groups, presets, router names or tool names into (tools, compact flag, routers)."""
        target_tools: set[str] = set()
        target_routers: set[str] = set()
        want_compact = False
        valid_groups = set(groups)
        for raw in names:
            token = raw.strip().lower()
            if not token:
                continue
            if token == "compact":
                want_compact = True
                continue
            if token in COMPACT_ROUTER_NAMES:
                if token not in disabled:
                    target_routers.add(token)
                continue
            if token in PRESETS:
                for spec in catalog.values():
                    if token == "unsupported":
                        if spec.name in UNSUPPORTED and spec.name not in disabled:
                            target_tools.add(spec.name)
                    elif _selection_includes({token}, spec.group, spec.name):
                        target_tools.add(spec.name)
                continue
            if token in valid_groups:
                for spec in catalog.values():
                    if spec.group == token and spec.name not in UNSUPPORTED and spec.name not in disabled:
                        target_tools.add(spec.name)
                continue
            if token in catalog:
                if token in disabled:
                    continue
                target_tools.add(token)
                continue
            raise ValueError(
                f"Unknown tool, group, or preset {raw!r}. "
                f"Valid groups: {', '.join(sorted(valid_groups))}; presets: {', '.join(sorted(PRESETS))}; "
                f"routers: {', '.join(_ROUTER_ORDER)}."
            )
        return target_tools, want_compact, target_routers

    def manage_toolsets(
        enable: list[str] | str | None = None,
        disable: list[str] | str | None = None,
    ) -> dict[str, Any]:
        nonlocal compact_routers
        enable = _as_name_list(enable)
        disable = _as_name_list(disable)
        if not enable and not disable:
            raise ValueError("Specify at least one entry in `enable` or `disable`")

        # Validate both lists before mutating requested / registered tool state.
        to_add, add_compact, add_routers = _expand_targets(enable) if enable else (set(), False, set())
        to_remove, drop_compact, drop_routers = _expand_targets(disable) if disable else (set(), False, set())

        added: list[str] = []
        removed: list[str] = []

        if enable:
            enable_tokens = {t.strip().lower() for t in enable if t.strip()}
            requested.update(t for t in enable_tokens if t in groups or t in PRESETS)
            for name in sorted(to_add):
                if name in enabled_set or name in disabled:
                    continue
                spec = catalog[name]
                mcp.add_tool(
                    spec.server_fn,
                    title=spec.title,
                    description=spec.description,
                    annotations=spec.annotations,
                    meta=spec.meta,
                )
                _enrich_flat_tool_schema(name)
                enabled_set.add(name)
                groups[spec.group]["enabled_tools"].append(name)
                added.append(name)
            wanted = set(COMPACT_ROUTER_NAMES) if add_compact else set(add_routers)
            wanted -= set(compact_routers)
            if wanted:
                routers = register_compact_routers(
                    mcp, catalog, disabled=disabled, unsupported=UNSUPPORTED,
                    include_unsupported="unsupported" in requested, journal=journal, only=wanted,
                    active_routers=lambda: compact_routers,
                )
                compact_routers.extend(routers)
                compact_routers.sort(key=_ROUTER_ORDER.index)
                added.extend(routers)

        if disable:
            disable_tokens = {t.strip().lower() for t in disable if t.strip()}
            for name in sorted(to_remove):
                if name in DISCOVERY_TOOLS or name not in enabled_set:
                    continue
                spec = catalog[name]
                mcp.remove_tool(name)
                enabled_set.remove(name)
                if name in groups[spec.group]["enabled_tools"]:
                    groups[spec.group]["enabled_tools"].remove(name)
                removed.append(name)
            dropping = set(compact_routers) if drop_compact else drop_routers & set(compact_routers)
            for rname in [r for r in compact_routers if r in dropping]:
                mcp.remove_tool(rname)
                compact_routers.remove(rname)
                removed.append(rname)
            requested.difference_update(t for t in disable_tokens if t in groups or t in PRESETS)

        # Keep routers with passthrough actions (e.g. fl_project -> fl_flp) and their
        # ToolAnnotations in sync whenever their target router is enabled or disabled.
        changed_routers = {r for r in (*added, *removed) if r in COMPACT_ROUTER_NAMES}
        if changed_routers:
            to_rebuild = {
                rdef.name
                for rdef in ROUTER_DEFS
                if rdef.passthrough_router in changed_routers
                and rdef.name in compact_routers
                and rdef.name not in changed_routers
            }
            if to_rebuild:
                for dep in sorted(to_rebuild):
                    mcp.remove_tool(dep)
                register_compact_routers(
                    mcp,
                    catalog,
                    disabled=disabled,
                    unsupported=UNSUPPORTED,
                    include_unsupported="unsupported" in requested,
                    journal=journal,
                    only=to_rebuild,
                    active_routers=lambda: compact_routers,
                )

        guides = [
            module.GUIDE
            for name, _, module in EXTENSIONS
            if any(catalog[t].group == name for t in added if t in catalog and t in enabled_set)
        ]
        return {
            "ok": True,
            "added": added,
            "removed": removed,
            "changed": bool(added or removed),
            "enabled_tool_count": len(enabled_set) + len(compact_routers),
            **({"how_to_use": " ".join(guides)} if guides else {}),
        }

    for group, _, module in (*GROUPS, *EXTENSIONS):
        tools = ToolRegistrar(mcp, partial(include, group), group=group, on_spec=on_spec)
        if group == "meta":
            module.register(
                tools,
                describe,
                search_tools=search_tools,
                manage_toolsets=manage_toolsets,
                journal=journal,
            )
        elif group == "mixer":
            module.register(tools, describe)
        elif group == "project":
            # Style DNA's `learn_journal` reads this server's live Action Journal.
            module.register(tools, journal=journal)
        else:
            module.register(tools)

    for name in enabled_set:
        _enrich_flat_tool_schema(name)
    _accept_single_toolset_names(mcp)

    if "compact" in requested:
        compact_routers.extend(
            register_compact_routers(
                mcp,
                catalog,
                disabled=disabled,
                unsupported=UNSUPPORTED,
                include_unsupported="unsupported" in requested,
                journal=journal,
                active_routers=lambda: compact_routers,
            )
        )

    unknown_tools = disabled - known_tools - set(COMPACT_ROUTER_NAMES)
    if unknown_tools:
        log.warning("Unknown FLMCP_DISABLE_TOOLS entries: %s", ", ".join(sorted(unknown_tools)))
