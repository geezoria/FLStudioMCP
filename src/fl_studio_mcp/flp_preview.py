"""Instant Headless ``.flp`` Audio Preview Engine & Automated Audio Auditor.

Renders any saved FL Studio 2024–2026 ``.flp`` project directly to stereo 16-bit
PCM WAV in < 1 second while FL Studio stays open (zero external FL64/OsxFL CLI
invocation required), and returns an automated audio sanity audit covering
silence, missing samples, clipping, stereo/sub phase, per-track RMS, and
BS.1770 integrated LUFS.

Architecture:
* **Parser (`inspect_flp_render_graph`)**: Pure-stdlib binary FLhd/FLdt reader
  handling FL 2024–2026 formats, 24-byte ``ev 224`` notes (fine pitch, release,
  velocity, pan, color, slide notes), float/int tempo (``ev 156`` / ``66``),
  time signature (``ev 17`` / ``18`` / ``35``), channels, ``ev 233`` playlist
  clips (all strides 32/60/80/88), ``ev 235`` / ``225`` mixer routing & send
  levels, and ``ev 234`` automation envelopes linked via ``ev 227`` / ``230``.
* **Tier 1 DSP Engine (`render_flp_preview`)**: Fast lazily-imported NumPy /
  SciPy / SoundFile audio engine supporting Audio Clips (including FL's
  Ogg-in-WAV ``0x674F``/``0x6750`` samples), pitch-shifted Sampler channels,
  role-aware polyphonic Generator synthesizers (808, bass/reese, pad, pluck/keys,
  lead, GM/FPC drums) with FL slide-note pitch glides, block-resolution
  automation curves & mapping formulas, cycle-safe topological mixer bus routing,
  and a transparent ``-0.3 dBFS`` soft-clip master ceiling.
* **Tier 2 Optional Hosting (`pedalboard`)**: When ``use_pedalboard=True`` or
  ``vst_plugins`` is passed, lazily imports Spotify's ``pedalboard`` to host
  VST3/AU plugins on Master; degrades cleanly to Tier 1 DSP with a warning when
  ``pedalboard`` is not installed.

Zero heavy dependencies are imported at module load time so
``tests/test_lazy_imports.py`` stays green. Never prints to stdout.
"""

from __future__ import annotations

import ast
import bisect
import heapq
import importlib.util
import io
import logging
import math
import operator
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections import deque
from pathlib import Path
from typing import Any

from . import flp_automation, flp_parser, flp_routing, flp_writer, path_guard, paths

log = logging.getLogger(__name__)

# FL Studio verified fader law (0.8 = 0 dB unity, 1.0 = +5.6 dB, 0.0 = -inf dB).
_FADER_CURVE = 2.9974
_FADER_UNITY = 0.8
_FADER_UNITY_DENOM = math.exp(_FADER_CURVE * _FADER_UNITY) - 1.0

# FL Studio channel volume law, measured in FL 26.2.3 (0.5 = -11 dB, 1.0 = 0 dB, 1.28 = +5.2 dB).
_CHANNEL_CURVE = 1.8733

# FL Studio channel rack default volume in ev 219 (10000 / 12800 ~= 0.78125).
_CHAN_VOL_DEFAULT_RAW = 10000
_CHAN_VOL_MAX_RAW = 12800
_CHAN_PAN_CENTER_RAW = 6400

# Mixer parameter offsets in ev 225 (slot 0 track parameters).
_EV225_RECORD_SIZE = 12
_OFF_MIXER_VOL = 0x1FC0
_OFF_MIXER_PAN = 0x1FC1
_OFF_MIXER_SEP = 0x1FC2
_MIXER_VOL_MAX_RAW = 16000
_MIXER_VOL_DEFAULT_RAW = 12800
_MIXER_PAN_SCALE = 6400.0

# Render limits and block constants.
_MIN_SAMPLE_RATE = 8000
_MAX_SAMPLE_RATE = 96000
_MAX_RENDER_SECONDS = 300.0
_MIN_TEMPO_BPM = 10.0
_MAX_TEMPO_BPM = 999.0
_DEFAULT_TEMPO_BPM = 130.0
_AUTO_BLOCK_SIZE = 128
_STREAM_CHUNK_SECONDS = 16.0
_LIMITER_HALO_SAMPLES = 128
_TEMPO_PARAM_ID = (0x4000 << 16) | 0x0005
_WAVPACK_TIMEOUT_SEC = 5.0
_SILENCE_DBFS = -120.0
_SILENCE_RMS_THRESH_DBFS = -85.0
_SOFT_CLIP_CEILING_DBFS = -1.0

# Security & resource ceilings (prevent OOM, decompression bombs, AST DoS, oracle reads).
MAX_SAMPLE_FILE_BYTES = 64 * 1024 * 1024
_MIN_SOURCE_SAMPLE_RATE = 4000
_MAX_SOURCE_SAMPLE_RATE = 384000
_MAX_SAMPLE_CHANNELS = 32
_MAX_SAMPLE_CACHE_BYTES = 128 * 1024 * 1024
_MAX_EXPANDED_NOTES = 50_000
_MAX_EXPANDED_AUDIO_CLIPS = 10_000
_MAX_MIXER_BUFFER_BYTES = 256 * 1024 * 1024
_MAX_TEMPO_KNOTS = 16_384
_MAX_OPEN_STEM_WRITERS = 64
_WAVPACK_MAX_STDERR_BYTES = 65_536
_ORIG_SUBPROCESS_RUN = subprocess.run
_MAX_FORMULA_LEN = 512
_MAX_FORMULA_AST_NODES = 64
_MAX_FORMULA_AST_DEPTH = 16
_ALLOWED_SAMPLE_EXTENSIONS: frozenset[str] = frozenset({
    ".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff", ".wv",
})

# Studio-calibrated Sampler gain so one-shot drums/808s sit punchy and clear alongside Tier 1 synths.
_SAMPLER_HEADROOM_GAIN = 0.52
_SAMPLER_PERC_CLARITY_GAIN = 1.32
_PERC_SAMPLER_NAME_RE = re.compile(
    r"\b(?:snare|snr|clap|clp|rim|hi[\s_-]?hat|hat|hh|ohat|chat|shaker|perc|crash|cymbal|ride|tamb)\b",
    re.IGNORECASE,
)

_CHANNEL_TYPE_NAMES: dict[int, str] = {
    0: "sampler",
    2: "generator",
    3: "layer",
    4: "audio_clip",
    5: "automation_clip",
}

_FL_MACRO_TOKENS: tuple[str, ...] = (
    "%FLStudioFactoryData%",
    "%FLStudioData%",
    "%FLStudioUserData%",
    "%Data%",
    "%UserData%",
)

_ROLE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bass", re.compile(r"\breese\b", re.IGNORECASE)),
    ("808", re.compile(r"(?:^|[^a-z0-9])808(?:$|[^a-z0-9])|\bsub(?:[\s_-]?bass)?\b", re.IGNORECASE)),
    ("drums", re.compile(
        r"\b(?:fpc|drumaxx|drumpad|drumsynth|bassdrum|drums?|kit|kick|snare|clap|hi[\s_-]?hat|hat|perc|cymbal|tom|shaker|rim)\b",
        re.IGNORECASE,
    )),
    ("bass", re.compile(r"\b(?:bass|reese|boobass|wobble|acid|303|transistor[\s_-]?bass)\b", re.IGNORECASE)),
    ("supersaw", re.compile(
        r"\b(?:super[\s_-]?saw|hyper[\s_-]?saw|saw[\s_-]?pad|saw[\s_-]?chords?|stack(?:ed)?[\s_-]?saw|trance[\s_-]?lead|edm[\s_-]?lead|big[\s_-]?room)\b",
        re.IGNORECASE,
    )),
    ("pad", re.compile(r"\b(?:pad|pads|strings?|atmo\w*|ambien\w*|drone|texture|choir|vocal|vox)\b", re.IGNORECASE)),
    ("pluck", re.compile(
        r"\b(?:pluck\w*|arp\w*|bell\w*|keys?|piano|rhodes|e[\s_-]?piano|ep|organ|harp|mallet|marimba|guitar|fl[\s_-]?keys|sakura|pizz\w*)\b",
        re.IGNORECASE,
    )),
    ("lead", re.compile(
        r"\b(?:lead|synth|brass|saw|sytrus|3x[\s_-]?osc|flex|harmor|harmless|sawer|gms|poizone|morphine|toxic|serum|vital|massive|tone)\b",
        re.IGNORECASE,
    )),
)

_HPF_PARAM_HINT_RE = re.compile(
    r"\b(?:hpf|hi[\s_-]?pass|high[\s_-]?pass|hp[\s_-]?filter|low[\s_-]?cut|buildup[\s_-]?hpf)\b",
    re.IGNORECASE,
)
_FILTER_PARAM_HINT_RE = re.compile(r"\b(?:cut(?:off)?|filter|lp[f]?|low[\s_-]?pass|freq)\b", re.IGNORECASE)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")

# Broad OS/user directories that must never be auto-trusted as recursive sample roots.
_BROAD_AUTO_TRUSTED_DIRS: frozenset[str] = frozenset({
    "documents",
    "downloads",
    "desktop",
    "pictures",
    "videos",
    "music",
    "windows",
    "system32",
    "programdata",
    "users",
})
_FORBIDDEN_AUTO_ANCESTORS: frozenset[str] = frozenset({"windows", "system32", "programdata"})

# Thread-safe cache for Crate Digger exact indexed audio paths:
# (cache_key_tuple, normalized frozenset[Path]).
_CRATE_ROOTS_LOCK = threading.Lock()
_CRATE_ROOTS_CACHE: tuple[tuple[Any, ...], frozenset[Path]] | None = None
_SANDBOX_HINT = (
    "Add this folder via FLMCP_ALLOWED_DIRS, add it in FL Studio Options > File > Browser extra search folders, "
    "or index it with Crate Digger (audio_index_samples)."
)


# ---------------------------------------------------------------------------
# Public capability probe
# ---------------------------------------------------------------------------

def pedalboard_available() -> bool:
    """Return True when ``pedalboard`` is importable for optional Tier 2 VST3/AU hosting."""
    return importlib.util.find_spec("pedalboard") is not None


# ---------------------------------------------------------------------------
# Math, curve, formula, and audio formatting helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _fl_fader_gain(pos: float) -> float:
    """Convert FL Studio normalized volume/fader position (0..1; 0.8 = 0 dB) to linear gain."""
    v = max(0.0, min(1.0, float(pos)))
    if v <= 1e-7:
        return 0.0
    return (math.exp(_FADER_CURVE * v) - 1.0) / _FADER_UNITY_DENOM


def _fl_channel_gain(volume: float) -> float:
    """Convert a channel rack volume (0..1.28; 1.0 = FL's default) to linear gain."""
    v = float(volume)
    if not math.isfinite(v) or v <= 0.0:
        return 0.0
    v = min(1.3, v)
    return math.expm1(_CHANNEL_CURVE * v) / math.expm1(_CHANNEL_CURVE)


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo balance gains ``(gL, gR)`` with unity ``(1.0, 1.0)`` at center."""
    p = max(-1.0, min(1.0, float(pan)))
    theta = (p + 1.0) * (math.pi * 0.25)
    scale = math.sqrt(2.0)
    return math.cos(theta) * scale, math.sin(theta) * scale


def _linear_to_dbfs(val: float) -> float:
    if not math.isfinite(val) or val <= 1e-6:
        return _SILENCE_DBFS
    return max(_SILENCE_DBFS, 20.0 * math.log10(val))


def _infer_synth_role(name: str | None, plugin: str | None, kind: str) -> str:
    if kind in ("audio_clip", "automation_clip"):
        return kind
    if kind == "sampler":
        return "sampler"
    haystack = f"{name or ''} {plugin or ''}".strip()
    for role, rx in _ROLE_RULES:
        if rx.search(haystack):
            return role
    return "lead"


def _warp_single_curve(u: float, tension: float, *, strength: float = 1.0) -> float:
    u = max(0.0, min(1.0, u))
    if abs(tension) < 1e-6:
        return u
    k = max(-1.0, min(1.0, float(tension))) * strength
    exponent = 10.0 ** k
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u ** exponent


def _eval_curve_segment(u: float, mode_code: int, tension: float) -> float:
    """Evaluate FL Studio automation curve shape ``mode_code`` (0..12) over ``u in [0, 1]``."""
    u = max(0.0, min(1.0, u))
    if mode_code == 2:  # hold
        return 0.0 if u < 1.0 else 1.0
    if mode_code == 0:  # single_curve
        return _warp_single_curve(u, tension, strength=1.0)
    if mode_code == 7:  # single_curve_2
        return _warp_single_curve(u, tension, strength=1.5)
    if mode_code == 11:  # single_curve_3
        return _warp_single_curve(u, tension, strength=2.0)
    if mode_code in (1, 8, 12):  # double_curve / 2 / 3
        strength = 1.0 if mode_code == 1 else (1.5 if mode_code == 8 else 2.0)
        if u < 0.5:
            return 0.5 * _warp_single_curve(2.0 * u, tension, strength=strength)
        return 1.0 - 0.5 * _warp_single_curve(2.0 * (1.0 - u), tension, strength=strength)
    if mode_code == 3:  # stairs
        steps = max(2, int(round(2.0 + (1.0 - max(-1.0, min(1.0, tension))) * 6.0)))
        return min(1.0, math.floor(u * steps) / float(steps))
    if mode_code == 4:  # smooth_stairs
        steps = max(2, int(round(2.0 + (1.0 - max(-1.0, min(1.0, tension))) * 6.0)))
        return max(0.0, min(1.0, u - math.sin(2.0 * math.pi * steps * u) / (2.0 * math.pi * steps)))
    if mode_code == 5:  # pulse
        cycles = max(1.0, round(1.0 + abs(tension) * 7.0))
        return 1.0 if (u * cycles) % 1.0 >= 0.5 else 0.0
    if mode_code == 6:  # wave
        cycles = max(1.0, round(1.0 + abs(tension) * 7.0))
        return 0.5 - 0.5 * math.cos(2.0 * math.pi * cycles * u)
    if mode_code == 9:  # half_sine
        w = _warp_single_curve(u, tension, strength=1.0)
        return 0.5 * (1.0 - math.cos(math.pi * w))
    if mode_code == 10:  # smooth
        w = _warp_single_curve(u, tension, strength=1.0)
        return w * w * (3.0 - 2.0 * w)
    return _warp_single_curve(u, tension, strength=1.0)


def _eval_envelope_at_beat(points: list[dict[str, Any]], beat: float) -> float:
    """Evaluate a decoded ``ev 234`` point list at local clip position ``beat`` (quarter notes)."""
    if not points:
        return 0.0
    if beat <= float(points[0]["position_beats"]):
        return max(0.0, min(1.0, float(points[0]["value"])))
    if beat >= float(points[-1]["position_beats"]):
        return max(0.0, min(1.0, float(points[-1]["value"])))
    # Binary search segment containing `beat`.
    lo = 0
    hi = len(points) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if float(points[mid]["position_beats"]) <= beat:
            lo = mid
        else:
            hi = mid
    p0 = points[lo]
    p1 = points[hi]
    t0 = float(p0["position_beats"])
    t1 = float(p1["position_beats"])
    v0 = float(p0["value"])
    v1 = float(p1["value"])
    if t1 <= t0 + 1e-12:
        return max(0.0, min(1.0, v1))
    u = (beat - t0) / (t1 - t0)
    mode_code = int(p1.get("mode_code", 0))
    tension = float(p1.get("tension", 0.0))
    frac = _eval_curve_segment(u, mode_code, tension)
    val = v0 + (v1 - v0) * frac
    return max(0.0, min(1.0, val))


_SAFE_BINOPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-12 else 0.0,
    ast.Pow: lambda a, b: (a ** b) if (a >= 0 or b == int(b)) and abs(a) <= 1e6 and abs(b) <= 32 else 0.0,
    ast.Mod: lambda a, b: a % b if abs(b) > 1e-12 else 0.0,
}
_SAFE_UNARYOPS: dict[type[ast.AST], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _fl_tension_func(x: float, t: float) -> float:
    x = max(0.0, min(1.0, float(x)))
    t_norm = max(-1.0, min(1.0, float(t) / 100.0 if abs(t) > 1.0 else float(t)))
    return _warp_single_curve(x, t_norm)


_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "min": min,
    "max": max,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": lambda x: math.sqrt(max(0.0, x)),
    "exp": lambda x: math.exp(max(-40.0, min(40.0, x))),
    "log": lambda x: math.log(max(1e-12, x)),
    "ln": lambda x: math.log(max(1e-12, x)),
    "pow": lambda a, b: _SAFE_BINOPS[ast.Pow](a, b),
    "round": round,
    "int": lambda x: float(int(x)),
    "frac": lambda x: x - math.floor(x),
    "tension": _fl_tension_func,
    "case": lambda cond, a, b: a if cond else b,
    "if": lambda cond, a, b: a if cond else b,
    "pi": lambda: math.pi,
}


def _compile_fl_formula(formula: str | None) -> Any | None:
    """Safely compile an FL ``ev 230`` mapping formula via ``ast`` (no ``eval``)."""
    if not formula:
        return None
    cleaned = formula.strip()
    if not cleaned or cleaned.casefold() == "input":
        return None
    if len(cleaned) > _MAX_FORMULA_LEN:
        log.warning(
            "Ignoring overly long FL automation formula (%d chars): %r",
            len(cleaned),
            cleaned[:120],
        )
        return None
    expr_text = cleaned.replace("^", "**")
    try:
        tree = ast.parse(expr_text, mode="eval")
    except (SyntaxError, RecursionError, MemoryError, ValueError):
        log.warning("Ignoring unparseable FL automation formula %r", cleaned[:120])
        return None

    # Iteratively enforce AST node count & depth caps to prevent RecursionError / CPU DoS.
    node_count = 0
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    while stack:
        cur_node, depth = stack.pop()
        node_count += 1
        if node_count > _MAX_FORMULA_AST_NODES or depth > _MAX_FORMULA_AST_DEPTH:
            log.warning(
                "Ignoring overly complex FL automation formula (nodes>%d or depth>%d): %r",
                _MAX_FORMULA_AST_NODES,
                _MAX_FORMULA_AST_DEPTH,
                cleaned[:120],
            )
            return None
        for child in ast.iter_child_nodes(cur_node):
            stack.append((child, depth + 1))

    def _eval_node(node: ast.AST, inp: float) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, inp)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name):
            lname = node.id.casefold()
            if lname == "input":
                return inp
            if lname == "pi":
                return math.pi
            if lname == "e":
                return math.e
            raise ValueError(f"Unsupported identifier {node.id!r}")
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            left = _eval_node(node.left, inp)
            right = _eval_node(node.right, inp)
            return float(_SAFE_BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_eval_node(node.operand, inp)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id.casefold()
            fn = _SAFE_FUNCS.get(fname)
            if fn is None or node.keywords:
                raise ValueError(f"Unsupported formula function {node.func.id!r}")
            args = [_eval_node(arg, inp) for arg in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported formula AST node {type(node).__name__}")

    # Smoke-test at 0.5 so malformed formulas degrade once at compile time.
    try:
        test_val = _eval_node(tree, 0.5)
        if not math.isfinite(test_val):
            raise ValueError("non-finite")
    except Exception:
        log.warning("Ignoring unsupported FL automation formula %r", cleaned[:120])
        return None

    def _apply(val: float) -> float:
        try:
            out = _eval_node(tree, val)
            if math.isfinite(out):
                return max(0.0, min(1.0, out))
        except Exception:
            pass
        return max(0.0, min(1.0, val))

    return _apply


# ---------------------------------------------------------------------------
# Secure FL macro & sample path resolution
# ---------------------------------------------------------------------------

def _split_clean_rel_parts(raw_tail: str) -> list[str] | None:
    """Split a relative tail path; return ``None`` if it contains ``..``, NUL, or control chars."""
    if "\x00" in raw_tail or any(ord(c) < 0x20 for c in raw_tail):
        return None
    norm = raw_tail.replace("\\", "/").lstrip("/")
    if not norm:
        return None
    parts: list[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            return None
        parts.append(seg)
    return parts or None


def _is_safe_auto_trusted_root(raw_path: str | os.PathLike[str]) -> bool:
    """Validate an auto-discovered sample root BEFORE calling ``is_dir()`` or ``resolve()``.

    Rejects UNC paths (``\\\\``, ``//``), Windows device namespaces (``\\\\?\\``, ``\\\\.\\``),
    ASCII control characters / NUL, relative paths, drive/filesystem roots (``len(parts) < 2``),
    ``$HOME``, broad OS/user directories (Documents, Downloads, Desktop, Pictures, Videos,
    Music, Windows, System32, ProgramData, Users), and ``path_guard.is_sensitive_path(...)``.
    """
    if not isinstance(raw_path, (str, os.PathLike)):
        return False
    text = os.fspath(raw_path).strip()
    if not text:
        return False
    if "\x00" in text or any(ord(c) < 0x20 for c in text):
        return False
    norm_slash = text.replace("/", "\\")
    if (
        text.startswith(("\\\\", "//"))
        or norm_slash.startswith(("\\\\", "\\\\?\\", "\\\\.\\"))
        or norm_slash in ("\\\\?", "\\\\.")
    ):
        return False
    try:
        expanded_str = os.path.expandvars(text)
    except Exception:
        return False
    if not expanded_str or "\x00" in expanded_str or any(ord(c) < 0x20 for c in expanded_str):
        return False
    exp_norm = expanded_str.replace("/", "\\")
    if (
        expanded_str.startswith(("\\\\", "//"))
        or exp_norm.startswith(("\\\\", "\\\\?\\", "\\\\.\\"))
        or exp_norm in ("\\\\?", "\\\\.")
    ):
        return False
    try:
        expanded = Path(expanded_str).expanduser()
    except (OSError, RuntimeError, ValueError):
        return False
    exp_path_str = str(expanded)
    if (
        "\x00" in exp_path_str
        or any(ord(c) < 0x20 for c in exp_path_str)
        or exp_path_str.startswith(("\\\\", "//"))
        or exp_path_str.replace("/", "\\").startswith("\\\\")
    ):
        return False
    if not (expanded.is_absolute() or bool(_WIN_DRIVE_RE.match(exp_path_str))):
        return False
    parts = expanded.parts
    if len(parts) < 2 or expanded.parent == expanded:
        return False
    try:
        home_raw = Path.home()
    except (OSError, RuntimeError, ValueError):
        home_raw = None
    if home_raw is not None:
        exp_key = path_guard._path_key(expanded)
        if exp_key == path_guard._path_key(home_raw):
            return False
        try:
            home_res = home_raw.resolve(strict=False)
            if exp_key == path_guard._path_key(home_res):
                return False
        except (OSError, RuntimeError, ValueError):
            pass
    leaf_low = expanded.name.rstrip("/\\").casefold()
    if not leaf_low or leaf_low in _BROAD_AUTO_TRUSTED_DIRS:
        return False
    for seg in parts[1:]:
        if seg.rstrip("/\\").casefold() in _FORBIDDEN_AUTO_ANCESTORS:
            return False
    try:
        if path_guard.is_sensitive_path(expanded) is not None:
            return False
    except ValueError:
        return False
    return True


def _is_safe_crate_file_entry(raw_path: str) -> bool:
    """Validate a raw Crate Digger DB file path BEFORE resolving or checking membership."""
    text = raw_path.strip()
    if not text or "\x00" in text or any(ord(c) < 0x20 for c in text):
        return False
    norm_slash = text.replace("/", "\\")
    if (
        text.startswith(("\\\\", "//"))
        or norm_slash.startswith(("\\\\", "\\\\?\\", "\\\\.\\"))
        or norm_slash in ("\\\\?", "\\\\.")
    ):
        return False
    if not _has_allowed_audio_ext(text):
        return False
    try:
        if path_guard.is_sensitive_path(text) is not None:
            return False
    except ValueError:
        return False
    return True


def _crate_digger_sample_roots() -> frozenset[Path]:
    """Return normalized exact indexed audio file paths from Crate Digger's SQLite DB.

    Skipped completely when ``FLMCP_ALLOWED_DIRS`` is configured. Never recursively
    trusts broad parent directories: callers verify exact membership against this
    ``frozenset[Path]``. Cache is guarded by a ``threading.Lock`` and keyed on both
    the main DB and ``-wal`` file's ``(st_mtime_ns, st_size)``.
    """
    global _CRATE_ROOTS_CACHE
    if path_guard.allowed_roots():
        return frozenset()
    try:
        db_path = paths.sample_index_db_path()
        if not db_path.is_file():
            return frozenset()
        st = db_path.stat()
        wal_path = Path(f"{db_path}-wal")
        if wal_path.is_file():
            wal_st = wal_path.stat()
            wal_sig = (wal_st.st_mtime_ns, wal_st.st_size)
        else:
            wal_sig = (0, 0)
        cache_key = (
            str(db_path.resolve(strict=False)),
            st.st_mtime_ns,
            st.st_size,
            wal_sig[0],
            wal_sig[1],
        )
        with _CRATE_ROOTS_LOCK:
            if _CRATE_ROOTS_CACHE is not None and _CRATE_ROOTS_CACHE[0] == cache_key:
                return _CRATE_ROOTS_CACHE[1]
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.5)
        try:
            rows = conn.execute("SELECT path FROM samples").fetchall()
        finally:
            conn.close()
        indexed: set[Path] = set()
        for (raw_p,) in rows:
            if not isinstance(raw_p, str) or not _is_safe_crate_file_entry(raw_p):
                continue
            try:
                resolved = Path(raw_p.strip()).expanduser().resolve(strict=False)
                if not _has_allowed_audio_ext(resolved):
                    continue
                if path_guard.is_sensitive_path(resolved) is not None:
                    continue
                indexed.add(Path(str(path_guard._path_key(resolved))))
            except (OSError, RuntimeError, ValueError):
                continue
        frozen = frozenset(indexed)
        with _CRATE_ROOTS_LOCK:
            _CRATE_ROOTS_CACHE = (cache_key, frozen)
        return frozen
    except Exception:
        return frozenset()


def _fl_browser_search_roots() -> list[Path]:
    """Return safe FL Studio Browser Search Paths (skipped when ``FLMCP_ALLOWED_DIRS`` is set)."""
    if path_guard.allowed_roots():
        return []
    raw_candidates: list[str | Path] = []
    try:
        raw_candidates.extend(paths.sample_search_dirs())
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Image-Line") as il_root:
                fl_keys: list[str] = []
                idx = 0
                while True:
                    try:
                        sub = winreg.EnumKey(il_root, idx)
                        idx += 1
                    except OSError:
                        break
                    if sub.startswith("FL Studio "):
                        fl_keys.append(sub)
                for sub in fl_keys:
                    for leaf in ("SearchPaths", "Search paths", "Favorite dirs"):
                        try:
                            with winreg.OpenKey(il_root, f"{sub}\\{leaf}") as sk:
                                j = 0
                                while True:
                                    try:
                                        _name, val, _ = winreg.EnumValue(sk, j)
                                        j += 1
                                    except OSError:
                                        break
                                    if isinstance(val, str) and val.strip():
                                        raw_candidates.append(val.strip())
                        except OSError:
                            continue
        except Exception:
            pass
    roots: list[Path] = []
    seen: set[Path] = set()
    for raw_val in raw_candidates:
        if not _is_safe_auto_trusted_root(raw_val):
            continue
        try:
            p = Path(os.path.expandvars(os.fspath(raw_val).strip())).expanduser()
            if not p.is_dir():
                continue
            resolved = p.resolve(strict=False)
            if not _is_safe_auto_trusted_root(resolved):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _trusted_sample_roots(project_dir: Path) -> list[Path]:
    """Return resolved trusted directory roots allowed for direct absolute ``ev 196`` sample reads."""
    roots: list[Path] = []
    seen: set[Path] = set()
    explicit_allowed = path_guard.allowed_roots()
    candidates: list[Path | None] = [
        project_dir,
        paths.fl_install_dir(),
        paths.user_data_dir(),
        *explicit_allowed,
    ]
    if not explicit_allowed:
        candidates.extend(_fl_browser_search_roots())
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            resolved = candidate.expanduser().resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            roots.append(resolved)
    return roots


def _has_allowed_audio_ext(path_or_text: Path | str) -> bool:
    if isinstance(path_or_text, Path):
        return path_or_text.suffix.lower() in _ALLOWED_SAMPLE_EXTENSIONS
    return Path(path_or_text.replace("\\", "/")).suffix.lower() in _ALLOWED_SAMPLE_EXTENSIONS


def _record_sandbox_block(
    blocked_out: list[dict[str, Any]] | None,
    raw_path: str,
    reason: str,
    channel_name: str | None = None,
) -> None:
    if blocked_out is None:
        return
    entry: dict[str, Any] = {
        "path": raw_path,
        "reason": reason,
        "hint": _SANDBOX_HINT,
    }
    if channel_name:
        entry["channel"] = channel_name
    blocked_out.append(entry)


def _resolve_sample_path_safe(
    raw_path: str,
    project_dir: Path,
    warnings_out: list[str],
    *,
    blocked_out: list[dict[str, Any]] | None = None,
    channel_name: str | None = None,
) -> Path | None:
    """Resolve a channel's ``sample_path`` safely with FL macro, audio-ext, & root enforcement.

    Never traverses ``..`` in FL macro paths or relative paths, restricts reads to
    known audio extensions, confines absolute paths to trusted audio roots
    (``project_dir``, FL install/user data dirs, FL Browser Search Paths, Crate Digger
    indexed roots, ``FLMCP_ALLOWED_DIRS``, or portable ``project_dir / basename``)
    without leaking file existence outside those roots, and validates every candidate
    with ``path_guard.guard_path`` before any file read.
    """
    text = (raw_path or "").strip()
    if not text:
        return None
    if "\x00" in text or any(ord(c) < 0x20 for c in text):
        warnings_out.append(f"Rejected unsafe sample path containing control characters: {raw_path!r}")
        _record_sandbox_block(blocked_out, raw_path, "control_characters", channel_name)
        return None

    lowered = text.casefold()
    matched_macro: str | None = None
    for tok in _FL_MACRO_TOKENS:
        if lowered.startswith(tok.casefold()):
            matched_macro = tok
            break
        if tok.casefold() in lowered:
            # Macro embedded mid-path is malformed/suspicious; reject cleanly.
            warnings_out.append(f"Rejected malformed FL macro sample path: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "malformed_macro", channel_name)
            return None

    if matched_macro is not None:
        tail = text[len(matched_macro):]
        parts = _split_clean_rel_parts(tail)
        if parts is None:
            warnings_out.append(f"Blocked unsafe '..' traversal in FL macro sample path: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "macro_traversal", channel_name)
            return None
        if not _has_allowed_audio_ext(parts[-1]):
            warnings_out.append(f"Blocked sample path with unsupported non-audio extension: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
            return None

        install = paths.fl_install_dir()
        udd = paths.user_data_dir()
        tok_low = matched_macro.casefold()
        roots: list[Path] = []
        if tok_low == "%flstudiofactorydata%" and install is not None:
            roots.extend([install, install / "Data" / "Patches", install / "Data"])
        elif tok_low == "%flstudiodata%" and install is not None:
            roots.append(install / "Data")
        elif tok_low == "%data%" and install is not None:
            roots.append(install / "Data" / "Patches")
        elif tok_low in ("%flstudiouserdata%", "%userdata%"):
            roots.extend([udd, udd / "FL Studio"])

        for root in roots:
            try:
                root_resolved = root.expanduser().resolve(strict=False)
                candidate = root_resolved.joinpath(*parts)
                cand_resolved = candidate.resolve(strict=False)
            except (OSError, RuntimeError, ValueError):
                continue
            if not path_guard._is_within(cand_resolved, root_resolved):
                warnings_out.append(f"Blocked FL macro path escaping root ({matched_macro}): {raw_path!r}")
                _record_sandbox_block(blocked_out, raw_path, "macro_escape", channel_name)
                return None
            if not _has_allowed_audio_ext(cand_resolved):
                warnings_out.append(f"Blocked sample path resolving to non-audio extension: {raw_path!r}")
                _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
                return None
            try:
                guarded = path_guard.guard_path(
                    cand_resolved, mode="read", purpose="sample audio", allow_missing=True
                )
            except ValueError as exc:
                warnings_out.append(f"Blocked sample path by security guard ({raw_path!r}): {exc}")
                _record_sandbox_block(blocked_out, raw_path, "path_guard", channel_name)
                return None
            if _has_allowed_audio_ext(guarded) and guarded.is_file():
                return guarded
        return None

    # Non-macro path: distinguish absolute vs relative.
    norm_text = text.replace("\\", "/") if os.sep != "\\" else text
    is_abs = (
        Path(norm_text).is_absolute()
        or bool(_WIN_DRIVE_RE.match(text))
        or text.startswith(("\\\\", "//"))
    )
    proj_resolved = project_dir.resolve(strict=False)

    if not is_abs:
        parts = _split_clean_rel_parts(text)
        if parts is None:
            warnings_out.append(f"Blocked unsafe relative sample path traversal: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "relative_traversal", channel_name)
            return None
        if not _has_allowed_audio_ext(parts[-1]):
            warnings_out.append(f"Blocked sample path with unsupported non-audio extension: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
            return None
        candidate = proj_resolved.joinpath(*parts)
        try:
            cand_resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            return None
        if not path_guard._is_within(cand_resolved, proj_resolved):
            warnings_out.append(f"Blocked relative sample path escaping project directory: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "relative_escape", channel_name)
            return None
        if not _has_allowed_audio_ext(cand_resolved):
            warnings_out.append(f"Blocked sample path resolving to non-audio extension: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
            return None
        try:
            guarded = path_guard.guard_path(
                cand_resolved, mode="read", purpose="sample audio", allow_missing=True
            )
        except ValueError as exc:
            warnings_out.append(f"Blocked sample path by security guard ({raw_path!r}): {exc}")
            _record_sandbox_block(blocked_out, raw_path, "path_guard", channel_name)
            return None
        return guarded if (_has_allowed_audio_ext(guarded) and guarded.is_file()) else None

    # Absolute path: reject non-audio extensions before touching the filesystem.
    if not _has_allowed_audio_ext(text):
        warnings_out.append(f"Blocked sample path with unsupported non-audio extension: {raw_path!r}")
        _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
        return None

    # Guard BEFORE any stat/is_file call (blocks UNC/device/ADS/sensitive paths).
    try:
        guarded = path_guard.guard_path(norm_text, mode="read", purpose="sample audio", allow_missing=True)
    except ValueError as exc:
        if "outside FLMCP_ALLOWED_DIRS" not in str(exc):
            warnings_out.append(f"Blocked sample path by security guard ({raw_path!r}): {exc}")
            _record_sandbox_block(blocked_out, raw_path, "path_guard", channel_name)
            return None
        guarded = None

    trusted_roots = _trusted_sample_roots(proj_resolved)
    in_trusted = False
    if guarded is not None:
        if not _has_allowed_audio_ext(guarded):
            warnings_out.append(f"Blocked sample path resolving to non-audio extension: {raw_path!r}")
            _record_sandbox_block(blocked_out, raw_path, "non_audio_extension", channel_name)
            return None
        in_trusted = any(path_guard._is_within(guarded, root) for root in trusted_roots)
        if not in_trusted and not path_guard.allowed_roots():
            crate_files = _crate_digger_sample_roots()
            if crate_files and Path(str(path_guard._path_key(guarded))) in crate_files:
                in_trusted = True
        if in_trusted and guarded.is_file():
            return guarded

    # Safe same-directory basename fallback (portable project zip/folder).
    basename = Path(text.replace("\\", "/")).name
    if (
        basename
        and basename not in (".", "..")
        and "/" not in basename
        and "\\" not in basename
        and _has_allowed_audio_ext(basename)
    ):
        try:
            sibling = (proj_resolved / basename).resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            sibling = None
        if (
            sibling is not None
            and path_guard._is_within(sibling, proj_resolved)
            and _has_allowed_audio_ext(sibling)
        ):
            try:
                guarded_sib = path_guard.guard_path(
                    sibling, mode="read", purpose="sample audio", allow_missing=True
                )
            except ValueError:
                guarded_sib = None
            if (
                guarded_sib is not None
                and path_guard._is_within(guarded_sib, proj_resolved)
                and _has_allowed_audio_ext(guarded_sib)
                and guarded_sib.is_file()
            ):
                return guarded_sib

    if not in_trusted:
        warnings_out.append(f"Blocked sample path outside trusted audio roots: {raw_path!r}")
        _record_sandbox_block(blocked_out, raw_path, "outside_trusted_roots", channel_name)
    return None


# ---------------------------------------------------------------------------
# Binary FLhd/FLdt Render Graph Inspector (pure stdlib)
# ---------------------------------------------------------------------------

def _decode_clips_extended(
    raw: bytes | memoryview,
    version: tuple[int, ...],
    remaining: int,
) -> list[dict[str, Any]]:
    """Decode ``ev 233`` playlist clips including start/end trim offsets and mute flags."""
    if not raw:
        return []
    max_tracks = 500 if version >= (12, 9, 1) else 199
    for stride in (88, 80, 60, 32):
        if len(raw) % stride:
            continue
        count = len(raw) // stride
        if count > remaining:
            raise ValueError("Playlist exceeds inspection limit")
        rows: list[dict[str, Any]] = []
        valid = True
        for pos in range(0, len(raw), stride):
            start, base, item, length, reverse = struct.unpack_from("<IHHIH", raw, pos)
            if base != 20480 or reverse >= max_tracks:
                valid = False
                break
            clip_flags = struct.unpack_from("<H", raw, pos + 18)[0]
            row: dict[str, Any] = {
                "track": max_tracks - reverse,
                "position_ticks": int(start),
                "length_ticks": int(length),
                "start_offset_ticks": 0,
                "start_offset_raw": 0.0,
                "start_offset_beats": 0.0,
                "start_offset_sec": 0.0,
                "muted": bool(clip_flags & 0x2000),
            }
            if item > base:
                row["kind"] = "pattern"
                row["pattern"] = int(item - base)
                if stride >= 32:
                    s_off, _e_off = struct.unpack_from("<II", raw, pos + 24)
                    if s_off != 0xFFFFFFFF and s_off < 0x7FFFFFFF:
                        row["start_offset_ticks"] = int(s_off)
            else:
                row["kind"] = "channel"
                row["channel"] = int(item)
                if stride >= 32:
                    s_off_f, _e_off_f = struct.unpack_from("<ff", raw, pos + 24)
                    if math.isfinite(s_off_f) and s_off_f > 0.0:
                        row["start_offset_raw"] = float(s_off_f)
            rows.append(row)
        if valid:
            return rows
    raise ValueError("Unrecognized Playlist record layout")


def _parse_ev225_mixer_params(
    ev225_raw: bytes,
    *,
    version: tuple[int, ...] | None,
) -> dict[int, dict[str, Any]]:
    """Extract initial mixer track volume, pan, and stereo separation from ``ev 225``."""
    params: dict[int, dict[str, Any]] = {}
    if not ev225_raw or len(ev225_raw) % _EV225_RECORD_SIZE != 0:
        return params
    plug_base, _send_base, _max_tracks = flp_routing._resolve_bases(version, ev225_raw)
    span = 0x8000 if plug_base == flp_routing.PLUG_BASE_MODERN else 0x2000
    for pos in range(0, len(ev225_raw), _EV225_RECORD_SIZE):
        _zero, pid, val = struct.unpack_from("<III", ev225_raw, pos)
        item = (pid >> 16) & 0xFFFF
        offset = pid & 0xFFFF
        if not plug_base <= item < plug_base + span:
            continue
        local = item - plug_base
        slot = local & 0x3F
        if slot != 0:
            continue
        track = local >> 6
        entry = params.setdefault(track, {})
        if offset == _OFF_MIXER_VOL:
            entry["volume"] = max(0.0, min(1.0, val / float(_MIXER_VOL_MAX_RAW)))
        elif offset == _OFF_MIXER_PAN:
            signed_val = val - 0x100000000 if val >= 0x80000000 else val
            entry["pan"] = max(-1.0, min(1.0, signed_val / _MIXER_PAN_SCALE))
        elif offset == _OFF_MIXER_SEP:
            signed_val = val - 0x100000000 if val >= 0x80000000 else val
            entry["stereo_sep"] = max(-1.0, min(1.0, signed_val / _MIXER_PAN_SCALE))
    return params


def inspect_flp_render_graph(
    flp_path: str | Path,
    *,
    fallback_pattern_mode: bool = True,
) -> dict[str, Any]:
    """Parse an ``.flp`` binary into a complete offline render graph.

    Reads FLhd/FLdt events directly (FL 2024–2026 compatible) including full
    24-byte ``ev 224`` notes, float/int tempo, time signature, channels,
    playlist clips, mixer routing & send levels (``ev 235`` / ``225``), and
    automation envelopes + parameter links (``ev 234`` / ``227`` / ``230``).
    """
    guarded = path_guard.guard_path(flp_path, mode="read", purpose="FLP project", allow_missing=False)
    if not guarded.is_file():
        raise ValueError(f"Expected a regular .flp file: {guarded}")
    size = guarded.stat().st_size
    if size > flp_parser._MAX_BYTES:
        raise ValueError(f"FLP exceeds the {flp_parser._MAX_BYTES // (1024 * 1024)} MiB limit")
    data = guarded.read_bytes()
    if len(data) < 22 or data[:4] != b"FLhd":
        raise ValueError("Expected an FLhd project header")
    hsize, fmt, header_ch_count, ppq = struct.unpack_from("<IHHH", data, 4)
    if hsize != 6 or fmt != 0 or not ppq or data[14:18] != b"FLdt":
        raise ValueError("Unsupported FLP header or missing FLdt chunk")
    dt_len = struct.unpack_from("<I", data, 18)[0]
    if dt_len != len(data) - 22:
        raise ValueError("Incomplete or inconsistent FLdt chunk length")

    version_str: str | None = None
    version: tuple[int, ...] = ()
    tempo: float | None = None
    coarse_tempo = 0
    fine_tempo = 0
    title: str | None = None
    author: str | None = None
    genre: str | None = None
    ts_num: int | None = None
    ts_den: int | None = None
    ts_mode: int | None = None
    in_project_header = True
    warnings: list[str] = []

    channels_list: list[dict[str, Any]] = []
    cur_channel: dict[str, Any] | None = None
    patterns_map: dict[int, dict[str, Any]] = {}
    cur_pattern: dict[str, Any] | None = None
    arrangements: list[dict[str, Any]] = []
    cur_arr: dict[str, Any] = {"index": 0, "name": None, "clips": [], "tracks": {}}
    explicit_arr = False
    mixer_tracks: list[dict[str, Any]] = []
    cur_mixer: dict[str, Any] | None = None
    pending_mixer_name: str | None = None
    ev225_raw = b""
    records = 0

    for key, raw in flp_parser._events(memoryview(data)[22:]):
        value = int.from_bytes(raw, "little") if key < 192 else None
        unicode_str = version >= (11, 5)
        if key in (64, 65, 99, 236):
            in_project_header = False

        if key == 199:
            version_str = flp_parser._string(raw, False)
            version = tuple(int(v) for v in re.findall(r"\d+", version_str)[:3])
        elif in_project_header and key == 17 and ts_num is None:
            ts_num = value
        elif in_project_header and key == 18 and ts_den is None:
            ts_den = value
        elif in_project_header and key == 35 and ts_mode is None:
            ts_mode = value
        elif key == 194:
            title = flp_parser._string(raw, unicode_str)
        elif key == 206:
            genre = flp_parser._string(raw, unicode_str)
        elif key == 207:
            author = flp_parser._string(raw, unicode_str)
        elif key == 156 and value is not None:
            tempo = value / 1000.0
        elif key == 66 and value is not None:
            coarse_tempo = value
        elif key == 93 and value is not None:
            fine_tempo = value
        elif key == 64 and value is not None:
            cur_channel = {
                "index": int(value),
                "ch_type": None,
                "kind": None,
                "name": None,
                "plugin": None,
                "sample_path": None,
                "mixer_track": 0,
                "enabled": True,
                "volume": 1.0,
                "pan": 0.0,
                "cut_group": 0,
                "cut_by": 0,
                "root_note": 60,
                "envelope_raw": None,
            }
            channels_list.append(cur_channel)
            cur_pattern = None
            cur_mixer = None
            records += 1
        elif key == 65 and value is not None:
            if value not in patterns_map:
                records += 1
            cur_pattern = patterns_map.setdefault(
                int(value),
                {"index": int(value), "name": None, "notes": []},
            )
            cur_channel = None
            cur_mixer = None
        elif key == 99 and value is not None:
            cur_channel = None
            cur_pattern = None
            cur_mixer = None
            explicit_arr = True
            cur_arr = {"index": int(value), "name": None, "clips": [], "tracks": {}}
            arrangements.append(cur_arr)
            records += 1
        elif key == 241:
            cur_arr["name"] = flp_parser._string(raw, unicode_str)
        elif key == 238 and len(raw) >= 4:
            cur_channel = None
            cur_pattern = None
            tr_idx = struct.unpack_from("<I", raw, 0)[0]
            tr_enabled = bool(raw[12]) if len(raw) >= 13 else True
            cur_arr["tracks"][int(tr_idx)] = {"index": int(tr_idx), "enabled": tr_enabled}
            records += 1
        elif key == 233:
            cur_channel = None
            cur_pattern = None
            try:
                decoded_clips = _decode_clips_extended(raw, version, flp_parser._MAX_RECORDS - records)
            except ValueError as exc:
                msg = str(exc)
                if msg not in warnings:
                    warnings.append(msg)
            else:
                cur_arr["clips"].extend(decoded_clips)
                records += len(decoded_clips)
        elif key == 204:
            pending_mixer_name = flp_parser._string(raw, unicode_str)
        elif key == 236:
            cur_channel = None
            cur_pattern = None
            idx = len(mixer_tracks)
            flags: int | None = struct.unpack_from("<II", raw, 0)[1] if len(raw) >= 8 else None
            cur_mixer = {
                "index": idx,
                "name": pending_mixer_name or ("Master" if idx == 0 else f"Insert {idx}"),
                "flags": flags,
                # FL64.exe / OsxFL verified: bit 0x08 is track enabled/unmute (0 = muted);
                # bit 0x04 is EnableEffects (FX bypass only, NOT track mute).
                "muted": (flags is not None and (flags & 0x08) == 0),
                "has_ev235": False,
                "volume": _MIXER_VOL_DEFAULT_RAW / float(_MIXER_VOL_MAX_RAW),
                "pan": 0.0,
                "stereo_sep": 0.0,
                "slots": [],
            }
            mixer_tracks.append(cur_mixer)
            pending_mixer_name = None
            records += 1
        elif key == 225:
            cur_mixer = None
            ev225_raw = bytes(raw)
        elif cur_channel is not None:
            if key == 21 and value is not None:
                cur_channel["ch_type"] = int(value)
                cur_channel["kind"] = _CHANNEL_TYPE_NAMES.get(int(value), "sampler")
            elif key == 0 and value is not None:
                cur_channel["enabled"] = bool(value)
            elif key == 203:
                cur_channel["name"] = flp_parser._string(raw, unicode_str)
            elif key == 192 and not cur_channel["name"]:
                cur_channel["name"] = flp_parser._string(raw, unicode_str)
            elif key == 201:
                cur_channel["plugin"] = flp_parser._string(raw, unicode_str)
            elif key == 196:
                cur_channel["sample_path"] = flp_parser._string(raw, unicode_str)
            elif key in (22, 104):
                mt = int.from_bytes(raw, "little", signed=True)
                cur_channel["mixer_track"] = max(0, mt)
            elif key == 219 and len(raw) >= 8:
                pan_raw, vol_raw = struct.unpack_from("<II", raw, 0)
                if pan_raw <= _CHAN_VOL_MAX_RAW:
                    cur_channel["pan"] = max(-1.0, min(1.0, (pan_raw - _CHAN_PAN_CENTER_RAW) / float(_CHAN_PAN_CENTER_RAW)))
                if vol_raw <= _CHAN_VOL_MAX_RAW:
                    cur_channel["volume"] = max(0.0, min(1.3, vol_raw / float(_CHAN_VOL_DEFAULT_RAW)))
            elif key == 12 and value is not None:
                cur_channel["volume"] = max(0.0, min(1.3, value / 100.0))
            elif key == 13 and value is not None:
                cur_channel["pan"] = max(-1.0, min(1.0, (value - 64) / 64.0))
            elif key == 132 and value is not None:
                cur_channel["cut_group"] = (int(value) >> 16) & 0xFFFF
                cur_channel["cut_by"] = int(value) & 0xFFFF
            elif key == 143 and value is not None:
                # Fallback if a synthetic FLP stores Cut/Cut-By in ev 143 high/low u16.
                if cur_channel["cut_group"] == 0 and cur_channel["cut_by"] == 0 and (int(value) >> 16) > 0:
                    cur_channel["cut_group"] = (int(value) >> 16) & 0xFFFF
                    cur_channel["cut_by"] = int(value) & 0xFFFF
            elif key == 135 and value is not None and 0 <= int(value) <= 127:
                cur_channel["root_note"] = int(value)
            elif key == 234:
                cur_channel["envelope_raw"] = bytes(raw)
        elif cur_pattern is not None:
            if key == 193:
                cur_pattern["name"] = flp_parser._string(raw, unicode_str)
            elif key == 224:
                if raw and len(raw) % 24 == 0:
                    note_count = len(raw) // 24
                    if note_count > flp_parser._MAX_RECORDS - records:
                        raise ValueError("Pattern notes exceed inspection limit")
                    decoded_notes = flp_writer.decode_full_notes(raw)
                    if decoded_notes:
                        cur_pattern["notes"].extend(decoded_notes)
                        records += len(decoded_notes)
        elif cur_mixer is not None:
            if key == 201:
                cur_mixer["slots"].append(flp_parser._string(raw, unicode_str))
            elif key == 235 and len(raw) > 0:
                cur_mixer["has_ev235"] = True

        if records > flp_parser._MAX_RECORDS:
            raise ValueError("Project exceeds inspection limit")

    if not explicit_arr and (cur_arr["clips"] or cur_arr["tracks"]):
        arrangements.append(cur_arr)

    if tempo is None:
        tempo = (coarse_tempo + fine_tempo / 1000.0) if coarse_tempo else _DEFAULT_TEMPO_BPM
    if not math.isfinite(tempo) or tempo <= 0.0:
        tempo = _DEFAULT_TEMPO_BPM
    elif tempo < _MIN_TEMPO_BPM or tempo > _MAX_TEMPO_BPM:
        raw_tempo = tempo
        tempo = max(_MIN_TEMPO_BPM, min(_MAX_TEMPO_BPM, tempo))
        warnings.append(f"Clamped out-of-range tempo {raw_tempo} BPM to {tempo} BPM")

    time_sig = flp_parser._resolve_header_time_signature(ts_num, ts_den, ts_mode) or {
        "numerator": 4,
        "denominator": 4,
    }
    beats_per_bar = float(time_sig["numerator"]) * 4.0 / float(time_sig["denominator"])
    if not math.isfinite(beats_per_bar) or beats_per_bar <= 0:
        beats_per_bar = 4.0
    # FL Studio binary clock law: when header time-sig mode is active (ev 35 == 1) and
    # denominator (ev 18) != 4, 1 quarter note = ppq * (ev_18 / 4) ticks. When header ev 18 == 4
    # (even with bar-0 time-sig markers) or legacy ev 35 != 1, 1 quarter note = ppq ticks.
    if ts_mode == 1 and ts_den is not None and ts_den > 0 and ts_den != 4:
        ticks_per_quarter = float(ppq) * (float(ts_den) / 4.0)
    else:
        ticks_per_quarter = float(ppq)
    ticks_per_bar = ticks_per_quarter * beats_per_bar

    # Finalize channels (kinds, roles, decoded automation envelopes).
    channels_by_index: dict[int, dict[str, Any]] = {}
    envelopes_by_channel: dict[int, dict[str, Any]] = {}
    for ch in channels_list:
        env_raw = ch.pop("envelope_raw", None)
        if ch["kind"] is None:
            if env_raw is not None:
                ch["kind"] = "automation_clip"
            elif ch["sample_path"]:
                ch["kind"] = "sampler"
            elif ch["plugin"]:
                ch["kind"] = "generator"
            else:
                ch["kind"] = "sampler"
        if not ch["name"]:
            ch["name"] = ch["plugin"] or f"Channel {ch['index'] + 1}"
        ch["role"] = _infer_synth_role(ch["name"], ch["plugin"], ch["kind"])
        if env_raw is not None:
            try:
                env_dec = flp_automation.decode_automation_envelope(env_raw, beats_per_bar=beats_per_bar)
                ch["envelope"] = {
                    "point_count": env_dec["point_count"],
                    "length_beats": env_dec["length_beats"],
                    "points": [
                        {
                            "position_beats": float(p["position_beats"]),
                            "value": float(p["value"]),
                            "tension": float(p["tension"]),
                            "mode": p["mode"],
                            "mode_code": int(p["mode_code"]),
                        }
                        for p in env_dec["points"]
                    ],
                }
                envelopes_by_channel[ch["index"]] = ch["envelope"]
            except ValueError as exc:
                warnings.append(f"Could not decode automation envelope on channel {ch['index']}: {exc}")
                ch["envelope"] = None
        else:
            ch["envelope"] = None
        channels_by_index[ch["index"]] = ch

    # Finalize patterns with computed tick lengths.
    patterns_list: list[dict[str, Any]] = []
    for p_idx in sorted(patterns_map):
        pat = patterns_map[p_idx]
        notes = pat["notes"]
        max_end = 0
        for n in notes:
            if n.get("muted"):
                continue
            step = max(int(n["length_ticks"]), max(1, ppq // 4))
            end_t = int(n["position_ticks"]) + step
            if end_t > max_end:
                max_end = end_t
        pat["note_count"] = len(notes)
        pat["active_note_count"] = sum(1 for n in notes if not n.get("muted"))
        pat["length_ticks"] = (
            int(math.ceil(max_end / ticks_per_bar) * ticks_per_bar) if max_end > 0 else 0
        )
        patterns_list.append(pat)

    # Select primary arrangement clips (first arrangement with clips, else arrangement 0).
    primary_arr: dict[str, Any] | None = None
    for arr in arrangements:
        if arr["clips"]:
            primary_arr = arr
            break
    if primary_arr is None and arrangements:
        primary_arr = arrangements[0]

    primary_clips: list[dict[str, Any]] = list(primary_arr["clips"]) if primary_arr is not None else []
    primary_tracks: dict[int, dict[str, Any]] = primary_arr["tracks"] if primary_arr is not None else {}
    muted_playlist_tracks: set[int] = {
        int(idx) for idx, info in primary_tracks.items() if not info.get("enabled", True)
    }

    # Annotate channel clips as audio_clip vs automation_clip and convert raw ev 233 offsets.
    # Audio clips store offset +24 in milliseconds; automation clips store it in beats.
    placements: list[dict[str, Any]] = []
    for clip in primary_clips:
        row = dict(clip)
        raw_off = float(row.get("start_offset_raw", 0.0))
        row["track_muted"] = int(row["track"]) in muted_playlist_tracks
        if row["kind"] == "channel":
            ch_info = channels_by_index.get(row["channel"])
            if ch_info is not None and (ch_info["kind"] == "automation_clip" or ch_info["envelope"] is not None):
                row["clip_type"] = "automation_clip"
                row["start_offset_beats"] = raw_off
                row["start_offset_sec"] = 0.0
            else:
                row["clip_type"] = "audio_clip"
                row["start_offset_beats"] = 0.0
                row["start_offset_sec"] = raw_off / 1000.0
        else:
            row["clip_type"] = "pattern"
            row["start_offset_beats"] = 0.0
            row["start_offset_sec"] = 0.0
        placements.append(row)

    # Pattern-only fallback when playlist placements are empty.
    render_mode = "playlist"
    if not placements:
        non_empty_pats = [p for p in patterns_list if p["active_note_count"] > 0]
        if non_empty_pats and fallback_pattern_mode:
            render_mode = "pattern_fallback"
            cursor = 0
            for pat in non_empty_pats:
                plen = max(int(round(ticks_per_bar)), pat["length_ticks"])
                placements.append({
                    "kind": "pattern",
                    "clip_type": "pattern",
                    "pattern": pat["index"],
                    "track": 1,
                    "position_ticks": cursor,
                    "length_ticks": plen,
                    "start_offset_ticks": 0,
                    "start_offset_raw": 0.0,
                    "start_offset_beats": 0.0,
                    "start_offset_sec": 0.0,
                    "muted": False,
                    "track_muted": False,
                })
                cursor += plen
            warnings.append("no_playlist_placements: rendered non-empty patterns sequentially")
        else:
            render_mode = "empty"
            warnings.append("no_playlist_placements")

    # Decode mixer routing (ev 235 + ev 225 send levels) and mixer track levels (ev 225).
    try:
        routing = flp_routing.decode_mixer_routing(data, version=version or None)
    except ValueError as exc:
        warnings.append(f"Could not decode mixer routing: {exc}")
        routing = {"track_count": len(mixer_tracks), "routes": [], "by_track": {}}

    ev225_track_params = _parse_ev225_mixer_params(ev225_raw, version=version or None)
    if not mixer_tracks:
        # Minimal FLP without explicit mixer blocks: synthesize Master + referenced inserts.
        max_mt = max((int(ch["mixer_track"]) for ch in channels_list), default=0)
        for idx in range(max_mt + 1):
            mixer_tracks.append({
                "index": idx,
                "name": "Master" if idx == 0 else f"Insert {idx}",
                "flags": None,
                "muted": False,
                "has_ev235": False,
                "volume": _MIXER_VOL_DEFAULT_RAW / float(_MIXER_VOL_MAX_RAW),
                "pan": 0.0,
                "stereo_sep": 0.0,
                "slots": [],
            })
    for mt in mixer_tracks:
        p = ev225_track_params.get(mt["index"])
        if p:
            mt.update(p)

    # Decode automation links (ev 227 + ev 230).
    try:
        raw_links = flp_automation.decode_automation_links(data, version=version or None)
    except ValueError as exc:
        warnings.append(f"Could not decode automation links: {exc}")
        raw_links = []

    automation_links: list[dict[str, Any]] = []
    for lk in raw_links:
        ch_idx = lk.get("channel_index")
        enriched = dict(lk)
        if ch_idx is not None and ch_idx in envelopes_by_channel:
            enriched["has_envelope"] = True
            enriched["channel_name"] = channels_by_index[ch_idx]["name"]
        else:
            enriched["has_envelope"] = False
            enriched["channel_name"] = None
        automation_links.append(enriched)

    # Compute total song length in ticks & seconds from placements (honoring clock scaling + ev 227 tempo map).
    max_tick = max(
        (int(c["position_ticks"]) + int(c["length_ticks"]) for c in placements),
        default=0,
    )
    tempo_map = _build_tempo_map(
        base_tempo=float(tempo),
        ticks_per_quarter=float(ticks_per_quarter),
        ticks_per_bar=float(ticks_per_bar),
        ev234_ticks_per_beat=float(ppq),
        channels=channels_list,
        placements=placements,
        automation_links=automation_links,
        max_tick=int(max_tick),
    )
    song_duration_sec = tempo_map.tick_to_sec(max_tick)

    return {
        "ok": True,
        "flp_path": str(guarded),
        "fl_version": version_str,
        "ppq": int(ppq),
        "ticks_per_quarter": float(ticks_per_quarter),
        "header_ts_mode": ts_mode,
        "header_ts_den": ts_den,
        "tempo": float(tempo),
        "has_tempo_automation": bool(tempo_map.is_dynamic),
        "time_signature": time_sig,
        "beats_per_bar": beats_per_bar,
        "title": title,
        "author": author,
        "genre": genre,
        "render_mode": render_mode,
        "header_channel_count": int(header_ch_count),
        "channels": channels_list,
        "patterns": patterns_list,
        "placements": placements,
        "muted_playlist_tracks": sorted(muted_playlist_tracks),
        "mixer_tracks": mixer_tracks,
        "mixer_routing": routing,
        "automation_links": automation_links,
        "song_length_ticks": int(max_tick),
        "song_duration_sec": round(song_duration_sec, 4),
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Lazy-import DSP helpers (numpy / scipy / soundfile only inside functions)
# ---------------------------------------------------------------------------

def _validate_source_sample_rate(sr_val: int) -> int:
    if not (_MIN_SOURCE_SAMPLE_RATE <= sr_val <= _MAX_SOURCE_SAMPLE_RATE):
        raise ValueError(
            f"Unsupported audio sample rate {sr_val} Hz "
            f"(must be in {_MIN_SOURCE_SAMPLE_RATE}..{_MAX_SOURCE_SAMPLE_RATE} Hz)"
        )
    return sr_val


def _flush_subnormals(arr: Any) -> Any:
    """Zero IEEE-754 subnormal magnitudes in-place to avoid IIR slowdowns & BLAS warnings."""
    import numpy as np

    arr[np.abs(arr) < 1e-30] = 0.0
    return arr


class _WavPackUnavailableError(ValueError):
    """Raised when a ``.wv`` (WavPack) sample cannot be decoded by soundfile, ffmpeg, or wvunpack."""


def _read_wav_pcm_capped(path: Path, max_sample_sec: float) -> tuple[Any, int]:
    """Read a standard RIFF WAV file via soundfile or stdlib wave with explicit frame cap."""
    import numpy as np

    try:
        import soundfile as sf

        with sf.SoundFile(str(path), "r") as fh:
            orig_sr = _validate_source_sample_rate(int(fh.samplerate))
            if fh.channels < 1 or fh.channels > _MAX_SAMPLE_CHANNELS:
                raise ValueError(f"Unsupported audio channel count: {fh.channels}")
            max_frames = max(1, int(orig_sr * max_sample_sec))
            total_frames = int(fh.frames)
            frames_to_read = min(total_frames, max_frames) if total_frames > 0 else max_frames
            return fh.read(frames=frames_to_read, dtype="float32", always_2d=True), orig_sr
    except Exception:
        pass

    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        orig_sr = _validate_source_sample_rate(int(wf.getframerate()))
        if ch < 1 or ch > _MAX_SAMPLE_CHANNELS:
            raise ValueError(f"Unsupported WAV channel count: {ch}")
        total_frames = int(wf.getnframes())
        max_frames = max(1, int(orig_sr * max_sample_sec))
        frames_to_read = min(total_frames, max_frames) if total_frames >= 0 else max_frames
        raw = wf.readframes(frames_to_read)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
        pcm = vals.astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    return pcm.reshape(-1, ch), orig_sr


def _decode_wavpack_fallback(path: Path, eff_max_sec: float) -> tuple[Any, int]:
    """Decode a ``.wv`` (WavPack) file via ``ffmpeg`` or ``wvunpack`` on PATH (safe static argv)."""
    guarded = path_guard.guard_path(path, mode="read", purpose="WavPack sample audio", allow_missing=False)
    if guarded.suffix.lower() != ".wv" or not guarded.is_file():
        raise ValueError(f"Expected an existing .wv file: {guarded}")
    if guarded.stat().st_size > MAX_SAMPLE_FILE_BYTES:
        raise ValueError(f"WavPack file exceeds {MAX_SAMPLE_FILE_BYTES // (1024 * 1024)} MiB limit: {guarded.name}")

    resolved_in = str(guarded.resolve())
    ffmpeg_exe = shutil.which("ffmpeg")
    wvunpack_exe = shutil.which("wvunpack")
    if not ffmpeg_exe and not wvunpack_exe:
        raise _WavPackUnavailableError(
            "WavPack (.wv) decoding failed: soundfile cannot decode .wv and neither "
            "'ffmpeg' nor 'wvunpack' was found on PATH. Install ffmpeg or wvunpack to preview .wv samples."
        )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    max_decoded_bytes = MAX_SAMPLE_FILE_BYTES * 4
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="flmcp_wv_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        attempts: list[tuple[str, list[str]]] = []
        if ffmpeg_exe:
            attempts.append((
                "ffmpeg",
                [
                    ffmpeg_exe,
                    "-nostdin",
                    "-v", "error",
                    "-y",
                    "-i", resolved_in,
                    "-t", f"{eff_max_sec:.3f}",
                    "-ac", "2",
                    "-fs", str(max_decoded_bytes),
                    "-f", "wav",
                    "-acodec", "pcm_s16le",
                    str(tmp_wav),
                ],
            ))
        if wvunpack_exe:
            total_s = max(0.01, float(eff_max_sec))
            hrs = int(total_s // 3600)
            rem_s = total_s - hrs * 3600
            mins = int(rem_s // 60)
            secs = rem_s - mins * 60
            until_arg = f"--until={hrs:02d}:{mins:02d}:{secs:05.2f}"
            attempts.append((
                "wvunpack",
                [
                    wvunpack_exe,
                    "-q",
                    "-y",
                    "-w",
                    until_arg,
                    resolved_in,
                    "-o", str(tmp_wav),
                ],
            ))

        for tool_name, cmd in attempts:
            if tmp_wav.exists():
                try:
                    tmp_wav.unlink()
                except OSError:
                    pass
            tmp_err = Path(tmp_dir) / f"{tool_name}.stderr"
            if tmp_err.exists():
                try:
                    tmp_err.unlink()
                except OSError:
                    pass
            rc: int | None = None
            aborted_reason: str | None = None
            try:
                with tmp_err.open("wb") as err_fh:
                    if subprocess.run is not _ORIG_SUBPROCESS_RUN:
                        proc = subprocess.run(
                            cmd,
                            shell=False,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=err_fh,
                            timeout=_WAVPACK_TIMEOUT_SEC,
                            creationflags=creationflags,
                        )
                        rc = int(proc.returncode)
                    else:
                        p = subprocess.Popen(
                            cmd,
                            shell=False,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=err_fh,
                            creationflags=creationflags,
                        )
                        deadline = time.monotonic() + _WAVPACK_TIMEOUT_SEC
                        try:
                            while True:
                                pol = p.poll()
                                if pol is not None:
                                    rc = int(pol)
                                    break
                                if time.monotonic() > deadline:
                                    p.kill()
                                    try:
                                        p.wait(timeout=2.0)
                                    except (OSError, subprocess.TimeoutExpired):
                                        pass
                                    raise subprocess.TimeoutExpired(cmd, _WAVPACK_TIMEOUT_SEC)
                                try:
                                    if tmp_wav.exists() and tmp_wav.stat().st_size > max_decoded_bytes:
                                        p.kill()
                                        try:
                                            p.wait(timeout=2.0)
                                        except (OSError, subprocess.TimeoutExpired):
                                            pass
                                        aborted_reason = f"{tool_name}: decoded WAV exceeds safety size cap"
                                        break
                                except OSError:
                                    pass
                                try:
                                    if tmp_err.exists() and tmp_err.stat().st_size > _WAVPACK_MAX_STDERR_BYTES:
                                        p.kill()
                                        try:
                                            p.wait(timeout=2.0)
                                        except (OSError, subprocess.TimeoutExpired):
                                            pass
                                        aborted_reason = f"{tool_name}: stderr exceeded safety cap"
                                        break
                                except OSError:
                                    pass
                                time.sleep(0.02)
                        finally:
                            if p.poll() is None:
                                try:
                                    p.kill()
                                    p.wait(timeout=2.0)
                                except (OSError, subprocess.TimeoutExpired):
                                    pass
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(f"{tool_name}: {exc}")
                continue
            if aborted_reason is not None:
                if tmp_wav.exists():
                    try:
                        tmp_wav.unlink()
                    except OSError:
                        pass
                errors.append(aborted_reason)
                continue
            if rc != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size == 0:
                stderr_snip = ""
                try:
                    with tmp_err.open("rb") as rf:
                        stderr_snip = rf.read(512).decode("utf-8", "replace").strip()[:160]
                except OSError:
                    pass
                errors.append(f"{tool_name} rc={rc}" + (f" ({stderr_snip})" if stderr_snip else ""))
                continue
            if tmp_wav.stat().st_size > max_decoded_bytes:
                errors.append(f"{tool_name}: decoded WAV exceeds safety size cap")
                continue
            try:
                return _read_wav_pcm_capped(tmp_wav, eff_max_sec)
            except Exception as exc:
                errors.append(f"{tool_name} read: {exc}")

    detail = "; ".join(errors) if errors else "no decoder succeeded"
    raise _WavPackUnavailableError(
        f"WavPack (.wv) decoding failed for '{guarded.name}' ({detail}). "
        "Ensure ffmpeg or wvunpack can decode this .wv file."
    )


def _load_stereo_sample(
    path: Path,
    target_sr: int,
    *,
    max_sample_sec: float = _MAX_RENDER_SECONDS + 5.0,
) -> tuple[Any, int]:
    """Load an audio file as ``(N, 2)`` float32 stereo resampled to ``target_sr``."""
    import numpy as np
    from . import sample_library

    file_size = path.stat().st_size
    if file_size > MAX_SAMPLE_FILE_BYTES:
        raise ValueError(
            f"Sample file exceeds {MAX_SAMPLE_FILE_BYTES // (1024 * 1024)} MiB limit "
            f"({file_size} bytes): {path.name}"
        )

    eff_max_sec = max(0.5, min(float(max_sample_sec), _MAX_RENDER_SECONDS + 5.0))
    arr: Any = None
    orig_sr = target_sr

    # 1. Try soundfile (WAV/FLAC/OGG/MP3/AIFF/float32) with explicit frame cap.
    sf_mod: Any = None
    try:
        import soundfile as sf

        sf_mod = sf
    except Exception:
        sf_mod = None

    if sf_mod is not None:
        sf_err_types = (getattr(sf_mod, "SoundFileError", RuntimeError), RuntimeError, OSError)
        try:
            with sf_mod.SoundFile(str(path), "r") as fh:
                orig_sr = _validate_source_sample_rate(int(fh.samplerate))
                if fh.channels < 1 or fh.channels > _MAX_SAMPLE_CHANNELS:
                    raise ValueError(f"Unsupported audio channel count: {fh.channels}")
                max_frames = max(1, int(orig_sr * eff_max_sec))
                total_frames = int(fh.frames)
                frames_to_read = min(total_frames, max_frames) if total_frames > 0 else max_frames
                arr = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)
        except sf_err_types:
            arr = None

    # 2. FL Studio Ogg-in-WAV (0x674F/0x6750) fallback via sample_library._extract_embedded_ogg.
    if arr is None and path.suffix.lower() == ".wav":
        ogg_bytes = sample_library._extract_embedded_ogg(path)
        if ogg_bytes is not None and sf_mod is not None:
            with sf_mod.SoundFile(io.BytesIO(ogg_bytes)) as fh:
                orig_sr = _validate_source_sample_rate(int(fh.samplerate))
                if fh.channels < 1 or fh.channels > _MAX_SAMPLE_CHANNELS:
                    raise ValueError(f"Unsupported audio channel count: {fh.channels}")
                max_frames = max(1, int(orig_sr * eff_max_sec))
                total_frames = int(fh.frames)
                frames_to_read = min(total_frames, max_frames) if total_frames > 0 else max_frames
                arr = fh.read(frames=frames_to_read, dtype="float32", always_2d=True)

    # 3. Pure-stdlib PCM WAV fallback with explicit frame cap.
    if arr is None and path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            orig_sr = _validate_source_sample_rate(int(wf.getframerate()))
            if ch < 1 or ch > _MAX_SAMPLE_CHANNELS:
                raise ValueError(f"Unsupported WAV channel count: {ch}")
            total_frames = int(wf.getnframes())
            max_frames = max(1, int(orig_sr * eff_max_sec))
            frames_to_read = min(total_frames, max_frames) if total_frames >= 0 else max_frames
            raw = wf.readframes(frames_to_read)
        if sw == 2:
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 4:
            pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sw == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            vals = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
            pcm = vals.astype(np.float32) / 8388608.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        arr = pcm.reshape(-1, ch)

    # 4. WavPack (.wv) fallback via ffmpeg or wvunpack when soundfile lacks WavPack support.
    if arr is None and path.suffix.lower() == ".wv":
        arr, orig_sr = _decode_wavpack_fallback(path, eff_max_sec)

    if arr is None or arr.size == 0:
        raise ValueError(f"Unable to decode audio sample: {path}")

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if orig_sr != target_sr and orig_sr > 0 and arr.shape[0] > 1:
        arr = _resample_stereo(arr, orig_sr, target_sr)

    _flush_subnormals(arr)
    return np.ascontiguousarray(arr, dtype=np.float32), orig_sr


def _resample_stereo(arr: Any, src_sr: int, dst_sr: int) -> Any:
    """Fast high-quality stereo resampler (polyphase when clean ratio, else linear)."""
    import numpy as np

    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Invalid resample rates: src_sr={src_sr}, dst_sr={dst_sr}")
    if src_sr == dst_sr or arr.shape[0] < 2:
        return arr
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    if up <= 320 and down <= 320:
        try:
            from scipy import signal

            out = signal.resample_poly(arr.astype(np.float64), up, down, axis=0)
            _flush_subnormals(out)
            return out.astype(np.float32)
        except Exception:
            pass
    n_out = max(1, int(round(arr.shape[0] * (dst_sr / float(src_sr)))))
    x_old = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
    left = np.interp(x_new, x_old, arr[:, 0])
    right = np.interp(x_new, x_old, arr[:, 1])
    out_lin = np.stack([left, right], axis=1).astype(np.float32)
    _flush_subnormals(out_lin)
    return out_lin


def _apply_lowpass_sweep(
    stereo: Any,
    cutoff_blocks_hz: Any,
    sr: int,
    block_size: int,
    *,
    state: dict[str, Any] | None = None,
) -> Any:
    """Apply a click-free 2-pole (12 dB/oct) lowpass filter with per-block cutoff frequency."""
    import numpy as np

    n = stereo.shape[0]
    if n == 0:
        return stereo
    nyq_cap = 0.46 * sr
    try:
        from scipy import signal
    except ImportError:
        signal = None

    out = np.empty_like(stereo, dtype=np.float32)
    n_stages = 2
    if signal is not None:
        # Track previous stage outputs directly; SciPy DF2T lfilter([1-a], [1, -a]) expects zi = a * y_prev.
        if state is not None and "y_prev" in state:
            y_prev = state["y_prev"]
        else:
            y_prev = [np.zeros((1, 2), dtype=np.float64) for _ in range(n_stages)]
            if state is not None:
                state["y_prev"] = y_prev
        for bi, start in enumerate(range(0, n, block_size)):
            end = min(n, start + block_size)
            fc = float(cutoff_blocks_hz[min(bi, len(cutoff_blocks_hz) - 1)])
            fc = max(30.0, min(nyq_cap, fc))
            seg = stereo[start:end].astype(np.float64)
            if fc >= nyq_cap * 0.96:
                for st in range(n_stages):
                    y_prev[st][:] = seg[-1:]
                    _flush_subnormals(y_prev[st])
                out[start:end] = stereo[start:end]
                continue
            a = math.exp(-2.0 * math.pi * fc / sr)
            b = [1.0 - a]
            aa = [1.0, -a]
            cur = seg
            for st in range(n_stages):
                nxt, _ = signal.lfilter(b, aa, cur, axis=0, zi=a * y_prev[st])
                _flush_subnormals(nxt)
                y_prev[st][:] = nxt[-1:]
                cur = nxt
            out[start:end] = cur.astype(np.float32)
        _flush_subnormals(out)
        return out

    # Pure-numpy 2-pole fallback if scipy is absent.
    if state is not None and "y_prev_np" in state:
        y_prev_np = state["y_prev_np"]
    else:
        y_prev_np = [np.zeros(2, dtype=np.float64) for _ in range(n_stages)]
        if state is not None:
            state["y_prev_np"] = y_prev_np
    for bi, start in enumerate(range(0, n, block_size)):
        end = min(n, start + block_size)
        fc = max(30.0, min(nyq_cap, float(cutoff_blocks_hz[min(bi, len(cutoff_blocks_hz) - 1)])))
        if fc >= nyq_cap * 0.96:
            seg = stereo[start:end]
            for st in range(n_stages):
                y_prev_np[st][:] = seg[-1]
                _flush_subnormals(y_prev_np[st])
            out[start:end] = seg
            continue
        a = math.exp(-2.0 * math.pi * fc / sr)
        one_minus_a = 1.0 - a
        for idx in range(start, end):
            val = stereo[idx].astype(np.float64)
            for st in range(n_stages):
                y_prev_np[st] = one_minus_a * val + a * y_prev_np[st]
                val = y_prev_np[st]
            out[idx] = val.astype(np.float32)
        for st in range(n_stages):
            _flush_subnormals(y_prev_np[st])
    _flush_subnormals(out)
    return out


def _apply_highpass_sweep(
    stereo: Any,
    cutoff_blocks_hz: Any,
    sr: int,
    block_size: int,
    *,
    state: dict[str, Any] | None = None,
) -> Any:
    """Apply a click-free 4-pole (24 dB/oct) highpass filter with per-block cutoff frequency."""
    import numpy as np

    n = stereo.shape[0]
    if n == 0:
        return stereo
    nyq_cap = 0.45 * sr
    try:
        from scipy import signal
    except ImportError:
        signal = None

    out = np.empty_like(stereo, dtype=np.float32)
    # 4 cascaded 1-pole highpass stages: y[n] = ((1+a)/2)*(x[n] - x[n-1]) + a*y[n-1].
    n_stages = 4
    if signal is not None:
        if state is not None and "x_prev" in state and "y_prev" in state:
            x_prev = state["x_prev"]
            y_prev = state["y_prev"]
        else:
            x_prev = [np.zeros((1, 2), dtype=np.float64) for _ in range(n_stages)]
            y_prev = [np.zeros((1, 2), dtype=np.float64) for _ in range(n_stages)]
            if state is not None:
                state["x_prev"] = x_prev
                state["y_prev"] = y_prev
        for bi, start in enumerate(range(0, n, block_size)):
            end = min(n, start + block_size)
            fc = float(cutoff_blocks_hz[min(bi, len(cutoff_blocks_hz) - 1)])
            fc = max(10.0, min(nyq_cap, fc))
            seg = stereo[start:end].astype(np.float64)
            if fc <= 22.0:
                for st in range(n_stages):
                    x_prev[st][:] = seg[-1:]
                    y_prev[st][:] = seg[-1:]
                    _flush_subnormals(x_prev[st])
                    _flush_subnormals(y_prev[st])
                out[start:end] = stereo[start:end]
                continue
            a = math.exp(-2.0 * math.pi * fc / sr)
            b0 = 0.5 * (1.0 + a)
            b = [b0, -b0]
            aa = [1.0, -a]
            cur = seg
            for st in range(n_stages):
                zi = -b0 * x_prev[st] + a * y_prev[st]
                nxt, _ = signal.lfilter(b, aa, cur, axis=0, zi=zi)
                _flush_subnormals(nxt)
                x_prev[st][:] = cur[-1:]
                y_prev[st][:] = nxt[-1:]
                cur = nxt
            out[start:end] = cur.astype(np.float32)
        _flush_subnormals(out)
        return out

    # Pure-numpy 4-pole fallback when scipy is absent.
    if state is not None and "x_prev_np" in state and "y_prev_np" in state:
        x_prev_np = state["x_prev_np"]
        y_prev_np = state["y_prev_np"]
    else:
        x_prev_np = [np.zeros(2, dtype=np.float64) for _ in range(n_stages)]
        y_prev_np = [np.zeros(2, dtype=np.float64) for _ in range(n_stages)]
        if state is not None:
            state["x_prev_np"] = x_prev_np
            state["y_prev_np"] = y_prev_np
    for bi, start in enumerate(range(0, n, block_size)):
        end = min(n, start + block_size)
        fc = max(10.0, min(nyq_cap, float(cutoff_blocks_hz[min(bi, len(cutoff_blocks_hz) - 1)])))
        if fc <= 22.0:
            seg = stereo[start:end]
            for st in range(n_stages):
                x_prev_np[st][:] = seg[-1]
                y_prev_np[st][:] = seg[-1]
            out[start:end] = seg
            continue
        a = math.exp(-2.0 * math.pi * fc / sr)
        b0 = 0.5 * (1.0 + a)
        for idx in range(start, end):
            val = stereo[idx].astype(np.float64)
            for st in range(n_stages):
                y_cur = b0 * (val - x_prev_np[st]) + a * y_prev_np[st]
                x_prev_np[st] = val
                y_prev_np[st] = y_cur
                val = y_cur
            out[idx] = val.astype(np.float32)
        for st in range(n_stages):
            _flush_subnormals(x_prev_np[st])
            _flush_subnormals(y_prev_np[st])
    _flush_subnormals(out)
    return out


def _polyblep_saw(phase_rad: Any, dt: Any) -> Any:
    """Fast vectorized PolyBLEP band-limited sawtooth with rich harmonics up to Nyquist."""
    import numpy as np

    p = (phase_rad * (1.0 / (2.0 * math.pi))) % 1.0
    y = 2.0 * p - 1.0
    m1 = p < dt
    if np.any(m1):
        d1 = dt[m1] if np.ndim(dt) > 0 else dt
        t1 = p[m1] / np.maximum(d1, 1e-12)
        y[m1] -= (t1 + t1 - t1 * t1 - 1.0)
    m2 = p > (1.0 - dt)
    if np.any(m2):
        d2 = dt[m2] if np.ndim(dt) > 0 else dt
        t2 = (p[m2] - 1.0) / np.maximum(d2, 1e-12)
        y[m2] -= (t2 * t2 + t2 + t2 + 1.0)
    return y


def _one_pole_lp_stereo(stereo: Any, fc: float, sr: int) -> Any:
    """Fast 1-pole stereo lowpass filter for warm synth voicing."""
    import numpy as np

    fc = max(60.0, min(0.45 * sr, float(fc)))
    a = math.exp(-2.0 * math.pi * fc / sr)
    try:
        from scipy import signal

        y = signal.lfilter([1.0 - a], [1.0, -a], stereo, axis=0)
        _flush_subnormals(y)
        return y
    except ImportError:
        out = np.empty_like(stereo)
        prev = np.zeros(2, dtype=np.float64)
        om = 1.0 - a
        for i in range(stereo.shape[0]):
            prev = om * stereo[i] + a * prev
            out[i] = prev
        return out


def _one_pole_hp_mono(sig: Any, fc: float, sr: int) -> Any:
    """Fast 1-pole mono highpass filter (used to keep Reese stereo side strictly > 120 Hz)."""
    import numpy as np

    fc = max(20.0, min(0.45 * sr, float(fc)))
    a = math.exp(-2.0 * math.pi * fc / sr)
    b0 = 0.5 * (1.0 + a)
    try:
        from scipy import signal

        y = signal.lfilter([b0, -b0], [1.0, -a], sig)
        _flush_subnormals(y)
        return y
    except ImportError:
        out = np.empty_like(sig)
        px = 0.0
        py = 0.0
        for i in range(sig.shape[0]):
            x = float(sig[i])
            py = b0 * (x - px) + a * py
            px = x
            out[i] = py
        return out


# ---------------------------------------------------------------------------
# Voice synthesizers (Sampler + Role-Aware Polyphonic Generators + Slides)
# ---------------------------------------------------------------------------

def _clamp_midi(midi: float) -> float:
    m = float(midi)
    if not math.isfinite(m):
        return 60.0
    return max(0.0, min(127.0, m))


def _build_note_midi_curve(
    n_samples: int,
    sr: int,
    base_midi: float,
    note_start_sec: float,
    slides: list[dict[str, Any]],
) -> Any:
    """Build per-sample MIDI pitch trajectory honoring FL Studio slide notes."""
    import numpy as np

    if not slides:
        return None
    clamped_base = _clamp_midi(base_midi)
    curve = np.full(n_samples, clamped_base, dtype=np.float64)
    cur_pitch = clamped_base
    max_span_sec = n_samples / float(sr)
    for sl in slides:
        dt_start = float(sl["start_sec"]) - note_start_sec
        if not math.isfinite(dt_start) or dt_start >= max_span_sec:
            continue
        sl_start = max(0, int(round(dt_start * sr)))
        if sl_start >= n_samples:
            continue
        raw_sl_dur = float(sl["duration_sec"])
        if not math.isfinite(raw_sl_dur) or raw_sl_dur <= 0.0:
            raw_sl_dur = 0.005
        sl_dur_sec = min(raw_sl_dur, max_span_sec + 1.0)
        sl_dur = max(1, int(round(sl_dur_sec * sr)))
        sl_end = min(n_samples, sl_start + sl_dur)
        target_pitch = _clamp_midi(sl["target_midi"])
        seg_len = sl_end - sl_start
        if seg_len > 0:
            frac = np.linspace(0.0, seg_len / float(sl_dur), seg_len, endpoint=False)
            curve[sl_start:sl_end] = cur_pitch + (target_pitch - cur_pitch) * frac
            cur_pitch = float(cur_pitch + (target_pitch - cur_pitch) * (seg_len / float(sl_dur)))
        if sl_end < n_samples:
            curve[sl_end:] = target_pitch
            cur_pitch = target_pitch
    return curve


def _synth_gm_drum_voice(
    midi: int,
    role_hint: str,
    sr: int,
    velocity: float,
    seed: int,
) -> Any:
    """Synthesize a crisp stereo percussion voice (GM / FL FPC mapped)."""
    import numpy as np

    midi = max(0, min(127, int(midi)))
    rng = np.random.default_rng(seed)
    hint = role_hint.casefold()

    # Determine percussion archetype from MIDI note (GM / FPC) or channel name hint.
    if midi in (35, 36) or ("kick" in hint and midi == 60):
        kind = "kick"
    elif midi == 39 or ("clap" in hint and midi == 60):
        kind = "clap"
    elif midi in (37, 38, 40) or ("snare" in hint and midi == 60):
        kind = "snare"
    elif midi in (42, 44) or (("hat" in hint or "hh" in hint) and "open" not in hint and midi == 60):
        kind = "closed_hat"
    elif midi in (46, 49, 51, 52, 55, 57) or ("open" in hint and "hat" in hint and midi == 60):
        kind = "open_hat"
    elif midi in (41, 43, 45, 47, 48, 50) or ("tom" in hint and midi == 60):
        kind = "tom"
    elif "kick" in hint:
        kind = "kick"
    elif "snare" in hint:
        kind = "snare"
    elif "clap" in hint:
        kind = "clap"
    elif "hat" in hint:
        kind = "closed_hat"
    else:
        kind = "perc"

    if kind == "kick":
        n = max(16, int(0.32 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        freq = 50.0 + 115.0 * np.exp(-t / 0.024)
        phase = 2.0 * math.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t / 0.10) * np.minimum(1.0, t / 0.0015)
        click = rng.standard_normal(n) * np.exp(-t / 0.0025) * 0.25
        sig = np.tanh(1.5 * (body + click)) * 0.52 * velocity
        return np.stack([sig, sig], axis=1).astype(np.float32)

    if kind == "snare":
        n = max(16, int(0.24 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        freq = 185.0 + 45.0 * np.exp(-t / 0.015)
        body = np.sin(2.0 * math.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.045)
        noise = rng.standard_normal(n)
        # First-difference high-emphasis for snare wires.
        hp_noise = np.diff(noise, prepend=0.0) * 0.65
        sig = (0.45 * body + 0.55 * hp_noise * np.exp(-t / 0.075)) * 0.50 * velocity
        sig *= np.minimum(1.0, t / 0.001)
        return np.stack([sig, sig * 0.98], axis=1).astype(np.float32)

    if kind == "clap":
        n = max(16, int(0.24 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        noise = np.diff(rng.standard_normal(n), prepend=0.0) * 0.6
        env = (
            0.55 * np.exp(-np.maximum(0.0, t) / 0.008) * (t >= 0.0)
            + 0.55 * np.exp(-np.maximum(0.0, t - 0.011) / 0.008) * (t >= 0.011)
            + 0.70 * np.exp(-np.maximum(0.0, t - 0.022) / 0.060) * (t >= 0.022)
        )
        sig = np.tanh(noise * env * 1.4) * 0.48 * velocity
        return np.stack([sig, sig], axis=1).astype(np.float32)

    if kind in ("closed_hat", "open_hat"):
        dur = 0.09 if kind == "closed_hat" else 0.38
        tau = 0.024 if kind == "closed_hat" else 0.14
        n = max(16, int(dur * sr))
        t = np.arange(n, dtype=np.float64) / sr
        noise = rng.standard_normal(n)
        hp = np.diff(np.diff(noise, prepend=0.0), prepend=0.0) * 0.35
        metallic = (
            np.sin(2.0 * math.pi * 6240.0 * t)
            + 0.8 * np.sin(2.0 * math.pi * 7810.0 * t)
            + 0.6 * np.sin(2.0 * math.pi * 9120.0 * t)
        ) * 0.14
        sig = (hp + metallic) * np.exp(-t / tau) * np.minimum(1.0, t / 0.001) * 0.38 * velocity
        return np.stack([sig, sig], axis=1).astype(np.float32)

    if kind == "tom":
        n = max(16, int(0.28 * sr))
        t = np.arange(n, dtype=np.float64) / sr
        base_f = 75.0 + max(0, midi - 41) * 11.0
        freq = base_f * (1.0 + 0.35 * np.exp(-t / 0.03))
        sig = np.sin(2.0 * math.pi * np.cumsum(freq) / sr) * np.exp(-t / 0.09) * 0.48 * velocity
        return np.stack([sig, sig], axis=1).astype(np.float32)

    # Generic pitched percussion / rim / woodblock.
    n = max(16, int(0.14 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = min(0.35 * sr, 440.0 * (2.0 ** ((midi - 69) / 12.0)))
    sig = (np.sin(2.0 * math.pi * f0 * t) + 0.4 * np.sin(2.0 * math.pi * min(0.45 * sr, f0 * 2.7) * t))
    sig = sig * np.exp(-t / 0.035) * np.minimum(1.0, t / 0.001) * 0.38 * velocity
    return np.stack([sig, sig], axis=1).astype(np.float32)


def _synth_generator_voice(
    role: str,
    midi: float,
    duration_sec: float,
    velocity: float,
    mod_x: int,
    release_byte: int,
    sr: int,
    note_start_sec: float,
    slides: list[dict[str, Any]],
    voice_seed: int,
    channel_name: str,
    *,
    max_voice_samples: int | None = None,
) -> Any:
    """Render a single role-aware polyphonic synth voice as ``(M, 2)`` float32 stereo."""
    import numpy as np

    midi = _clamp_midi(midi)
    cap_samples = (
        max(16, int(max_voice_samples))
        if max_voice_samples is not None
        else max(16, int(round((_MAX_RENDER_SECONDS + 2.0) * sr)))
    )

    if role == "drums":
        drum_voice = _synth_gm_drum_voice(int(round(midi)), channel_name, sr, velocity, voice_seed)
        return drum_voice[:cap_samples]

    vel_gain = max(0.0, min(1.2, float(velocity))) ** 1.15
    bright = max(0.25, min(1.8, (float(mod_x) / 128.0)))
    rel_scale = max(0.3, min(2.5, float(release_byte) / 64.0))

    raw_dur = float(duration_sec) if math.isfinite(float(duration_sec)) else 0.02
    hold_sec = max(0.02, min(raw_dur, cap_samples / float(sr)))

    # Role-specific ADSR timings.
    if role == "808":
        atk_s, dec_s, sus_lvl, rel_s = 0.006, 0.14, 0.86, 0.065 * rel_scale
    elif role == "bass":
        atk_s, dec_s, sus_lvl, rel_s = 0.008, 0.12, 0.78, 0.055 * rel_scale
    elif role == "supersaw":
        atk_s = min(0.055, max(0.008, hold_sec * 0.10))
        dec_s, sus_lvl, rel_s = 0.16, 0.86, 0.16 * rel_scale
    elif role == "pad":
        atk_s = min(0.16, max(0.025, hold_sec * 0.28))
        dec_s, sus_lvl, rel_s = 0.20, 0.84, 0.22 * rel_scale
    elif role == "pluck":
        atk_s, dec_s, sus_lvl, rel_s = 0.003, 0.12, 0.24, 0.10 * rel_scale
    else:  # lead / synth / 3x Osc / Sytrus / FLEX
        atk_s, dec_s, sus_lvl, rel_s = 0.009, 0.085, 0.78, 0.040 * rel_scale

    total_sec = min(hold_sec + rel_s, cap_samples / float(sr))
    n = max(16, min(cap_samples, int(round(total_sec * sr))))
    hold_n = min(n, max(8, int(round(hold_sec * sr))))
    t = np.arange(n, dtype=np.float64) / sr

    # Build ADSR envelope.
    env = np.empty(n, dtype=np.float64)
    atk_n = min(hold_n, max(2, int(round(atk_s * sr))))
    env[:atk_n] = np.linspace(0.0, 1.0, atk_n, endpoint=False)
    if hold_n > atk_n:
        dt = t[atk_n:hold_n] - t[atk_n]
        env[atk_n:hold_n] = sus_lvl + (1.0 - sus_lvl) * np.exp(-dt / max(0.01, dec_s))
    if n > hold_n:
        end_lvl = float(env[hold_n - 1])
        rt = np.linspace(0.0, 1.0, n - hold_n, endpoint=True)
        # Smooth cosine-exponential release preventing clicks.
        env[hold_n:] = end_lvl * np.exp(-rt * 4.5) * (1.0 - rt)

    # Instantaneous frequency & phase (honoring FL slide notes).
    midi_curve = _build_note_midi_curve(n, sr, midi, note_start_sec, slides)
    nyq = 0.45 * sr
    if midi_curve is not None:
        freq_arr = np.clip(440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0)), 18.0, nyq)
        phase = 2.0 * math.pi * np.cumsum(freq_arr) / sr
        dt_arr: Any = freq_arr / float(sr)
        f_ref = float(np.max(freq_arr))
    else:
        f0 = max(18.0, min(nyq, 440.0 * (2.0 ** ((midi - 69.0) / 12.0))))
        phase = 2.0 * math.pi * f0 * t
        dt_arr = f0 / float(sr)
        f_ref = f0

    rng = np.random.default_rng(voice_seed)

    if role == "808":
        # Warm sub sine + gentle punch transient + mild tanh saturation (100% mono sub).
        if midi_curve is None:
            punch_st = 5.0 * np.exp(-t / 0.018)
            f_808 = np.clip(f_ref * (2.0 ** (punch_st / 12.0)), 18.0, nyq)
            ph = 2.0 * math.pi * np.cumsum(f_808) / sr
        else:
            ph = phase
        raw = np.sin(ph)
        if f_ref * 2.0 < nyq:
            raw = raw + 0.16 * bright * np.sin(2.0 * ph)
        if f_ref * 3.0 < nyq:
            raw = raw + 0.05 * bright * np.sin(3.0 * ph)
        sig = np.tanh(1.45 * raw) * env * 0.50 * vel_gain
        return np.stack([sig, sig], axis=1).astype(np.float32)

    if role == "bass":
        # Reese / Bass: rock-solid mono <120 Hz sub + LFO-detuned wide PolyBLEP mid harmonics.
        sub = 0.58 * np.sin(phase)
        lfo = np.sin(2.0 * math.pi * 0.75 * t + float(rng.uniform(0.0, 2.0 * math.pi)))
        ph_lfo = 2.0 * math.pi * np.cumsum(0.0035 * lfo * (f_ref if midi_curve is None else freq_arr)) / sr
        det_a = 2.0 ** (13.0 / 1200.0)
        det_b = 2.0 ** (-13.0 / 1200.0)
        p0 = float(rng.uniform(0.0, 2.0 * math.pi))
        p1 = float(rng.uniform(0.0, 2.0 * math.pi))
        p2 = float(rng.uniform(0.0, 2.0 * math.pi))
        saw_c = _polyblep_saw(phase + p0, dt_arr)
        saw_l = _polyblep_saw(phase * det_a + ph_lfo + p1, dt_arr * det_a)
        saw_r = _polyblep_saw(phase * det_b - ph_lfo + p2, dt_arr * det_b)
        mid_harm = 0.34 * saw_c + 0.28 * (saw_l + saw_r)
        side_raw = 0.36 * (saw_l - saw_r)
        # 2-pole highpass stereo side above 220 Hz and add AFTER saturation so <120 Hz sub stays rock-solid mono!
        side_hi = _one_pole_hp_mono(_one_pole_hp_mono(side_raw, 220.0, sr), 220.0, sr)
        reese_lp = _one_pole_lp_stereo(np.stack([mid_harm, side_hi], axis=1), min(nyq, 2400.0 * bright), sr)
        mono_core = np.tanh(1.30 * (sub + reese_lp[:, 0]))
        side_clean = 0.85 * reese_lp[:, 1]
        left = (mono_core + side_clean) * env * 0.38 * vel_gain
        right = (mono_core - side_clean) * env * 0.38 * vel_gain
        return np.stack([left, right], axis=1).astype(np.float32)

    if role == "supersaw":
        # Rich 7-oscillator JP-8000 detuned PolyBLEP supersaw (5 unison + 2 upper-octave air shimmer).
        det_cents = (-34.0, -17.0, 0.0, 17.0, 34.0)
        pans = (-0.95, 0.78, 0.0, -0.78, 0.95)
        weights = (0.76, 0.84, 0.52, 0.84, 0.76)
        init_phases = rng.uniform(0.0, 2.0 * math.pi, size=len(det_cents))
        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        for cents, pan_v, w, ph0 in zip(det_cents, pans, weights, init_phases):
            ratio = 2.0 ** (cents / 1200.0)
            v = _polyblep_saw(phase * ratio + ph0, dt_arr * ratio) * w
            g_l, g_r = _pan_gains(pan_v)
            left += v * g_l
            right += v * g_r
        # Wide upper-octave PolyBLEP shimmer layer for authentic modern EDM brightness & open cutoff headroom.
        if f_ref * 2.0 < nyq:
            oct_phases = rng.uniform(0.0, 2.0 * math.pi, size=2)
            for cents, pan_v, ph0 in ((-16.0, -0.88, oct_phases[0]), (16.0, 0.88, oct_phases[1])):
                ratio = 2.0 * (2.0 ** (cents / 1200.0))
                v = _polyblep_saw(phase * ratio + ph0, np.minimum(0.49, dt_arr * ratio)) * (0.50 * bright)
                g_l, g_r = _pan_gains(pan_v)
                left += v * g_l
                right += v * g_r
        # Sample-rate-invariant bilinear high-shelf biquad (+3.0 dB @ 4000 Hz, Q=0.707)
        # so Supersaw sounds tonally consistent between 22050 Hz and 44100 Hz.
        raw_stereo = np.stack([left, right], axis=1)
        eq_stereo = _high_shelf_biquad_stereo(raw_stereo, sr, fc=4000.0, gain_db=3.0, q=0.707)
        norm = 0.068 * vel_gain
        stereo = eq_stereo * (env * norm)[:, None]
        return stereo.astype(np.float32)

    if role == "pad":
        # Warm analog stereo chorus pad (5 detuned PolyBLEP saw+sine voices + warm LP filter, no NES buzz).
        det_cents = (-18.0, -7.0, 0.0, 7.0, 18.0)
        pans = (-0.85, 0.60, 0.0, -0.60, 0.85)
        weights = (0.55, 0.65, 0.50, 0.65, 0.55)
        init_phases = rng.uniform(0.0, 2.0 * math.pi, size=len(det_cents))
        chorus_lfo = 0.0022 * np.sin(2.0 * math.pi * 0.42 * t + float(rng.uniform(0.0, 2.0 * math.pi)))
        ph_mod = 2.0 * math.pi * np.cumsum(chorus_lfo * (f_ref if midi_curve is None else freq_arr)) / sr
        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        for idx_v, (cents, pan_v, w, ph0) in enumerate(zip(det_cents, pans, weights, init_phases)):
            ratio = 2.0 ** (cents / 1200.0)
            sign = 1.0 if (idx_v % 2 == 0) else -1.0
            ph_v = phase * ratio + sign * ph_mod + ph0
            v = (0.62 * _polyblep_saw(ph_v, dt_arr * ratio) + 0.38 * np.sin(ph_v)) * w
            g_l, g_r = _pan_gains(pan_v)
            left += v * g_l
            right += v * g_r
        stereo = np.stack([left, right], axis=1)
        stereo = _one_pole_lp_stereo(stereo, min(nyq, 1650.0 * bright), sr)
        stereo *= (env * 0.165 * vel_gain)[:, None]
        return stereo.astype(np.float32)

    if role == "pluck":
        # Warm analog pluck / Rhodes / keys: woody FM + PolyBLEP harmonic body + decaying LP brightness + stereo chorus.
        fm_decay = np.exp(-t / 0.075)
        lp_env = 0.35 + 0.65 * np.exp(-t / 0.095)
        det_a = 2.0 ** (5.5 / 1200.0)
        det_b = 2.0 ** (-5.5 / 1200.0)
        fm_idx = 0.72 * bright * fm_decay
        carrier = np.sin(phase + fm_idx * np.sin(2.0 * phase))
        saw_l = _polyblep_saw(phase * det_a + 0.3, dt_arr * det_a)
        saw_r = _polyblep_saw(phase * det_b + 1.1, dt_arr * det_b)
        warm_saw = _one_pole_lp_stereo(np.stack([saw_l, saw_r], axis=1), min(nyq, 2200.0 * bright), sr)
        left = (0.68 * carrier + 0.34 * warm_saw[:, 0] * lp_env) * env * 0.25 * vel_gain
        right = (0.68 * carrier + 0.34 * warm_saw[:, 1] * lp_env) * env * 0.25 * vel_gain
        return np.stack([left, right], axis=1).astype(np.float32)

    # Default: band-limited bright harmonic lead / synth (Sytrus, 3x Osc, FLEX, Harmor, etc.).
    # Octave-weighted harmonic spectrum preserves pitch-class clarity while sounding full and bright.
    harmonics = ((1, 1.00), (2, 0.36), (3, 0.12), (4, 0.14), (5, 0.05), (6, 0.04))
    core = np.zeros(n, dtype=np.float64)
    for h, amp in harmonics:
        if f_ref * h >= nyq:
            break
        w = amp * (bright if h >= 3 else 1.0)
        core += w * np.sin(h * phase)
    det = 2.0 ** (4.5 / 1200.0)
    side_l = 0.14 * np.sin(phase * det + 0.35)
    side_r = 0.14 * np.sin(phase / det + 1.05)
    left = (core + side_l) * env * 0.36 * vel_gain
    right = (core + side_r) * env * 0.36 * vel_gain
    return np.stack([left, right], axis=1).astype(np.float32)


def _render_sampler_voice(
    sample_stereo: Any,
    midi: float,
    duration_sec: float,
    length_ticks: int,
    velocity: float,
    release_byte: int,
    sr: int,
    note_start_sec: float,
    slides: list[dict[str, Any]],
    *,
    root_note: int = 60,
    channel_name: str = "",
    max_voice_samples: int | None = None,
) -> Any:
    """Render one pitch-shifted Sampler channel hit with optional FL slide glide."""
    import numpy as np

    src_len = sample_stereo.shape[0]
    if src_len == 0:
        return np.zeros((0, 2), dtype=np.float32)

    midi = _clamp_midi(midi)
    base_root = float(max(0, min(127, int(root_note))))
    cap_samples = (
        max(1, int(max_voice_samples))
        if max_voice_samples is not None
        else max(1, int(round((_MAX_RENDER_SECONDS + 2.0) * sr)))
    )
    eff_dur = max(0.02, min(float(duration_sec) if math.isfinite(float(duration_sec)) else 0.02, cap_samples / float(sr)))

    perc_boost = _SAMPLER_PERC_CLARITY_GAIN if (channel_name and _PERC_SAMPLER_NAME_RE.search(channel_name)) else 1.0
    vel_gain = (max(0.0, min(1.2, float(velocity))) ** 1.15) * _SAMPLER_HEADROOM_GAIN * perc_boost
    base_rate = max(0.0625, min(16.0, 2.0 ** ((midi - base_root) / 12.0)))
    sample_dur = src_len / (sr * base_rate)

    # One-shot behavior for drums/short samples & step-sequencer hits (length_ticks == 0).
    is_oneshot = length_ticks == 0 or sample_dur <= max(eff_dur + 0.35, 0.65)
    rel_s = max(0.02, 0.08 * (float(release_byte) / 64.0))
    if is_oneshot:
        out_len = max(1, min(cap_samples, int(round(sample_dur * sr))))
    else:
        out_len = max(1, min(cap_samples, int(round(sample_dur * sr)), int(round((eff_dur + rel_s) * sr))))

    if slides:
        midi_curve = _build_note_midi_curve(out_len, sr, midi, note_start_sec, slides)
        rates = np.clip(2.0 ** ((midi_curve - base_root) / 12.0), 0.0625, 16.0)
        read_pos = np.cumsum(rates) - rates[0]
        valid = read_pos < (src_len - 1)
        if not np.any(valid):
            return np.zeros((0, 2), dtype=np.float32)
        out_len = int(np.count_nonzero(valid))
        read_pos = read_pos[:out_len]
        idx0 = read_pos.astype(np.int64)
        frac = (read_pos - idx0).astype(np.float32)[:, None]
        voice = sample_stereo[idx0] * (1.0 - frac) + sample_stereo[idx0 + 1] * frac
    elif abs(base_rate - 1.0) < 1e-4:
        take = min(src_len, out_len)
        voice = sample_stereo[:take].copy()
        out_len = take
    else:
        read_pos = np.arange(out_len, dtype=np.float64) * base_rate
        valid = read_pos < (src_len - 1)
        out_len = int(np.count_nonzero(valid))
        if out_len <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        read_pos = read_pos[:out_len]
        idx0 = read_pos.astype(np.int64)
        frac = (read_pos - idx0).astype(np.float32)[:, None]
        voice = sample_stereo[idx0] * (1.0 - frac) + sample_stereo[idx0 + 1] * frac

    # Clean release tail for gated long samples, or 4 ms tail fade for one-shots.
    if not is_oneshot:
        gate_n = min(out_len, max(1, int(round(eff_dur * sr))))
        if out_len > gate_n:
            rt = np.linspace(0.0, 1.0, out_len - gate_n, dtype=np.float32)
            fade = (np.exp(-rt * 4.5) * (1.0 - rt))[:, None]
            voice[gate_n:] *= fade
    else:
        tail_n = min(out_len // 4, max(1, int(round(0.004 * sr))))
        if tail_n > 1:
            fade = np.linspace(1.0, 0.0, tail_n, dtype=np.float32)[:, None]
            voice[-tail_n:] *= fade

    voice *= np.float32(vel_gain)
    return voice


# ---------------------------------------------------------------------------
# Piecewise Tempo Map (non-/4 binary clock scaling + ev 227 tempo automation)
# ---------------------------------------------------------------------------

class _TempoMap:
    """Piecewise-linear invertible tick <-> seconds map honoring FL clock law & ev 227 tempo automation."""

    __slots__ = (
        "base_tempo",
        "ticks_per_quarter",
        "ticks_per_bar",
        "ev234_ticks_per_beat",
        "clock_scale",
        "is_dynamic",
        "_knot_ticks",
        "_knot_secs",
        "_seg_spt",
        "_tail_spt",
        "_tail_bpm",
    )

    def __init__(
        self,
        *,
        base_tempo: float,
        ticks_per_quarter: float,
        ticks_per_bar: float,
        ev234_ticks_per_beat: float | None = None,
        knot_ticks: list[float] | None = None,
        knot_secs: list[float] | None = None,
        seg_spt: list[float] | None = None,
        tail_bpm: float | None = None,
    ) -> None:
        self.base_tempo = max(_MIN_TEMPO_BPM, min(_MAX_TEMPO_BPM, float(base_tempo)))
        self.ticks_per_quarter = max(1e-6, float(ticks_per_quarter))
        self.ticks_per_bar = max(1e-6, float(ticks_per_bar))
        self.ev234_ticks_per_beat = max(
            1e-6,
            float(ev234_ticks_per_beat) if ev234_ticks_per_beat is not None else self.ticks_per_quarter,
        )
        self.clock_scale = self.ticks_per_quarter / self.ev234_ticks_per_beat
        eff_tail_bpm = self.base_tempo if tail_bpm is None else max(_MIN_TEMPO_BPM, min(_MAX_TEMPO_BPM, float(tail_bpm)))
        self._tail_bpm = eff_tail_bpm
        self._tail_spt = 60.0 / (eff_tail_bpm * self.ticks_per_quarter)
        if knot_ticks and knot_secs and seg_spt and len(knot_ticks) >= 2:
            self.is_dynamic = True
            self._knot_ticks = knot_ticks
            self._knot_secs = knot_secs
            self._seg_spt = seg_spt
        else:
            self.is_dynamic = False
            self._knot_ticks = [0.0]
            self._knot_secs = [0.0]
            self._seg_spt = []

    @property
    def base_sec_per_tick(self) -> float:
        return 60.0 / (self.base_tempo * self.ticks_per_quarter)

    def tick_to_sec(self, tick: float) -> float:
        t = float(tick)
        if not self.is_dynamic:
            return t * self.base_sec_per_tick
        if t <= 0.0:
            return t * self.base_sec_per_tick
        last_t = self._knot_ticks[-1]
        if t >= last_t:
            return self._knot_secs[-1] + (t - last_t) * self._tail_spt
        idx = bisect.bisect_right(self._knot_ticks, t) - 1
        idx = max(0, min(idx, len(self._seg_spt) - 1))
        return self._knot_secs[idx] + (t - self._knot_ticks[idx]) * self._seg_spt[idx]

    def sec_to_tick(self, sec: float) -> float:
        s = float(sec)
        if not self.is_dynamic:
            return s / self.base_sec_per_tick
        if s <= 0.0:
            return s / self.base_sec_per_tick
        last_s = self._knot_secs[-1]
        if s >= last_s:
            return self._knot_ticks[-1] + (s - last_s) / self._tail_spt
        idx = bisect.bisect_right(self._knot_secs, s) - 1
        idx = max(0, min(idx, len(self._seg_spt) - 1))
        return self._knot_ticks[idx] + (s - self._knot_secs[idx]) / self._seg_spt[idx]

    def bar_to_sec(self, bar_1based: float) -> float:
        return self.tick_to_sec((float(bar_1based) - 1.0) * self.ticks_per_bar)

    def tempo_at_tick(self, tick: float) -> float:
        if not self.is_dynamic:
            return self.base_tempo
        t = float(tick)
        if t < 0.0:
            return self.base_tempo
        if t >= self._knot_ticks[-1]:
            return self._tail_bpm
        idx = bisect.bisect_right(self._knot_ticks, t) - 1
        idx = max(0, min(idx, len(self._seg_spt) - 1))
        return 60.0 / (self._seg_spt[idx] * self.ticks_per_quarter)


def _tempo_from_auto_value(val: float) -> float:
    """FL Studio exact tempo automation law (ev 227 item=0x4000, offset=0x0005): bpm = 10 + 512 * v."""
    v = max(0.0, min(1.0, float(val)))
    bpm = 10.0 + 512.0 * v
    return max(_MIN_TEMPO_BPM, min(_MAX_TEMPO_BPM, bpm))


def _eval_envelope_at_beat_fast(
    points: list[dict[str, Any]],
    pt_beats: list[float],
    beat: float,
) -> float:
    """Evaluate a decoded ``ev 234`` envelope using pre-extracted ``pt_beats`` and ``bisect``."""
    if not points:
        return 0.0
    if beat <= pt_beats[0]:
        return max(0.0, min(1.0, float(points[0]["value"])))
    if beat >= pt_beats[-1]:
        return max(0.0, min(1.0, float(points[-1]["value"])))
    hi = bisect.bisect_right(pt_beats, beat)
    if hi >= len(points):
        return max(0.0, min(1.0, float(points[-1]["value"])))
    lo = max(0, hi - 1)
    p0 = points[lo]
    p1 = points[hi]
    t0 = pt_beats[lo]
    t1 = pt_beats[hi]
    v0 = float(p0["value"])
    v1 = float(p1["value"])
    if t1 <= t0 + 1e-12:
        return max(0.0, min(1.0, v1))
    u = (beat - t0) / (t1 - t0)
    mode_code = int(p1.get("mode_code", 0))
    tension = float(p1.get("tension", 0.0))
    frac = _eval_curve_segment(u, mode_code, tension)
    val = v0 + (v1 - v0) * frac
    return max(0.0, min(1.0, val))


def _build_tempo_map(
    *,
    base_tempo: float,
    ticks_per_quarter: float,
    ticks_per_bar: float,
    channels: list[dict[str, Any]],
    placements: list[dict[str, Any]],
    automation_links: list[dict[str, Any]],
    max_tick: int,
    ev234_ticks_per_beat: float | None = None,
) -> _TempoMap:
    """Compile linked ``ev 227`` tempo automation clips into a bounded piecewise ``_TempoMap``."""
    tpb_ev234 = max(1e-6, float(ev234_ticks_per_beat if ev234_ticks_per_beat is not None else ticks_per_quarter))
    channels_by_idx = {int(ch["index"]): ch for ch in channels}
    clips_by_ch: dict[int, list[dict[str, Any]]] = {}
    for clip in placements:
        if clip.get("muted") or clip.get("track_muted"):
            continue
        if clip.get("clip_type") == "automation_clip" and "channel" in clip:
            clips_by_ch.setdefault(int(clip["channel"]), []).append(clip)

    tempo_segs: list[dict[str, Any]] = []
    for lk in automation_links:
        if lk.get("source_kind") != "automation_clip":
            continue
        is_tempo = lk.get("kind") == "tempo" or int(lk.get("param_id") or 0) == _TEMPO_PARAM_ID
        if not is_tempo:
            continue
        ch_idx = lk.get("channel_index")
        if ch_idx is None or int(ch_idx) not in channels_by_idx:
            continue
        env = channels_by_idx[int(ch_idx)].get("envelope")
        if not env or not env.get("points"):
            continue
        placed = clips_by_ch.get(int(ch_idx)) or []
        if not placed:
            continue
        pts = env["points"]
        pt_beats = [float(p["position_beats"]) for p in pts]
        has_osc = any(int(p.get("mode_code", 0)) in (3, 4, 5, 6) for p in pts)
        formula_fn = _compile_fl_formula(lk.get("formula"))
        for c in placed:
            st_tick = int(c["position_ticks"])
            ln_tick = int(c["length_ticks"])
            if ln_tick <= 0:
                continue
            tempo_segs.append({
                "start_tick": float(st_tick),
                "end_tick": float(st_tick + ln_tick),
                "start_offset_beats": float(c.get("start_offset_beats", 0.0)),
                "points": pts,
                "pt_beats": pt_beats,
                "has_osc": has_osc,
                "formula_fn": formula_fn,
            })

    if not tempo_segs:
        return _TempoMap(
            base_tempo=base_tempo,
            ticks_per_quarter=ticks_per_quarter,
            ticks_per_bar=ticks_per_bar,
            ev234_ticks_per_beat=tpb_ev234,
        )

    end_horizon = float(max_tick) if max_tick > 0 else max(s["end_tick"] for s in tempo_segs)
    if end_horizon <= 0.0:
        end_horizon = max(s["end_tick"] for s in tempo_segs)
    tempo_segs = [s for s in tempo_segs if s["start_tick"] < end_horizon]
    if not tempo_segs:
        return _TempoMap(
            base_tempo=base_tempo,
            ticks_per_quarter=ticks_per_quarter,
            ticks_per_bar=ticks_per_bar,
            ev234_ticks_per_beat=tpb_ev234,
        )

    tempo_segs.sort(key=lambda s: s["start_tick"])

    raw_knots: set[float] = {0.0, end_horizon}
    for seg in tempo_segs:
        s_st = seg["start_tick"]
        s_en = seg["end_tick"]
        if s_en <= 0.0:
            continue
        raw_knots.add(max(0.0, min(end_horizon, s_st)))
        raw_knots.add(max(0.0, min(end_horizon, s_en)))
        lo_bound = max(0.0, s_st)
        hi_bound = min(end_horizon, s_en)
        off_b = seg["start_offset_beats"]
        for pb in seg["pt_beats"]:
            pt_tick = s_st + (pb - off_b) * tpb_ev234
            if lo_bound < pt_tick < hi_bound:
                raw_knots.add(pt_tick)

    base_knots = sorted(k for k in raw_knots if 0.0 <= k <= end_horizon)
    downsampled = len(base_knots) > _MAX_TEMPO_KNOTS
    if downsampled:
        step = (len(base_knots) - 1) / float(_MAX_TEMPO_KNOTS - 1)
        base_knots = [base_knots[int(round(i * step))] for i in range(_MAX_TEMPO_KNOTS)]
        base_knots[0] = 0.0
        base_knots[-1] = end_horizon

    n_segs = len(tempo_segs)
    seg_cursor = 0
    active_max_idx: list[tuple[int, float, int]] = []  # (-idx, end_tick, idx)
    active_min_end: list[tuple[float, int]] = []       # (end_tick, idx)
    last_ended_end: float | None = None
    last_ended_idx: int | None = None

    def _advance_sweep(tk: float) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        nonlocal seg_cursor, last_ended_end, last_ended_idx
        while seg_cursor < n_segs and tempo_segs[seg_cursor]["start_tick"] <= tk:
            seg_en = tempo_segs[seg_cursor]["end_tick"]
            heapq.heappush(active_max_idx, (-seg_cursor, seg_en, seg_cursor))
            heapq.heappush(active_min_end, (seg_en, seg_cursor))
            seg_cursor += 1
        while active_min_end and active_min_end[0][0] <= tk:
            end_t, s_idx = heapq.heappop(active_min_end)
            if last_ended_end is None or end_t >= last_ended_end:
                last_ended_end = end_t
                last_ended_idx = s_idx
        while active_max_idx and active_max_idx[0][1] <= tk:
            heapq.heappop(active_max_idx)
        act = tempo_segs[active_max_idx[0][2]] if active_max_idx else None
        ended = tempo_segs[last_ended_idx] if (act is None and last_ended_idx is not None) else None
        return act, ended

    def _eval_seg_bpm(seg: dict[str, Any], tk: float) -> float:
        local_beat = (tk - seg["start_tick"]) / tpb_ev234 + seg["start_offset_beats"]
        v = _eval_envelope_at_beat_fast(seg["points"], seg["pt_beats"], local_beat)
        fn = seg["formula_fn"]
        if fn is not None:
            v = fn(v)
        return _tempo_from_auto_value(v)

    n_intervals = len(base_knots) - 1
    max_segments = _MAX_TEMPO_KNOTS - 1
    knot_ticks: list[float] = [0.0]
    knot_secs: list[float] = [0.0]
    seg_spt: list[float] = []
    cur_sec = 0.0

    for ii in range(n_intervals):
        k0 = base_knots[ii]
        k1 = base_knots[ii + 1]
        span = k1 - k0
        if span <= 1e-9:
            continue
        rem_intervals = n_intervals - ii
        rem_budget = max_segments - len(seg_spt)
        if rem_budget <= 0:
            break
        max_sub = 1 if downsampled else min(64, max(1, rem_budget // max(1, rem_intervals)))
        mid = 0.5 * (k0 + k1)
        act_seg, ended_seg = _advance_sweep(mid if max_sub == 1 else k0)
        if act_seg is None:
            bpm_const = _eval_seg_bpm(ended_seg, ended_seg["end_tick"]) if ended_seg is not None else base_tempo
            spt = 60.0 / (bpm_const * ticks_per_quarter)
            cur_sec += span * spt
            knot_ticks.append(k1)
            knot_secs.append(cur_sec)
            seg_spt.append(spt)
            continue
        if max_sub <= 1:
            b_mid = _eval_seg_bpm(act_seg, mid)
            spt = 60.0 / (b_mid * ticks_per_quarter)
            cur_sec += span * spt
            knot_ticks.append(k1)
            knot_secs.append(cur_sec)
            seg_spt.append(spt)
            continue
        eps = min(1e-5, span * 1e-4)
        b_lo = _eval_seg_bpm(act_seg, k0 + eps)
        b_mid = _eval_seg_bpm(act_seg, mid)
        b_hi = _eval_seg_bpm(act_seg, k1 - eps)
        if (
            not act_seg["has_osc"]
            and abs(b_lo - b_hi) < 1e-6
            and abs(b_lo - b_mid) < 1e-6
        ):
            spt = 60.0 / (b_mid * ticks_per_quarter)
            cur_sec += span * spt
            knot_ticks.append(k1)
            knot_secs.append(cur_sec)
            seg_spt.append(spt)
        else:
            want_sub = max(8, min(64, int(math.ceil(span / max(1.0, ticks_per_quarter / 16.0)))))
            n_sub = min(max_sub, want_sub)
            sub_span = span / float(n_sub)
            for si in range(n_sub):
                u0 = k0 + si * sub_span
                u1 = k1 if si == n_sub - 1 else (k0 + (si + 1) * sub_span)
                b_s = _eval_seg_bpm(act_seg, 0.5 * (u0 + u1))
                spt = 60.0 / (b_s * ticks_per_quarter)
                cur_sec += (u1 - u0) * spt
                knot_ticks.append(u1)
                knot_secs.append(cur_sec)
                seg_spt.append(spt)

    act_tail, ended_tail = _advance_sweep(end_horizon + 1e-4)
    if act_tail is not None:
        tail_bpm = _eval_seg_bpm(act_tail, end_horizon + 1e-4)
    elif ended_tail is not None:
        tail_bpm = _eval_seg_bpm(ended_tail, ended_tail["end_tick"])
    else:
        tail_bpm = base_tempo
    return _TempoMap(
        base_tempo=base_tempo,
        ticks_per_quarter=ticks_per_quarter,
        ticks_per_bar=ticks_per_bar,
        ev234_ticks_per_beat=tpb_ev234,
        knot_ticks=knot_ticks,
        knot_secs=knot_secs,
        seg_spt=seg_spt,
        tail_bpm=tail_bpm,
    )


# ---------------------------------------------------------------------------
# Automation lane compilation & evaluation
# ---------------------------------------------------------------------------

def _build_automation_lanes(
    graph: dict[str, Any],
    sec_per_tick: float,
    *,
    tempo_map: _TempoMap | None = None,
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """Group placed automation clips by target key ``(kind, track, channel, slot, dst, param)``."""
    channels_by_idx = {ch["index"]: ch for ch in graph["channels"]}
    ppq_val = max(1e-6, float(graph.get("ppq") or (tempo_map.ev234_ticks_per_beat if tempo_map else 96.0)))
    tpq_val = max(1e-6, float(graph.get("ticks_per_quarter") or (tempo_map.ticks_per_quarter if tempo_map else ppq_val)))
    clock_scale = tpq_val / ppq_val
    clips_by_ch: dict[int, list[dict[str, Any]]] = {}
    for clip in graph["placements"]:
        if clip.get("muted") or clip.get("track_muted"):
            continue
        if clip.get("clip_type") == "automation_clip" and "channel" in clip:
            clips_by_ch.setdefault(int(clip["channel"]), []).append(clip)

    lanes: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for lk in graph.get("automation_links") or ():
        if lk.get("source_kind") != "automation_clip":
            continue
        ch_idx = lk.get("channel_index")
        if ch_idx is None or ch_idx not in channels_by_idx:
            continue
        env = channels_by_idx[ch_idx].get("envelope")
        if not env or not env.get("points"):
            continue
        placed = clips_by_ch.get(ch_idx) or []
        if not placed:
            continue
        kind = str(lk.get("kind") or "unknown")
        key = (
            kind,
            lk.get("track"),
            lk.get("channel"),
            lk.get("slot"),
            lk.get("dst"),
            lk.get("param"),
        )
        formula_fn = _compile_fl_formula(lk.get("formula"))
        ch_name = str(channels_by_idx[ch_idx].get("name") or "")
        for c in placed:
            pos_t = int(c["position_ticks"])
            len_t = int(c["length_ticks"])
            if tempo_map is not None:
                start_sec = tempo_map.tick_to_sec(pos_t)
                end_sec = max(start_sec + 1e-6, tempo_map.tick_to_sec(pos_t + len_t))
            else:
                start_sec = float(pos_t) * sec_per_tick
                end_sec = start_sec + max(1e-6, float(len_t) * sec_per_tick)
            lanes.setdefault(key, []).append({
                "start_sec": start_sec,
                "end_sec": end_sec,
                "start_tick": float(pos_t),
                "end_tick": float(pos_t + len_t),
                "start_offset_beats": float(c.get("start_offset_beats", 0.0)),
                "ev234_ticks_per_beat": ppq_val,
                "clock_scale": clock_scale,
                "points": env["points"],
                "formula_fn": formula_fn,
                "channel_name": ch_name,
            })

    for segs in lanes.values():
        segs.sort(key=lambda s: s["start_sec"])
    return lanes


def _eval_lane_at_time(
    segments: list[dict[str, Any]],
    default_val: float,
    t: float,
    tempo: float,
    *,
    tempo_map: _TempoMap | None = None,
) -> float:
    """Evaluate an automation target lane at a single absolute song timestamp ``t`` (seconds)."""
    use_tmap = tempo_map is not None and tempo_map.is_dynamic
    bps = tempo / 60.0
    active_seg: dict[str, Any] | None = None
    last_ended: dict[str, Any] | None = None
    for seg in segments:
        if seg["start_sec"] > t:
            break
        if t < seg["end_sec"]:
            active_seg = seg
        else:
            last_ended = seg
    if active_seg is not None:
        if use_tmap and "start_tick" in active_seg:
            assert tempo_map is not None
            tpb_ev234 = float(active_seg.get("ev234_ticks_per_beat") or tempo_map.ev234_ticks_per_beat)
            local_beat = (
                (tempo_map.sec_to_tick(t) - active_seg["start_tick"]) / tpb_ev234
                + active_seg["start_offset_beats"]
            )
        else:
            c_scale = float(active_seg.get("clock_scale") or (tempo_map.clock_scale if tempo_map is not None else 1.0))
            local_beat = (t - active_seg["start_sec"]) * bps * c_scale + active_seg["start_offset_beats"]
        v = _eval_envelope_at_beat(active_seg["points"], local_beat)
        return active_seg["formula_fn"](v) if active_seg["formula_fn"] is not None else v
    if last_ended is not None:
        if use_tmap and "start_tick" in last_ended:
            assert tempo_map is not None
            tpb_ev234 = float(last_ended.get("ev234_ticks_per_beat") or tempo_map.ev234_ticks_per_beat)
            end_beat = (
                (last_ended["end_tick"] - last_ended["start_tick"]) / tpb_ev234
                + last_ended["start_offset_beats"]
            )
        else:
            c_scale = float(last_ended.get("clock_scale") or (tempo_map.clock_scale if tempo_map is not None else 1.0))
            end_beat = (last_ended["end_sec"] - last_ended["start_sec"]) * bps * c_scale + last_ended["start_offset_beats"]
        v = _eval_envelope_at_beat(last_ended["points"], end_beat)
        return last_ended["formula_fn"](v) if last_ended["formula_fn"] is not None else v
    return float(default_val)


def _eval_lane_blocks(
    segments: list[dict[str, Any]],
    default_val: float,
    win_start_sec: float,
    n_samples: int,
    sr: int,
    tempo: float,
    block_size: int = _AUTO_BLOCK_SIZE,
    *,
    tempo_map: _TempoMap | None = None,
) -> Any:
    """Evaluate an automation target lane at block boundaries (returning ``n_blocks + 1`` values)."""
    import numpy as np

    n_blocks = max(1, (n_samples + block_size - 1) // block_size)
    times = win_start_sec + (np.arange(n_blocks + 1, dtype=np.float64) * block_size) / float(sr)
    vals = np.full(n_blocks + 1, float(default_val), dtype=np.float64)
    if not segments:
        return vals
    use_tmap = tempo_map is not None and tempo_map.is_dynamic
    bps = tempo / 60.0
    n_seg = len(segments)
    cursor = 0
    active: list[dict[str, Any]] = []
    last_ended: dict[str, Any] | None = None

    for bi, t in enumerate(times):
        while cursor < n_seg and segments[cursor]["start_sec"] <= t:
            active.append(segments[cursor])
            cursor += 1
        if active:
            still_active: list[dict[str, Any]] = []
            for seg in active:
                if t < seg["end_sec"]:
                    still_active.append(seg)
                else:
                    if last_ended is None or seg["end_sec"] >= last_ended["end_sec"]:
                        last_ended = seg
            active = still_active
        if active:
            chosen = active[-1]  # later-starting clip wins on overlap (matching FL Studio)
            if use_tmap and "start_tick" in chosen:
                assert tempo_map is not None
                tpb_ev234 = float(chosen.get("ev234_ticks_per_beat") or tempo_map.ev234_ticks_per_beat)
                local_beat = (
                    (tempo_map.sec_to_tick(float(t)) - chosen["start_tick"]) / tpb_ev234
                    + chosen["start_offset_beats"]
                )
            else:
                c_scale = float(chosen.get("clock_scale") or (tempo_map.clock_scale if tempo_map is not None else 1.0))
                local_beat = (t - chosen["start_sec"]) * bps * c_scale + chosen["start_offset_beats"]
            v = _eval_envelope_at_beat(chosen["points"], local_beat)
            if chosen["formula_fn"] is not None:
                v = chosen["formula_fn"](v)
            vals[bi] = v
        elif last_ended is not None:
            if use_tmap and "start_tick" in last_ended:
                assert tempo_map is not None
                tpb_ev234 = float(last_ended.get("ev234_ticks_per_beat") or tempo_map.ev234_ticks_per_beat)
                end_beat = (
                    (last_ended["end_tick"] - last_ended["start_tick"]) / tpb_ev234
                    + last_ended["start_offset_beats"]
                )
            else:
                c_scale = float(last_ended.get("clock_scale") or (tempo_map.clock_scale if tempo_map is not None else 1.0))
                end_beat = (last_ended["end_sec"] - last_ended["start_sec"]) * bps * c_scale + last_ended["start_offset_beats"]
            v = _eval_envelope_at_beat(last_ended["points"], end_beat)
            if last_ended["formula_fn"] is not None:
                v = last_ended["formula_fn"](v)
            vals[bi] = v
    return vals


def _expand_blocks_to_samples(block_vals: Any, n_samples: int, block_size: int = _AUTO_BLOCK_SIZE) -> Any:
    """Linearly interpolate ``(n_blocks + 1,)`` control points to ``(n_samples,)`` float32."""
    import numpy as np

    if n_samples <= 0:
        return np.empty(0, dtype=np.float32)
    knots = np.arange(len(block_vals), dtype=np.float64) * float(block_size)
    idx = np.arange(n_samples, dtype=np.float64)
    return np.interp(idx, knots, block_vals).astype(np.float32)


def _apply_pan_automation(stereo: Any, pan_curve: Any) -> Any:
    """Apply per-sample ``pan_curve`` (``-1..1``) with constant-power stereo balance."""
    import numpy as np

    theta = (np.clip(pan_curve, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    scale = np.float32(math.sqrt(2.0))
    stereo[:, 0] *= np.cos(theta).astype(np.float32) * scale
    stereo[:, 1] *= np.sin(theta).astype(np.float32) * scale
    return stereo


# ---------------------------------------------------------------------------
# Cycle-safe topological sort for mixer bus routing
# ---------------------------------------------------------------------------

def _topological_mixer_order(
    active_tracks: set[int],
    edges: dict[int, list[tuple[int, float | None, bool]]],
    warnings_out: list[str],
) -> list[int]:
    """Order mixer tracks leaf-to-bus (minimizing peak live bus buffers; Master 0 last)."""
    nodes = set(active_tracks) | {0}
    in_deg: dict[int, int] = {t: 0 for t in nodes}
    adj: dict[int, list[int]] = {t: [] for t in nodes}
    for src, dsts in edges.items():
        if src not in nodes or src == 0:
            continue
        for dst, _lvl, is_sc in dsts:
            if is_sc or dst == src or dst not in nodes:
                continue
            adj[src].append(dst)
            in_deg[dst] += 1

    # Prefer ready tracks whose parent bus already has incoming audio or fewest remaining inputs,
    # so sub-bus subtrees finish & free their buffers before opening another sub-bus.
    ready: set[int] = {t for t in nodes if in_deg[t] == 0 and t != 0}
    opened_buses: set[int] = {0}
    order: list[int] = []
    while ready:
        # Score ready tracks: prioritize tracks feeding only Master (0) or already-opened buses
        # with fewest remaining dependencies so buses retire as quickly as possible.
        def _priority(t: int) -> tuple[int, int, int]:
            non_master_dsts = [d for d in adj[t] if d != 0]
            if not non_master_dsts:
                return (0, 0, t)
            already_open = all(d in opened_buses for d in non_master_dsts)
            min_rem = min(in_deg[d] for d in non_master_dsts)
            return (0 if already_open else 1, min_rem, t)

        u = min(ready, key=_priority)
        ready.remove(u)
        order.append(u)
        for v in sorted(adj[u]):
            opened_buses.add(v)
            in_deg[v] -= 1
            if in_deg[v] == 0 and v != 0:
                ready.add(v)

    remaining = sorted(t for t in nodes if t != 0 and t not in order)
    if remaining:
        warnings_out.append(f"mixer_routing_cycle_detected: broke cycle across tracks {remaining}")
        order.extend(remaining)
    order.append(0)
    return order


# ---------------------------------------------------------------------------
# Sample-rate-invariant EQ, WAV writing & 4x true-peak master safety limiter
# ---------------------------------------------------------------------------

def _high_shelf_biquad_stereo(
    stereo: Any,
    sr: int,
    *,
    fc: float = 4000.0,
    gain_db: float = 3.0,
    q: float = 0.707,
) -> Any:
    """Apply a sample-rate-invariant RBJ bilinear high-shelf biquad to ``(N, 2)`` audio."""
    import numpy as np

    if stereo.shape[0] < 4:
        return stereo
    eff_fc = max(20.0, min(float(fc), 0.44 * float(sr)))
    a_amp = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * math.pi * eff_fc / float(sr)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.1, float(q)))
    two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha

    b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
    b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
    a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    b = [b0 / a0, b1 / a0, b2 / a0]
    a = [1.0, a1 / a0, a2 / a0]

    try:
        from scipy.signal import lfilter

        return lfilter(b, a, stereo, axis=0)
    except ImportError:
        b0n, b1n, b2n = b
        a1n, a2n = a[1], a[2]
        out = np.empty_like(stereo, dtype=np.float64)
        z1 = np.zeros(stereo.shape[1], dtype=np.float64)
        z2 = np.zeros(stereo.shape[1], dtype=np.float64)
        for i in range(stereo.shape[0]):
            xi = stereo[i]
            yi = b0n * xi + z1
            z1 = b1n * xi - a1n * yi + z2
            z2 = b2n * xi - a2n * yi
            out[i] = yi
        return out


def _oversampled_4x_peak_per_sample(stereo: Any, *, threshold: float = 0.0) -> Any:
    """Compute per-sample 4x oversampled true-peak envelope for ``(N, 2)`` stereo audio.

    When ``threshold > 0``, only spans containing samples exceeding ``threshold`` (with
    64-sample FIR halo context on each side) are oversampled via ``resample_poly``, keeping
    normal mixes fast while preserving exact 4x true-peak accuracy on every loud transient.
    """
    import numpy as np

    n = int(stereo.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    sample_peak = np.max(np.abs(stereo.astype(np.float64)), axis=1)
    if n < 8:
        return sample_peak

    def _run_4x(seg: Any) -> Any:
        sn = int(seg.shape[0])
        try:
            from scipy.signal import resample_poly

            up = resample_poly(seg.astype(np.float32, copy=False), 4, 1, axis=0)
            usable = min(sn * 4, int(up.shape[0]))
            full_n = usable // 4
            p4 = np.max(np.abs(up[: full_n * 4].reshape(full_n, 4, 2)), axis=(1, 2)).astype(np.float64)
            if full_n < sn:
                p4 = np.pad(p4, (0, sn - full_n), mode="edge")
            return p4
        except ImportError:
            # Pure-NumPy 4x Catmull-Rom cubic polyphase interpolation fallback.
            x = np.pad(seg.astype(np.float64), ((1, 2), (0, 0)), mode="edge")
            p0, p1, p2, p3 = x[:-3], x[1:-2], x[2:-1], x[3:]
            peak = np.max(np.abs(p1), axis=1)
            for t in (0.25, 0.5, 0.75):
                t2 = t * t
                t3 = t2 * t
                interp = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                peak = np.maximum(peak, np.max(np.abs(interp), axis=1))
            return peak

    if threshold > 0.0 and n > 8192:
        blk = 1024
        n_blk = (n + blk - 1) // blk
        pad_n = n_blk * blk - n
        sp_pad = np.pad(sample_peak, (0, pad_n), mode="constant") if pad_n else sample_peak
        blk_max = np.max(sp_pad.reshape(n_blk, blk), axis=1)
        active = np.flatnonzero(blk_max > threshold)
        if active.size == 0:
            return sample_peak
        if active.size * 2 < n_blk:
            halo = 64
            out_peak = sample_peak.copy()
            # Coalesce nearby active blocks into contiguous spans with FIR context halo.
            spans: list[tuple[int, int]] = []
            for bi in active:
                s = max(0, int(bi) * blk - halo)
                e = min(n, (int(bi) + 1) * blk + halo)
                if spans and s <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], e))
                else:
                    spans.append((s, e))
            for s, e in spans:
                seg_p4 = _run_4x(stereo[s:e])
                out_peak[s:e] = np.maximum(out_peak[s:e], seg_p4)
            return out_peak

    return np.maximum(sample_peak, _run_4x(stereo))


def _smooth_lookahead_gain(g_raw: Any, win: int) -> Any:
    """Compute a smooth lookahead gain-reduction curve that never exceeds ``g_raw``."""
    import numpy as np

    n = len(g_raw)
    if n <= 2:
        return g_raw
    w = max(3, min(int(win) | 1, n if (n & 1) else (n - 1)))
    half = w // 2
    try:
        from scipy.ndimage import minimum_filter1d

        g_min = minimum_filter1d(g_raw, size=w, mode="nearest")
    except ImportError:
        padded = np.pad(g_raw, (half, half), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, w)
        g_min = np.min(windows, axis=1)
    kernel = np.hanning(w + 2)[1:-1]
    kernel /= float(np.sum(kernel))
    padded_m = np.pad(g_min, (half, half), mode="edge")
    g_smooth = np.convolve(padded_m, kernel, mode="valid")[:n]
    return np.minimum(g_smooth, g_raw)


def _soft_clip_master(
    stereo: Any,
    ceiling_dbfs: float = _SOFT_CLIP_CEILING_DBFS,
    *,
    sr: int = 44100,
) -> Any:
    """4x oversampled true-peak safe soft-clip + lookahead limiter strictly ``<= ceiling_dbfs``."""
    import numpy as np

    if stereo.size == 0:
        return stereo
    ceiling = float(10.0 ** (float(ceiling_dbfs) / 20.0))
    # Leave ~0.06 dB headroom below ceiling so 16-bit PCM quantization & block-edge resampling stay <= ceiling_dbfs.
    target_tp = ceiling * 0.993
    knee = 0.85 * target_tp
    span = max(target_tp - knee, 1e-6)

    out = stereo.astype(np.float32, copy=False)
    ax = np.abs(out)
    max_abs = float(np.max(ax))
    if max_abs > knee:
        out = out.copy()
        over = ax > knee
        mag = ax[over].astype(np.float64)
        shaped = knee + span * np.tanh((mag - knee) / span)
        out[over] = (np.sign(out[over]) * shaped).astype(np.float32)
        max_abs = float(np.max(np.abs(out)))

    # Skip 4x oversampling when peak is safely below any possible inter-sample overshoot.
    oversample_thresh = 0.70 * target_tp
    if max_abs <= oversample_thresh:
        return out

    p4 = _oversampled_4x_peak_per_sample(out, threshold=oversample_thresh)
    tp_max = float(np.max(p4)) if p4.size else 0.0
    if tp_max > target_tp:
        g_raw = np.minimum(1.0, target_tp / np.maximum(p4, 1e-9))
        win = max(7, min(65, int(round(0.0015 * max(8000, int(sr)))) | 1))
        g_env = _smooth_lookahead_gain(g_raw, win).astype(np.float32)
        out = (out * g_env[:, None]).astype(np.float32)
        # Verification pass guarantees strict true-peak compliance on extreme transients.
        p4_after = _oversampled_4x_peak_per_sample(out, threshold=oversample_thresh)
        tp_after = float(np.max(p4_after)) if p4_after.size else 0.0
        if tp_after > target_tp:
            out = (out * np.float32(target_tp / tp_after)).astype(np.float32)

    return np.clip(out, -target_tp, target_tp).astype(np.float32)


def _chunked_sum_sq(stereo: Any, *, step: int = 65536) -> float:
    """Compute exact float64 sum of squared samples without allocating a full-length float64 copy."""
    import numpy as np

    n = int(stereo.shape[0])
    total = 0.0
    for pos in range(0, n, step):
        seg = stereo[pos : pos + step].astype(np.float64)
        total += float(np.sum(seg * seg))
    return total


def _chunked_stereo_corr_accum(stereo: Any, *, step: int = 65536) -> tuple[float, float, float]:
    """Accumulate ``(dot(L, L), dot(R, R), dot(L, R))`` in float64 using bounded scratch memory."""
    import numpy as np

    n = int(stereo.shape[0])
    ll = 0.0
    rr = 0.0
    lr = 0.0
    for pos in range(0, n, step):
        seg = np.nan_to_num(stereo[pos : pos + step].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        _flush_subnormals(seg)
        left = seg[:, 0]
        right = seg[:, 1]
        ll += float(np.dot(left, left))
        rr += float(np.dot(right, right))
        lr += float(np.dot(left, right))
    return ll, rr, lr


def _write_stereo_wav_frames(wf: wave.Wave_write, stereo: Any, *, step: int = 65536) -> None:
    """Write ``(N, 2)`` float stereo frames as 16-bit PCM into an open ``wave.Wave_write`` in bounded blocks."""
    import numpy as np

    n = int(stereo.shape[0])
    for pos in range(0, n, step):
        seg = stereo[pos : pos + step]
        clipped = np.clip(np.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
        interleaved = np.round(clipped * 32767.0).astype("<i2")
        wf.writeframes(interleaved.tobytes())


def _write_stereo_wav_atomic(path: Path, stereo: Any, sr: int, *, overwrite: bool = True) -> None:
    """Write ``(N, 2)`` float array as 16-bit stereo PCM WAV atomically."""
    if not overwrite and path.exists():
        raise FileExistsError(f"output_path already exists: {path}; pass overwrite=True to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp.wav")
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(int(sr))
            _write_stereo_wav_frames(wf, stereo)
        if not overwrite and path.exists():
            raise FileExistsError(f"output_path already exists: {path}; pass overwrite=True to replace it")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _resolve_output_path(
    output_path: str | Path | None,
    flp_stem: str,
    *,
    overwrite: bool = False,
) -> Path:
    if output_path is None:
        safe_stem = (re.sub(r"[^A-Za-z0-9._-]+", "_", flp_stem).strip("_") or "preview")[:64]
        temp_dir = Path(tempfile.gettempdir()) / "flmcp_preview"
        raw_out = temp_dir / f"{safe_stem}_{uuid.uuid4().hex[:10]}.wav"
        guarded = path_guard.guard_path(raw_out, mode="write", purpose="preview WAV output", allow_missing=True)
        guarded.parent.mkdir(parents=True, exist_ok=True)
        return guarded
    guarded = path_guard.guard_path(output_path, mode="write", purpose="preview WAV output", allow_missing=True)
    if guarded.suffix.lower() != ".wav":
        raise ValueError(f"output_path must end in .wav, got {str(guarded)!r}")
    if guarded.exists() and guarded.is_dir():
        raise ValueError(f"output_path is a directory: {str(guarded)!r}")
    if guarded.exists() and not overwrite:
        raise FileExistsError(
            f"output_path already exists: {guarded}; pass overwrite=True to replace it"
        )
    return guarded


# ---------------------------------------------------------------------------
# Tier 2 optional pedalboard VST3/AU hosting
# ---------------------------------------------------------------------------

def _prepare_optional_pedalboard(
    *,
    use_pedalboard: bool,
    vst_plugins: list[str] | None,
    warnings_out: list[str],
) -> tuple[Any | None, str]:
    """Build a reusable Tier 2 ``pedalboard.Pedalboard`` instance once per render."""
    want_pb = bool(use_pedalboard) or bool(vst_plugins)
    if not want_pb:
        return None, "dsp"

    guarded_plugins: list[Path] = []
    for raw_plug in vst_plugins or ():
        gp = path_guard.guard_path(raw_plug, mode="read", purpose="VST plugin", allow_missing=False)
        guarded_plugins.append(gp)

    if not pedalboard_available():
        warnings_out.append(
            "pedalboard is not installed; falling back to built-in Tier 1 DSP engine. "
            "Install optional VST3/AU hosting with: pip install pedalboard"
        )
        return None, "dsp"

    try:
        import pedalboard
    except Exception as exc:
        warnings_out.append(f"pedalboard import failed ({exc}); falling back to built-in Tier 1 DSP engine.")
        return None, "dsp"

    chain: list[Any] = []
    for gp in guarded_plugins:
        try:
            chain.append(pedalboard.load_plugin(str(gp)))
        except Exception as exc:
            warnings_out.append(f"Could not load VST plugin {gp.name!r}: {exc}")

    if not chain:
        if guarded_plugins:
            return None, "dsp"
        limiter_cls = getattr(pedalboard, "Limiter", None)
        if limiter_cls is not None:
            chain.append(limiter_cls(threshold_db=_SOFT_CLIP_CEILING_DBFS))

    if not chain:
        return None, "dsp"

    try:
        return pedalboard.Pedalboard(chain), "pedalboard"
    except Exception as exc:
        warnings_out.append(f"pedalboard initialization failed ({exc}); falling back to Tier 1 DSP output.")
        return None, "dsp"


def _run_pedalboard_chunk(
    board: Any,
    stereo: Any,
    sr: int,
    *,
    streaming: bool = False,
) -> Any:
    """Process one ``(N, 2)`` float32 stereo chunk through a prepared ``pedalboard.Pedalboard``."""
    import numpy as np

    buf_2n = np.ascontiguousarray(stereo.T, dtype=np.float32)
    if streaming:
        try:
            processed = board(buf_2n, float(sr), reset=False)
        except TypeError:
            processed = board(buf_2n, float(sr))
    else:
        processed = board(buf_2n, float(sr))
    out = np.ascontiguousarray(processed.T, dtype=np.float32)
    if out.shape != stereo.shape:
        out = out[: stereo.shape[0], :2]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _apply_optional_pedalboard(
    stereo: Any,
    sr: int,
    *,
    use_pedalboard: bool,
    vst_plugins: list[str] | None,
    warnings_out: list[str],
) -> tuple[Any, str]:
    """Apply Tier 2 ``pedalboard`` VST3/AU chain when requested and available."""
    board, engine = _prepare_optional_pedalboard(
        use_pedalboard=use_pedalboard,
        vst_plugins=vst_plugins,
        warnings_out=warnings_out,
    )
    if board is None:
        return stereo, "dsp"
    try:
        return _run_pedalboard_chunk(board, stereo, sr, streaming=False), engine
    except Exception as exc:
        warnings_out.append(f"pedalboard processing failed ({exc}); falling back to Tier 1 DSP output.")
        return stereo, "dsp"


# ---------------------------------------------------------------------------
# Phase & loudness auditing
# ---------------------------------------------------------------------------

def _stereo_correlation(stereo: Any) -> float | None:
    import numpy as np

    if stereo.shape[0] < 32:
        return None
    left = np.nan_to_num(stereo[:, 0].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    right = np.nan_to_num(stereo[:, 1].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    _flush_subnormals(left)
    _flush_subnormals(right)
    el = float(np.dot(left, left))
    er = float(np.dot(right, right))
    if el <= 1e-12 or er <= 1e-12:
        return None
    return float(max(-1.0, min(1.0, float(np.dot(left, right)) / math.sqrt(el * er))))


def _measure_loudness_safe(wav_path: Path) -> dict[str, Any] | None:
    try:
        from . import loudness

        fn = getattr(loudness, "analyze_audio", None) or getattr(loudness, "measure", None)
        if not callable(fn):
            return None
        return fn(str(wav_path))
    except Exception as exc:
        log.debug("loudness measurement skipped for %s: %s", wav_path, exc)
        return None


# ---------------------------------------------------------------------------
# Main Public Render Entrypoint
# ---------------------------------------------------------------------------

def _compute_sidechain_envelope_blocks_stateful(
    stereo: Any,
    sr: int,
    block_size: int = _AUTO_BLOCK_SIZE,
    *,
    init_cur: float = 0.0,
) -> tuple[Any, float]:
    """Extract a smoothed block-rate amplitude envelope carrying 1-pole state across chunks."""
    import numpy as np

    n = stereo.shape[0]
    n_blocks = max(1, (n + block_size - 1) // block_size)
    mono = 0.5 * (np.abs(stereo[:, 0]) + np.abs(stereo[:, 1]))
    pad_len = n_blocks * block_size - n
    if pad_len > 0:
        mono = np.pad(mono, (0, pad_len), mode="constant")
    blk_peak = np.sqrt(np.mean(mono.reshape(n_blocks, block_size).astype(np.float64) ** 2, axis=1))
    blk_dt = block_size / float(sr)
    atk_a = math.exp(-blk_dt / 0.003)
    rel_a = math.exp(-blk_dt / 0.060)
    env = np.empty(n_blocks + 1, dtype=np.float64)
    cur = float(init_cur)
    env[0] = cur
    for i in range(n_blocks):
        x = float(blk_peak[i])
        coeff = atk_a if x > cur else rel_a
        cur = (1.0 - coeff) * x + coeff * cur
        env[i + 1] = cur
    return env, cur


def _compute_sidechain_envelope_blocks(
    stereo: Any,
    sr: int,
    block_size: int = _AUTO_BLOCK_SIZE,
) -> Any:
    """Extract a smoothed block-rate amplitude envelope for lightweight sidechain ducking."""
    env, _cur = _compute_sidechain_envelope_blocks_stateful(stereo, sr, block_size=block_size, init_cur=0.0)
    return env


def render_flp_preview(
    flp_path: str | Path,
    *,
    output_path: str | Path | None = None,
    overwrite: bool = False,
    sample_rate: int = 22050,
    max_seconds: float = 30.0,
    start_bar: float | None = None,
    end_bar: float | None = None,
    use_pedalboard: bool = False,
    vst_plugins: list[str] | None = None,
    run_critique: bool = False,
    include_track_stems: bool = False,
    fallback_pattern_mode: bool = True,
    emulate_sidechain: bool = True,
) -> dict[str, Any]:
    """Render any saved ``.flp`` to stereo 16-bit WAV offline and run automated audio audit.

    Runs completely headlessly while FL Studio stays open. Guards ``flp_path``,
    ``output_path``, ``vst_plugins``, and every resolved sample file via
    ``path_guard.guard_path``. Refuses to overwrite an existing file at
    ``output_path`` unless ``overwrite=True`` (always succeeds when
    ``output_path=None`` by writing to a fresh unique temporary file).
    """
    t_start = time.perf_counter()

    # Validate arguments up front.
    if not isinstance(overwrite, bool):
        raise ValueError(f"overwrite must be a bool, got {overwrite!r}")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise ValueError(f"sample_rate must be an integer, got {sample_rate!r}")
    if not _MIN_SAMPLE_RATE <= sample_rate <= _MAX_SAMPLE_RATE:
        raise ValueError(f"sample_rate must be in {_MIN_SAMPLE_RATE}..{_MAX_SAMPLE_RATE}, got {sample_rate}")
    if isinstance(max_seconds, bool) or not isinstance(max_seconds, (int, float)) or not math.isfinite(float(max_seconds)):
        raise ValueError(f"max_seconds must be a finite number, got {max_seconds!r}")
    max_sec = float(max_seconds)
    if not 0.0 < max_sec <= _MAX_RENDER_SECONDS:
        raise ValueError(f"max_seconds must be in (0, {_MAX_RENDER_SECONDS}], got {max_sec}")

    if start_bar is not None:
        if isinstance(start_bar, bool) or not isinstance(start_bar, (int, float)) or not math.isfinite(float(start_bar)):
            raise ValueError(f"start_bar must be a finite number >= 1.0, got {start_bar!r}")
        if float(start_bar) < 1.0:
            raise ValueError(f"start_bar must be >= 1.0 (1-based bars), got {start_bar}")
    if end_bar is not None:
        if isinstance(end_bar, bool) or not isinstance(end_bar, (int, float)) or not math.isfinite(float(end_bar)):
            raise ValueError(f"end_bar must be a finite number, got {end_bar!r}")
        eff_start = 1.0 if start_bar is None else float(start_bar)
        if float(end_bar) <= eff_start:
            raise ValueError(f"end_bar ({end_bar}) must be greater than start_bar ({eff_start})")

    # Validate all explicit VST plugin paths UP FRONT before creating output dirs, rendering, or writing stems.
    guarded_vst_plugins: list[str] | None = None
    if vst_plugins is not None:
        if isinstance(vst_plugins, (str, os.PathLike)) or not isinstance(vst_plugins, (list, tuple)):
            raise ValueError("vst_plugins must be a list of file path strings")
        guarded_vst_plugins = [
            str(path_guard.guard_path(raw_plug, mode="read", purpose="VST plugin", allow_missing=False))
            for raw_plug in vst_plugins
        ]

    # Parse & guard input FLP and output path.
    graph = inspect_flp_render_graph(flp_path, fallback_pattern_mode=fallback_pattern_mode)
    guarded_flp = Path(graph["flp_path"])
    out_wav = _resolve_output_path(output_path, guarded_flp.stem, overwrite=overwrite)
    warnings: list[str] = list(graph["warnings"])

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'FLP audio preview requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    ppq = int(graph["ppq"])
    tempo = float(graph["tempo"])
    beats_per_bar = float(graph["beats_per_bar"])
    ticks_per_quarter = float(graph.get("ticks_per_quarter") or ppq)
    ticks_per_bar = ticks_per_quarter * beats_per_bar
    if end_bar is not None:
        tempo_horizon_tick = max(1, int(math.ceil((float(end_bar) - 1.0) * ticks_per_bar)))
    else:
        tempo_horizon_tick = int(graph.get("song_length_ticks") or 0)
        if start_bar is not None:
            tempo_horizon_tick = max(
                tempo_horizon_tick,
                int(math.ceil((float(start_bar) - 1.0) * ticks_per_bar)),
            )
    tempo_map = _build_tempo_map(
        base_tempo=tempo,
        ticks_per_quarter=ticks_per_quarter,
        ticks_per_bar=ticks_per_bar,
        ev234_ticks_per_beat=float(ppq),
        channels=graph["channels"],
        placements=graph["placements"],
        automation_links=graph.get("automation_links") or [],
        max_tick=tempo_horizon_tick,
    )
    sec_per_tick = tempo_map.base_sec_per_tick

    win_start_sec = tempo_map.bar_to_sec(float(start_bar)) if start_bar is not None else 0.0
    if end_bar is not None:
        requested_end_sec = tempo_map.bar_to_sec(float(end_bar))
        win_end_sec = min(win_start_sec + max_sec, requested_end_sec)
    elif graph["song_duration_sec"] > 0.0:
        # Include short release tail beyond final clip end, capped by max_seconds.
        natural_end = float(graph["song_duration_sec"]) + 0.25
        win_end_sec = min(win_start_sec + max_sec, max(win_start_sec + 0.5, natural_end))
    else:
        win_end_sec = win_start_sec + min(1.0, max_sec)

    dur_sec = max(0.05, win_end_sec - win_start_sec)
    n_samples = max(64, int(round(dur_sec * sample_rate)))
    max_voice_samples = n_samples + sample_rate

    default_chunk_n = min(
        n_samples,
        max(_AUTO_BLOCK_SIZE, (int(round(_STREAM_CHUNK_SECONDS * sample_rate)) // _AUTO_BLOCK_SIZE) * _AUTO_BLOCK_SIZE),
    )
    buf_bytes_per_chunk = default_chunk_n * 2 * 4
    if buf_bytes_per_chunk > _MAX_MIXER_BUFFER_BYTES:
        raise ValueError(
            f"Requested render buffer ({buf_bytes_per_chunk // (1024 * 1024)} MiB per track) "
            f"exceeds mixer buffer memory limit ({_MAX_MIXER_BUFFER_BYTES // (1024 * 1024)} MiB). "
            "Lower sample_rate or max_seconds."
        )

    patterns_by_idx = {p["index"]: p for p in graph["patterns"]}
    project_dir = guarded_flp.parent

    # Compile automation lanes from ev 234 + ev 227/230 + playlist placements.
    auto_lanes = _build_automation_lanes(graph, sec_per_tick, tempo_map=tempo_map)
    automation_lanes_active = len(auto_lanes)

    # Expand pattern clips into per-channel note events (with attached FL slide notes).
    channel_notes: dict[int, list[dict[str, Any]]] = {}
    channel_audio_clips: dict[int, list[dict[str, Any]]] = {}
    triggered_channels: set[int] = set()
    total_expanded_notes = 0
    total_expanded_slides = 0
    total_expanded_audio_clips = 0
    notes_capped = False
    audio_clips_capped = False

    for clip in graph["placements"]:
        if clip.get("muted") or clip.get("track_muted"):
            continue
        ctype = clip.get("clip_type")
        c_pos = int(clip["position_ticks"])
        c_len = int(clip["length_ticks"])
        if c_len <= 0:
            continue
        c_end = c_pos + c_len

        if ctype == "pattern":
            if total_expanded_notes >= _MAX_EXPANDED_NOTES:
                notes_capped = True
                continue
            clip_start_s = tempo_map.tick_to_sec(c_pos)
            clip_end_s = tempo_map.tick_to_sec(c_end)
            # Skip pattern clips wholly outside the render window BEFORE scanning pattern notes.
            if clip_start_s >= win_end_sec or clip_end_s < (win_start_sec - 1.0):
                continue
            pat = patterns_by_idx.get(int(clip["pattern"]))
            if pat is None or not pat["notes"]:
                continue
            s_off = int(clip.get("start_offset_ticks", 0))
            normals: list[dict[str, Any]] = []
            slides_by_key: dict[tuple[int, int], list[dict[str, Any]]] = {}
            rem_note_budget = _MAX_EXPANDED_NOTES - total_expanded_notes

            for note in pat["notes"]:
                if note.get("muted"):
                    continue
                rel_pos = int(note["position_ticks"]) - s_off
                if rel_pos < 0 or rel_pos >= c_len:
                    continue
                abs_tick = c_pos + rel_pos
                raw_len = int(note["length_ticks"])
                eff_len = raw_len if raw_len == 0 else min(raw_len, c_end - abs_tick)
                tick_len = max(1, ppq // 4) if eff_len == 0 else eff_len
                start_s = tempo_map.tick_to_sec(abs_tick)
                end_s = tempo_map.tick_to_sec(abs_tick + tick_len)
                dur_s = max(1e-4, end_s - start_s)
                if start_s >= win_end_sec or (start_s + dur_s + 0.5) < win_start_sec:
                    continue
                ch_i = int(note["channel"])
                color = int(note.get("color", 0))
                fine_cents = (int(note.get("fine_pitch", 120)) - 120) * 10.0
                midi_f = _clamp_midi(float(note["midi"]) + fine_cents / 100.0)

                if note.get("slide"):
                    if total_expanded_slides < _MAX_EXPANDED_NOTES:
                        slides_by_key.setdefault((ch_i, color), []).append({
                            "start_sec": start_s,
                            "duration_sec": max(0.005, min(dur_s, max_sec + 1.0)),
                            "target_midi": midi_f,
                        })
                        total_expanded_slides += 1
                else:
                    if len(normals) >= rem_note_budget:
                        notes_capped = True
                        break
                    normals.append({
                        "channel": ch_i,
                        "color": color,
                        "start_sec": start_s,
                        "duration_sec": dur_s,
                        "length_ticks": raw_len,
                        "midi": midi_f,
                        "velocity": float(note.get("velocity", 0.78)),
                        "pan": float(note.get("pan", 0.0)),
                        "release": int(note.get("release", 64)),
                        "mod_x": int(note.get("mod_x", 128)),
                    })

            for sl_list in slides_by_key.values():
                sl_list.sort(key=lambda x: x["start_sec"])

            for ev in normals:
                note_end = ev["start_sec"] + ev["duration_sec"]
                matching_slides = [
                    sl
                    for sl in slides_by_key.get((ev["channel"], ev["color"]), ())
                    if ev["start_sec"] <= sl["start_sec"] < note_end
                ]
                ev["slides"] = matching_slides
                channel_notes.setdefault(ev["channel"], []).append(ev)
                triggered_channels.add(ev["channel"])
                total_expanded_notes += 1

        elif ctype == "audio_clip":
            ch_i = int(clip["channel"])
            start_s = tempo_map.tick_to_sec(c_pos)
            end_s = tempo_map.tick_to_sec(c_end)
            dur_s = max(0.0, end_s - start_s)
            if start_s >= win_end_sec or (start_s + dur_s) <= win_start_sec:
                continue
            if total_expanded_audio_clips >= _MAX_EXPANDED_AUDIO_CLIPS:
                audio_clips_capped = True
                continue
            raw_off = float(clip.get("start_offset_raw", 0.0))
            start_off_sec = float(clip["start_offset_sec"]) if "start_offset_sec" in clip else (raw_off / 1000.0)
            channel_audio_clips.setdefault(ch_i, []).append({
                "start_sec": start_s,
                "duration_sec": dur_s,
                "start_offset_sec": max(0.0, start_off_sec) if math.isfinite(start_off_sec) else 0.0,
            })
            triggered_channels.add(ch_i)
            total_expanded_audio_clips += 1

    if notes_capped:
        warnings.append(
            f"Expanded note limit ({_MAX_EXPANDED_NOTES}) reached; remaining notes were truncated."
        )
    if audio_clips_capped:
        warnings.append(
            f"Expanded audio clip limit ({_MAX_EXPANDED_AUDIO_CLIPS}) reached; remaining audio clips were truncated."
        )

    # Audit every sample path safely, and decode/cache audio only for channels triggered in this window.
    sample_cache: dict[Path, Any] = {}
    sample_cache_bytes = 0
    sample_cache_warned = False
    wavpack_hint_warned = False
    max_sample_sec = max_sec + 5.0
    channel_samples: dict[int, Any] = {}
    missing_samples: list[str] = []
    missing_sample_channels: set[int] = set()
    blocked_by_sandbox: list[dict[str, Any]] = []

    for ch in graph["channels"]:
        raw_sp = ch.get("sample_path")
        if not raw_sp:
            continue
        before_blocked = len(blocked_by_sandbox)
        resolved_sp = _resolve_sample_path_safe(
            raw_sp,
            project_dir,
            warnings,
            blocked_out=blocked_by_sandbox,
            channel_name=ch.get("name"),
        )
        if resolved_sp is None:
            missing_samples.append(raw_sp)
            missing_sample_channels.add(ch["index"])
            if len(blocked_by_sandbox) == before_blocked:
                warnings.append(f"Missing sample for channel '{ch['name']}': {raw_sp}")
            continue
        if ch["index"] not in triggered_channels or not ch.get("enabled", True):
            continue
        if resolved_sp not in sample_cache:
            if sample_cache_bytes >= _MAX_SAMPLE_CACHE_BYTES:
                if not sample_cache_warned:
                    warnings.append(
                        f"Decoded sample cache limit ({_MAX_SAMPLE_CACHE_BYTES // (1024 * 1024)} MiB) reached; "
                        "skipping additional samples."
                    )
                    sample_cache_warned = True
                missing_samples.append(raw_sp)
                missing_sample_channels.add(ch["index"])
                continue
            try:
                stereo_samp, _orig_sr = _load_stereo_sample(
                    resolved_sp, sample_rate, max_sample_sec=max_sample_sec
                )
            except _WavPackUnavailableError as exc:
                missing_samples.append(raw_sp)
                missing_sample_channels.add(ch["index"])
                if not wavpack_hint_warned:
                    warnings.append(str(exc))
                    wavpack_hint_warned = True
                continue
            except Exception as exc:
                missing_samples.append(raw_sp)
                missing_sample_channels.add(ch["index"])
                warnings.append(f"Failed to decode sample for channel '{ch['name']}' ({raw_sp}): {exc}")
                continue
            samp_bytes = int(stereo_samp.nbytes)
            if sample_cache_bytes + samp_bytes > _MAX_SAMPLE_CACHE_BYTES:
                if not sample_cache_warned:
                    warnings.append(
                        f"Decoded sample cache limit ({_MAX_SAMPLE_CACHE_BYTES // (1024 * 1024)} MiB) reached; "
                        f"skipping sample for channel '{ch['name']}'."
                    )
                    sample_cache_warned = True
                missing_samples.append(raw_sp)
                missing_sample_channels.add(ch["index"])
                continue
            sample_cache[resolved_sp] = stereo_samp
            sample_cache_bytes += samp_bytes
        channel_samples[ch["index"]] = sample_cache[resolved_sp]

    # Build Cut/Cut-By choke trigger timelines across active channels (FL ev 132).
    cut_triggers_by_group: dict[int, list[float]] = {}
    for ch in graph["channels"]:
        if not ch.get("enabled", True):
            continue
        cg = int(ch.get("cut_group") or 0)
        if cg > 0:
            ch_n = channel_notes.get(int(ch["index"])) or []
            if ch_n:
                cut_triggers_by_group.setdefault(cg, []).extend(float(ev["start_sec"]) for ev in ch_n)
    for triggers in cut_triggers_by_group.values():
        triggers.sort()

    # Classify active channels by assigned mixer track BEFORE allocating any audio buffers.
    mixer_info_by_idx = {int(mt["index"]): mt for mt in graph["mixer_tracks"]}
    silent_channels: list[str] = []
    channels_by_track: dict[int, list[dict[str, Any]]] = {}
    active_ch_meta: dict[int, dict[str, Any]] = {}
    audio_tracks: set[int] = {0}

    for ch in graph["channels"]:
        ch_idx = int(ch["index"])
        ch_kind = ch["kind"]
        if ch_kind == "automation_clip":
            continue
        notes_for_ch = channel_notes.get(ch_idx) or []
        aclips_for_ch = channel_audio_clips.get(ch_idx) or []
        if not notes_for_ch and not aclips_for_ch:
            if ch_idx in missing_sample_channels:
                silent_channels.append(ch["name"])
            continue
        if not ch.get("enabled", True):
            silent_channels.append(ch["name"])
            continue

        notes_sorted = sorted(notes_for_ch, key=lambda e: (e["start_sec"], e["midi"]))
        samp_audio = channel_samples.get(ch_idx)
        prepared_aclips: list[dict[str, Any]] = []
        if samp_audio is not None and aclips_for_ch:
            max_samp_dur = samp_audio.shape[0] / float(sample_rate)
            for ac in aclips_for_ch:
                off_s = float(ac["start_offset_sec"])
                dur_ac = float(ac["duration_sec"])
                if not math.isfinite(off_s) or off_s < 0.0 or not math.isfinite(dur_ac) or dur_ac <= 0.0:
                    continue
                if off_s >= max_samp_dur:
                    continue
                offset_samp = max(0, int(round(off_s * sample_rate)))
                if offset_samp >= samp_audio.shape[0]:
                    continue
                clip_len_samp = max(1, int(round(min(dur_ac, max_samp_dur) * sample_rate)))
                avail = min(clip_len_samp, samp_audio.shape[0] - offset_samp)
                fade_n = min(avail // 4, max(1, int(round(0.004 * sample_rate))))
                dst_start = int(round((ac["start_sec"] - win_start_sec) * sample_rate))
                if dst_start < n_samples and (dst_start + avail) > 0:
                    prepared_aclips.append({
                        "dst_start": dst_start,
                        "offset_samp": offset_samp,
                        "avail": avail,
                        "fade_n": fade_n,
                        "counted": False,
                    })

        has_sample_path = bool(ch.get("sample_path"))
        use_sampler = (ch_kind == "sampler" or has_sample_path)
        role = ch["role"]
        if notes_sorted and use_sampler and samp_audio is None and not has_sample_path:
            role = _infer_synth_role(ch["name"], ch["plugin"], "generator")
            warnings.append(
                f"Channel '{ch['name']}' is a sketched Sampler with no sample_path; "
                f"synthesized placeholder '{role}' audio for preview."
            )

        ch_hpf_direct = (
            auto_lanes.get(("channel_hpf", None, ch_idx, None, None, None))
            or auto_lanes.get(("filter_hpf", None, ch_idx, None, None, None))
        )
        ch_hpf_lane = ch_hpf_direct
        if ch_hpf_lane is None:
            for lk_key, segs in auto_lanes.items():
                if lk_key[0] in ("plugin_param", "channel_cutoff") and lk_key[2] == ch_idx:
                    if any(_HPF_PARAM_HINT_RE.search(s["channel_name"]) for s in segs):
                        ch_hpf_lane = segs
                        break
        if ch_hpf_lane and ch_hpf_direct is not None:
            warnings.append(
                f"HPF preview note (channel '{ch['name']}'): emulated channel_hpf (0x0013 = REC_Chan_OfsFCut) "
                "as a high-pass sweep; in live FL Studio 2026, 0x0013 modulates Channel Filter Cutoff Offset "
                "(LPF unless the channel filter mode is switched to HPF)."
            )

        ch_cut_lane = auto_lanes.get(("channel_cutoff", None, ch_idx, None, None, None))
        if ch_cut_lane is not None and ch_cut_lane is ch_hpf_lane:
            ch_cut_lane = None
        if ch_cut_lane is None:
            for lk_key, segs in auto_lanes.items():
                if lk_key[0] == "plugin_param" and lk_key[2] == ch_idx and segs is not ch_hpf_lane:
                    if any(_FILTER_PARAM_HINT_RE.search(s["channel_name"]) for s in segs):
                        ch_cut_lane = segs
                        break

        mt_idx = max(0, int(ch.get("mixer_track") or 0))
        channels_by_track.setdefault(mt_idx, []).append(ch)
        audio_tracks.add(mt_idx)
        active_ch_meta[ch_idx] = {
            "ch": ch,
            "notes": notes_sorted,
            "note_cursor": 0,
            "carry_voices": [],
            "aclips": prepared_aclips,
            "samp_audio": samp_audio,
            "has_sample_path": has_sample_path,
            "use_sampler": use_sampler,
            "role": role,
            "pitch_lane": auto_lanes.get(("channel_pitch", None, ch_idx, None, None, None)),
            "vol_lane": (
                auto_lanes.get(("channel_volume", None, ch_idx, None, None, None))
                or auto_lanes.get(("channel_ofs_vol", None, ch_idx, None, None, None))
            ),
            "pan_lane": (
                auto_lanes.get(("channel_pan", None, ch_idx, None, None, None))
                or auto_lanes.get(("channel_ofs_pan", None, ch_idx, None, None, None))
            ),
            "hpf_lane": ch_hpf_lane,
            "cut_lane": ch_cut_lane,
            "hpf_state": {},
            "lpf_state": {},
            "choke_triggers": cut_triggers_by_group.get(int(ch.get("cut_by") or 0)) if int(ch.get("cut_by") or 0) > 0 else None,
            "root_note": int(ch.get("root_note", 60)),
            "sum_sq": 0.0,
        }

    # Build mixer bus routing table from decoded ev 235 + ev 225 BEFORE rendering.
    routing = graph["mixer_routing"]
    by_track_routes: dict[int, list[dict[str, Any]]] = routing.get("by_track") or {}
    tracks_with_ev235: set[int] = {
        int(mt["index"]) for mt in graph["mixer_tracks"] if mt.get("has_ev235")
    }
    has_explicit_routing = bool(routing.get("routes")) or bool(tracks_with_ev235)
    edges: dict[int, list[tuple[int, float | None, bool]]] = {}
    sidechain_sources_by_dst: dict[int, list[int]] = {}
    sidechain_srcs_needed: set[int] = set()
    active_tracks: set[int] = set(audio_tracks)

    frontier = deque(t for t in list(active_tracks) if t != 0)
    visited: set[int] = set()
    while frontier:
        src = frontier.popleft()
        if src in visited or src == 0:
            continue
        visited.add(src)
        raw_routes = by_track_routes.get(src)
        if raw_routes:
            out_list: list[tuple[int, float | None, bool]] = []
            for r in raw_routes:
                dst = int(r["dst"])
                lvl = r.get("level")
                is_sc = bool(r.get("sidechain")) or (lvl is not None and float(lvl) <= 0.0)
                send_auto = auto_lanes.get(("mixer_send", src, None, None, dst, None))
                if is_sc and not send_auto:
                    if emulate_sidechain and dst != src and dst != 0:
                        sidechain_sources_by_dst.setdefault(dst, []).append(src)
                        sidechain_srcs_needed.add(src)
                    continue
                out_list.append((dst, lvl, False))
                if dst not in active_tracks:
                    active_tracks.add(dst)
                    frontier.append(dst)
            edges[src] = out_list
        elif not has_explicit_routing:
            edges[src] = [(0, None, False)]
        elif src in tracks_with_ev235:
            edges[src] = []
        elif src not in by_track_routes:
            edges[src] = [(0, None, False)]
        else:
            edges[src] = []

    topo_edges: dict[int, list[tuple[int, float | None, bool]]] = {k: list(v) for k, v in edges.items()}
    if emulate_sidechain:
        for dst, srcs in sidechain_sources_by_dst.items():
            if dst not in active_tracks:
                continue
            for src in srcs:
                if src in active_tracks:
                    topo_edges.setdefault(src, []).append((dst, 0.0, False))
    topo_order = _topological_mixer_order(active_tracks, topo_edges, warnings)

    # Compute exact peak simultaneous mixer buffers in topological leaf-to-bus order and adapt chunk size if needed.
    live_sim: set[int] = {0}
    peak_live_tracks = 1
    for t_sim in topo_order:
        live_sim.add(t_sim)
        if t_sim != 0:
            for dst, _lvl, is_sc in edges.get(t_sim, ()):
                if not is_sc:
                    live_sim.add(dst)
        peak_live_tracks = max(peak_live_tracks, len(live_sim))
        if t_sim != 0:
            live_sim.discard(t_sim)

    working_slots = max(3, peak_live_tracks + 1)
    chunk_n = default_chunk_n
    if working_slots * buf_bytes_per_chunk > _MAX_MIXER_BUFFER_BYTES:
        max_chunk_bytes = _MAX_MIXER_BUFFER_BYTES // working_slots
        sub_chunk_n = (max_chunk_bytes // 8) // _AUTO_BLOCK_SIZE * _AUTO_BLOCK_SIZE
        if sub_chunk_n < _AUTO_BLOCK_SIZE:
            raise ValueError(
                f"Mixer graph requires {working_slots} simultaneous track buffers, which exceeds "
                f"the {_MAX_MIXER_BUFFER_BYTES // 1024} KiB memory limit even at minimum "
                f"{_AUTO_BLOCK_SIZE}-sample streaming chunks. Reduce active parallel buses or sample_rate."
            )
        chunk_n = min(n_samples, sub_chunk_n)
        warnings.append(
            f"Mixer buffer memory limit ({_MAX_MIXER_BUFFER_BYTES // 1024} KiB) reached for full window; "
            f"streaming in {chunk_n}-sample chunks with 0 tracks folded."
        )

    # Pre-resolve mixer track metadata, automation lanes, and persistent cross-chunk filter/sidechain state.
    track_meta_cache: dict[int, dict[str, Any]] = {}
    for t_idx in topo_order:
        mt_info = mixer_info_by_idx.get(
            t_idx,
            {
                "index": t_idx,
                "name": "Master" if t_idx == 0 else f"Insert {t_idx}",
                "flags": None,
                "muted": False,
                "volume": _FADER_UNITY,
                "pan": 0.0,
                "stereo_sep": 0.0,
            },
        )
        mt_flags = mt_info.get("flags")
        mt_muted = bool(mt_info.get("muted")) or (
            mt_flags is not None and (int(mt_flags) & 0x08) == 0
        )

        mx_hpf_direct = (
            auto_lanes.get(("mixer_hpf", t_idx, None, None, None, None))
            or auto_lanes.get(("mixer_eq_low_freq", t_idx, None, None, None, None))
            or auto_lanes.get(("filter_hpf", t_idx, None, None, None, None))
        )
        mx_hpf_lane = mx_hpf_direct
        if mx_hpf_lane is None:
            for lk_key, segs in auto_lanes.items():
                if lk_key[0] == "plugin_param" and lk_key[1] == t_idx:
                    if any(_HPF_PARAM_HINT_RE.search(s["channel_name"]) for s in segs):
                        mx_hpf_lane = segs
                        break
        if not mt_muted and mx_hpf_lane and mx_hpf_direct is not None:
            warnings.append(
                f"HPF preview note (mixer track {t_idx}): emulated mixer_hpf (0x1FD8 = REC_Mixer_EQ_Freq Band 0) "
                "as a high-pass sweep; in live FL Studio 2026, 0x1FD8 modulates Track EQ Band 0 Freq "
                "(requires Band 0 gain cut or a dedicated HPF insert like Fruity Love Philter / PEQ2)."
            )

        mx_lpf_lane = None
        for lk_key, segs in auto_lanes.items():
            if lk_key[0] == "plugin_param" and lk_key[1] == t_idx and segs is not mx_hpf_lane:
                if any(_FILTER_PARAM_HINT_RE.search(s["channel_name"]) for s in segs):
                    mx_lpf_lane = segs
                    break

        vol_lane = auto_lanes.get(("mixer_volume", t_idx, None, None, None, None))
        if t_idx == 0 and vol_lane is None:
            vol_lane = auto_lanes.get(("master_volume", None, None, None, None, None))

        track_meta_cache[t_idx] = {
            "info": mt_info,
            "muted": mt_muted,
            "hpf_lane": mx_hpf_lane,
            "lpf_lane": mx_lpf_lane,
            "sep_lane": auto_lanes.get(("mixer_stereo_sep", t_idx, None, None, None, None)),
            "pan_lane": auto_lanes.get(("mixer_pan", t_idx, None, None, None, None)),
            "vol_lane": vol_lane,
            "hpf_state": {},
            "lpf_state": {},
            "sum_sq": 0.0,
            "peak": 0.0,
        }

    # Prepare optional Tier 2 pedalboard once before streaming chunks.
    pb_board, engine = _prepare_optional_pedalboard(
        use_pedalboard=use_pedalboard,
        vst_plugins=guarded_vst_plugins,
        warnings_out=warnings,
    )
    pb_failed = False

    # Prepare streaming atomic master WAV file and optional streaming stem WAV files.
    eff_overwrite = overwrite or (output_path is None)
    if not eff_overwrite and out_wav.exists():
        raise FileExistsError(f"output_path already exists: {out_wav}; pass overwrite=True to replace it")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fd_master, tmp_master_name = tempfile.mkstemp(
        dir=str(out_wav.parent), prefix=f".{out_wav.stem}.", suffix=".tmp.wav"
    )
    tmp_master_path = Path(tmp_master_name)
    os.close(fd_master)

    stems_result: dict[str, dict[str, Any]] = {}
    stems_dir: Path | None = (out_wav.parent / f"{out_wav.stem}_stems") if include_track_stems else None
    stem_handles: dict[int, dict[str, Any]] = {}
    stem_cap_warned = False
    is_multi_chunk = n_samples > chunk_n

    def _write_stem_chunk(
        t_idx: int,
        mt_info: dict[str, Any],
        chunk_buf: Any,
        chunk_start: int,
        is_last_chunk: bool,
    ) -> None:
        nonlocal stem_cap_warned
        if stems_dir is None or t_idx == 0:
            return
        handle = stem_handles.get(t_idx)
        if handle is None:
            if float(np.max(np.abs(chunk_buf))) < 1e-6:
                return
            if len(stem_handles) >= _MAX_OPEN_STEM_WRITERS:
                if not stem_cap_warned:
                    warnings.append(
                        f"Track stem writer limit ({_MAX_OPEN_STEM_WRITERS}) reached; "
                        "additional track stems were omitted to bound open file descriptors."
                    )
                    stem_cap_warned = True
                return
            raw_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(mt_info["name"])).strip("_") or f"track_{t_idx}"
            slug = raw_slug[:64].strip("_.") or f"track_{t_idx}"
            stem_path = path_guard.guard_path(
                stems_dir / f"track_{t_idx:02d}_{slug}.wav",
                mode="write",
                purpose="track stem WAV output",
                allow_missing=True,
            )
            if not eff_overwrite and stem_path.exists():
                raise FileExistsError(f"output_path already exists: {stem_path}; pass overwrite=True to replace it")
            stem_path.parent.mkdir(parents=True, exist_ok=True)
            s_fd, s_tmp_name = tempfile.mkstemp(
                dir=str(stem_path.parent), prefix=f".{stem_path.stem}.", suffix=".tmp.wav"
            )
            os.close(s_fd)
            s_tmp_path = Path(s_tmp_name)
            s_wf = None
            try:
                s_wf = wave.open(str(s_tmp_path), "wb")
                s_wf.setnchannels(2)
                s_wf.setsampwidth(2)
                s_wf.setframerate(int(sample_rate))
                # Pad leading silence frames up to chunk_start in bounded blocks.
                rem_zero = chunk_start
                zero_blk = bytes(65536 * 4)
                while rem_zero > 0:
                    take = min(rem_zero, 65536)
                    s_wf.writeframes(zero_blk if take == 65536 else bytes(take * 4))
                    rem_zero -= take
            except BaseException:
                if s_wf is not None:
                    try:
                        s_wf.close()
                    except Exception:
                        pass
                if s_tmp_path.exists():
                    try:
                        s_tmp_path.unlink()
                    except OSError:
                        pass
                raise
            handle = {
                "path": stem_path,
                "tmp": s_tmp_path,
                "wf": s_wf,
                "lim_prev_ctx": None,
                "lim_pending_tail": None,
            }
            stem_handles[t_idx] = handle

        if not is_multi_chunk:
            _write_stereo_wav_frames(
                handle["wf"],
                _soft_clip_master(chunk_buf, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate),
            )
            return

        cn_s = int(chunk_buf.shape[0])
        halo = min(_LIMITER_HALO_SAMPLES, cn_s // 2)
        if handle["lim_pending_tail"] is None:
            if halo > 0 and not is_last_chunk:
                lim_full = _soft_clip_master(chunk_buf, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                _write_stereo_wav_frames(handle["wf"], lim_full[:-halo])
                ctx_start = max(0, cn_s - 2 * halo)
                handle["lim_prev_ctx"] = chunk_buf[ctx_start : cn_s - halo].copy()
                handle["lim_pending_tail"] = chunk_buf[cn_s - halo :].copy()
            else:
                lim_full = _soft_clip_master(chunk_buf, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                _write_stereo_wav_frames(handle["wf"], lim_full)
        else:
            prev_ctx = handle["lim_prev_ctx"]
            pend_tail = handle["lim_pending_tail"]
            prev_len = prev_ctx.shape[0] if prev_ctx is not None else 0
            pend_len = pend_tail.shape[0]
            parts = [prev_ctx, pend_tail, chunk_buf] if prev_ctx is not None else [pend_tail, chunk_buf]
            work = np.concatenate(parts, axis=0)
            lim_work = _soft_clip_master(work, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
            if halo > 0 and not is_last_chunk:
                _write_stereo_wav_frames(handle["wf"], lim_work[prev_len : prev_len + pend_len + cn_s - halo])
                ctx_start = max(0, work.shape[0] - 2 * halo)
                handle["lim_prev_ctx"] = work[ctx_start : work.shape[0] - halo].copy()
                handle["lim_pending_tail"] = work[work.shape[0] - halo :].copy()
            else:
                _write_stereo_wav_frames(handle["wf"], lim_work[prev_len:])
                handle["lim_prev_ctx"] = None
                handle["lim_pending_tail"] = None

    notes_rendered = 0
    audio_clips_rendered = 0
    sc_cur_state: dict[int, float] = {t: 0.0 for t in sidechain_srcs_needed}
    choke_fade_n = max(2, int(round(0.004 * sample_rate)))
    raw_peak = 0.0
    final_peak = 0.0
    final_sum_sq = 0.0
    corr_ll = 0.0
    corr_rr = 0.0
    corr_lr = 0.0
    lim_prev_ctx: Any = None
    lim_pending_tail: Any = None

    def _emit_limited_master(wf: wave.Wave_write, seg: Any) -> None:
        nonlocal final_peak, final_sum_sq, corr_ll, corr_rr, corr_lr
        if seg.shape[0] == 0:
            return
        _flush_subnormals(seg)
        seg_pk = float(np.max(np.abs(seg)))
        if seg_pk > final_peak:
            final_peak = seg_pk
        final_sum_sq += _chunked_sum_sq(seg)
        ll, rr, lr = _chunked_stereo_corr_accum(seg)
        corr_ll += ll
        corr_rr += rr
        corr_lr += lr
        _write_stereo_wav_frames(wf, seg)

    try:
        with wave.open(str(tmp_master_path), "wb") as master_wf:
            master_wf.setnchannels(2)
            master_wf.setsampwidth(2)
            master_wf.setframerate(int(sample_rate))

            for chunk_start in range(0, n_samples, chunk_n):
                chunk_end = min(n_samples, chunk_start + chunk_n)
                cn = chunk_end - chunk_start
                chunk_win_start_sec = win_start_sec + chunk_start / float(sample_rate)

                mixer_buffers: dict[int, Any] = {0: np.zeros((cn, 2), dtype=np.float32)}
                sidechain_envelopes_chunk: dict[int, Any] = {}

                # Render & mix every track in leaf-to-bus topological order, freeing each leaf immediately!
                for t_idx in topo_order:
                    chs_on_track = channels_by_track.get(t_idx) or ()
                    buf = mixer_buffers.get(t_idx)

                    for ch in chs_on_track:
                        ch_idx = int(ch["index"])
                        cm = active_ch_meta[ch_idx]
                        direct_into_buf = (t_idx != 0 and buf is None and len(chs_on_track) == 1)
                        ch_buf = np.zeros((cn, 2), dtype=np.float32)
                        samp_audio = cm["samp_audio"]

                        # 1. Render Audio Clips overlapping [chunk_start, chunk_end).
                        if samp_audio is not None and cm["aclips"]:
                            for ac in cm["aclips"]:
                                c0 = ac["dst_start"]
                                c1 = c0 + ac["avail"]
                                ov0 = max(c0, chunk_start)
                                ov1 = min(c1, chunk_end)
                                if ov1 <= ov0:
                                    continue
                                rel0 = ov0 - c0
                                rel1 = ov1 - c0
                                s0 = ac["offset_samp"] + rel0
                                s1 = ac["offset_samp"] + rel1
                                seg = samp_audio[s0:s1]
                                fade_n = ac["fade_n"]
                                fade_start_rel = ac["avail"] - fade_n
                                if fade_n > 1 and rel1 > fade_start_rel:
                                    seg = seg.copy()
                                    f_ov0 = max(rel0, fade_start_rel)
                                    f_off0 = f_ov0 - rel0
                                    f_idx = np.arange(f_ov0 - fade_start_rel, rel1 - fade_start_rel, dtype=np.float32)
                                    fade_curve = np.float32(1.0) - f_idx / np.float32(max(1, fade_n - 1))
                                    seg[f_off0:] *= fade_curve[:, None]
                                ch_buf[ov0 - chunk_start : ov1 - chunk_start] += seg
                                if not ac["counted"]:
                                    ac["counted"] = True
                                    audio_clips_rendered += 1

                        # 2. Mix carried note tails from prior chunk(s).
                        if cm["carry_voices"]:
                            next_carry: list[tuple[Any, int]] = []
                            for voice_arr, v_off in cm["carry_voices"]:
                                rem_v = voice_arr.shape[0] - v_off
                                take_v = min(rem_v, cn)
                                if take_v > 0:
                                    ch_buf[:take_v] += voice_arr[v_off : v_off + take_v]
                                if v_off + take_v < voice_arr.shape[0] and chunk_end < n_samples:
                                    next_carry.append((voice_arr, v_off + take_v))
                            cm["carry_voices"] = next_carry

                        # 3. Render MIDI Notes starting before chunk_end.
                        notes_list = cm["notes"]
                        if notes_list and not (cm["use_sampler"] and samp_audio is None and cm["has_sample_path"]):
                            n_cur = cm["note_cursor"]
                            n_tot = len(notes_list)
                            ch_pitch_lane = cm["pitch_lane"]
                            choke_triggers = cm["choke_triggers"]
                            ch_root_note = cm["root_note"]
                            role = cm["role"]
                            use_sampler = cm["use_sampler"]

                            while n_cur < n_tot:
                                ev = notes_list[n_cur]
                                note_dst_start = int(round((ev["start_sec"] - win_start_sec) * sample_rate))
                                if note_dst_start >= chunk_end:
                                    break
                                nv_idx = n_cur
                                n_cur += 1

                                eff_midi = _clamp_midi(ev["midi"])
                                if ch_pitch_lane:
                                    pv = _eval_lane_at_time(
                                        ch_pitch_lane, 0.5, ev["start_sec"], tempo, tempo_map=tempo_map
                                    )
                                    eff_midi = _clamp_midi(eff_midi + (pv - 0.5) * 4.0)
                                eff_dur = max(
                                    0.02,
                                    min(
                                        float(ev["duration_sec"]),
                                        max_sec + 1.0,
                                        max(0.02, win_end_sec - max(win_start_sec, float(ev["start_sec"]))) + 0.5,
                                    ),
                                )
                                if use_sampler and samp_audio is not None:
                                    voice = _render_sampler_voice(
                                        samp_audio,
                                        midi=eff_midi,
                                        duration_sec=eff_dur,
                                        length_ticks=ev["length_ticks"],
                                        velocity=ev["velocity"],
                                        release_byte=ev["release"],
                                        sr=sample_rate,
                                        note_start_sec=ev["start_sec"],
                                        slides=ev["slides"],
                                        root_note=ch_root_note,
                                        channel_name=ch["name"],
                                        max_voice_samples=max_voice_samples,
                                    )
                                else:
                                    voice = _synth_generator_voice(
                                        role=role,
                                        midi=eff_midi,
                                        duration_sec=eff_dur,
                                        velocity=ev["velocity"],
                                        mod_x=ev["mod_x"],
                                        release_byte=ev["release"],
                                        sr=sample_rate,
                                        note_start_sec=ev["start_sec"],
                                        slides=ev["slides"],
                                        voice_seed=(ch_idx + 1) * 100003 + nv_idx,
                                        channel_name=ch["name"],
                                        max_voice_samples=max_voice_samples,
                                    )
                                if voice.shape[0] == 0:
                                    continue

                                if choke_triggers:
                                    next_pos = bisect.bisect_right(choke_triggers, float(ev["start_sec"]) + 1e-6)
                                    if next_pos < len(choke_triggers):
                                        t_choke = choke_triggers[next_pos]
                                        choke_n = max(1, int(round((t_choke - float(ev["start_sec"])) * sample_rate)))
                                        if choke_n < voice.shape[0]:
                                            voice = voice[:choke_n].copy()
                                            fn = min(choke_n, choke_fade_n)
                                            if fn > 1:
                                                voice[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)[:, None]

                                g_l, g_r = _pan_gains(ev["pan"])
                                if abs(g_l - 1.0) > 1e-4 or abs(g_r - 1.0) > 1e-4:
                                    voice[:, 0] *= np.float32(g_l)
                                    voice[:, 1] *= np.float32(g_r)

                                src_start = max(0, chunk_start - note_dst_start)
                                dst_in_chunk = max(0, note_dst_start - chunk_start)
                                copy_n = min(voice.shape[0] - src_start, cn - dst_in_chunk)
                                if copy_n > 0:
                                    ch_buf[dst_in_chunk : dst_in_chunk + copy_n] += voice[src_start : src_start + copy_n]
                                    notes_rendered += 1
                                next_off = src_start + max(0, copy_n)
                                if next_off < voice.shape[0] and chunk_end < n_samples:
                                    cm["carry_voices"].append((voice, next_off))
                            cm["note_cursor"] = n_cur

                        # 4. Channel-level volume, pan, HPF, and LPF automation (stateful across chunks).
                        if cm["vol_lane"]:
                            blk = _eval_lane_blocks(
                                cm["vol_lane"],
                                default_val=min(1.0, float(ch["volume"]) * _FADER_UNITY),
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            gains = np.array([_fl_fader_gain(v) for v in blk], dtype=np.float64)
                            ch_buf *= _expand_blocks_to_samples(gains, cn)[:, None]
                        elif abs(float(ch["volume"]) - 1.0) > 1e-4:
                            ch_buf *= np.float32(_fl_channel_gain(ch["volume"]))

                        if cm["pan_lane"]:
                            blk = _eval_lane_blocks(
                                cm["pan_lane"],
                                default_val=0.5 + 0.5 * float(ch["pan"]),
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            pan_curve = (_expand_blocks_to_samples(blk, cn) - np.float32(0.5)) * np.float32(2.0)
                            _apply_pan_automation(ch_buf, pan_curve)
                        elif abs(float(ch["pan"])) > 1e-4:
                            g_l, g_r = _pan_gains(float(ch["pan"]))
                            ch_buf[:, 0] *= np.float32(g_l)
                            ch_buf[:, 1] *= np.float32(g_r)

                        if cm["hpf_lane"]:
                            blk = _eval_lane_blocks(
                                cm["hpf_lane"],
                                default_val=0.0,
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            hpf_top = min(7500.0, 0.42 * sample_rate)
                            fc_blocks = 20.0 * ((hpf_top / 20.0) ** np.clip(blk[:-1], 0.0, 1.0))
                            ch_buf = _apply_highpass_sweep(
                                ch_buf, fc_blocks, sample_rate, _AUTO_BLOCK_SIZE, state=cm["hpf_state"]
                            )

                        if cm["cut_lane"]:
                            blk = _eval_lane_blocks(
                                cm["cut_lane"],
                                default_val=1.0,
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            nyq_top = 0.45 * sample_rate
                            fc_blocks = 115.0 * ((nyq_top / 115.0) ** np.clip(blk[:-1], 0.0, 1.0))
                            ch_buf = _apply_lowpass_sweep(
                                ch_buf, fc_blocks, sample_rate, _AUTO_BLOCK_SIZE, state=cm["lpf_state"]
                            )

                        cm["sum_sq"] += _chunked_sum_sq(ch_buf)

                        if direct_into_buf:
                            buf = ch_buf
                            mixer_buffers[t_idx] = buf
                        else:
                            if buf is None:
                                buf = np.zeros((cn, 2), dtype=np.float32)
                                mixer_buffers[t_idx] = buf
                            buf += ch_buf
                            del ch_buf

                    if buf is None:
                        buf = np.zeros((cn, 2), dtype=np.float32)
                        mixer_buffers[t_idx] = buf

                    tm = track_meta_cache[t_idx]
                    mt_info = tm["info"]
                    mt_muted = tm["muted"]

                    if mt_muted:
                        buf.fill(0.0)
                    else:
                        if tm["hpf_lane"]:
                            blk = _eval_lane_blocks(
                                tm["hpf_lane"],
                                default_val=0.0,
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            hpf_top = min(7500.0, 0.42 * sample_rate)
                            fc_blocks = 20.0 * ((hpf_top / 20.0) ** np.clip(blk[:-1], 0.0, 1.0))
                            buf = _apply_highpass_sweep(
                                buf, fc_blocks, sample_rate, _AUTO_BLOCK_SIZE, state=tm["hpf_state"]
                            )
                            mixer_buffers[t_idx] = buf

                        if tm["lpf_lane"]:
                            blk = _eval_lane_blocks(
                                tm["lpf_lane"],
                                default_val=1.0,
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            nyq_top = 0.45 * sample_rate
                            fc_blocks = 115.0 * ((nyq_top / 115.0) ** np.clip(blk[:-1], 0.0, 1.0))
                            buf = _apply_lowpass_sweep(
                                buf, fc_blocks, sample_rate, _AUTO_BLOCK_SIZE, state=tm["lpf_state"]
                            )
                            mixer_buffers[t_idx] = buf

                        if emulate_sidechain and t_idx in sidechain_sources_by_dst:
                            sc_envs = [
                                sidechain_envelopes_chunk[s]
                                for s in sidechain_sources_by_dst[t_idx]
                                if s in sidechain_envelopes_chunk
                            ]
                            if sc_envs:
                                trig_env = sc_envs[0] if len(sc_envs) == 1 else np.maximum.reduce(sc_envs)
                                if float(np.max(trig_env)) > 0.08:
                                    duck_blocks = np.clip(
                                        1.0 / (1.0 + 4.5 * np.maximum(0.0, trig_env - 0.08) / 0.22),
                                        0.25,
                                        1.0,
                                    )
                                    buf *= _expand_blocks_to_samples(duck_blocks, cn)[:, None]

                        if tm["sep_lane"]:
                            blk = _eval_lane_blocks(
                                tm["sep_lane"],
                                default_val=0.5 + 0.5 * float(mt_info.get("stereo_sep", 0.0)),
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            sep_s = (_expand_blocks_to_samples(blk, cn) - np.float32(0.5)) * np.float32(2.0)
                            mid = np.float32(0.5) * (buf[:, 0] + buf[:, 1])
                            side = np.float32(0.5) * (buf[:, 0] - buf[:, 1]) * (np.float32(1.0) - sep_s)
                            buf[:, 0] = mid + side
                            buf[:, 1] = mid - side
                        elif abs(float(mt_info.get("stereo_sep", 0.0))) > 1e-4:
                            sep_v = np.float32(mt_info["stereo_sep"])
                            mid = np.float32(0.5) * (buf[:, 0] + buf[:, 1])
                            side = np.float32(0.5) * (buf[:, 0] - buf[:, 1]) * (np.float32(1.0) - sep_v)
                            buf[:, 0] = mid + side
                            buf[:, 1] = mid - side

                        if tm["pan_lane"]:
                            blk = _eval_lane_blocks(
                                tm["pan_lane"],
                                default_val=0.5 + 0.5 * float(mt_info.get("pan", 0.0)),
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            pan_curve = (_expand_blocks_to_samples(blk, cn) - np.float32(0.5)) * np.float32(2.0)
                            _apply_pan_automation(buf, pan_curve)
                        elif abs(float(mt_info.get("pan", 0.0))) > 1e-4:
                            g_l, g_r = _pan_gains(float(mt_info["pan"]))
                            buf[:, 0] *= np.float32(g_l)
                            buf[:, 1] *= np.float32(g_r)

                        base_vol_pos = float(mt_info.get("volume", _FADER_UNITY))
                        if tm["vol_lane"]:
                            blk = _eval_lane_blocks(
                                tm["vol_lane"],
                                default_val=base_vol_pos,
                                win_start_sec=chunk_win_start_sec,
                                n_samples=cn,
                                sr=sample_rate,
                                tempo=tempo,
                                tempo_map=tempo_map,
                            )
                            gains = np.array([_fl_fader_gain(v) for v in blk], dtype=np.float64)
                            buf *= _expand_blocks_to_samples(gains, cn)[:, None]
                        else:
                            gain = _fl_fader_gain(base_vol_pos)
                            if abs(gain - 1.0) > 1e-4:
                                buf *= np.float32(gain)

                    tm["sum_sq"] += _chunked_sum_sq(buf)
                    buf_pk = float(np.max(np.abs(buf))) if buf.size else 0.0
                    if buf_pk > tm["peak"]:
                        tm["peak"] = buf_pk

                    if include_track_stems and t_idx != 0:
                        _write_stem_chunk(t_idx, mt_info, buf, chunk_start, chunk_end >= n_samples)

                    if emulate_sidechain and t_idx in sidechain_srcs_needed and not mt_muted:
                        if buf_pk > 1e-4 or sc_cur_state[t_idx] > 1e-4:
                            sc_env, sc_cur = _compute_sidechain_envelope_blocks_stateful(
                                buf, sample_rate, _AUTO_BLOCK_SIZE, init_cur=sc_cur_state[t_idx]
                            )
                            sidechain_envelopes_chunk[t_idx] = sc_env
                            sc_cur_state[t_idx] = sc_cur

                    # Sum post-fader track chunk into downstream bus(es) / Master, then immediately release leaf buffer.
                    if t_idx != 0:
                        if not mt_muted:
                            for dst, lvl, is_sc in edges.get(t_idx, ()):
                                if is_sc:
                                    continue
                                dst_buf = mixer_buffers.get(dst)
                                if dst_buf is None:
                                    dst_buf = np.zeros((cn, 2), dtype=np.float32)
                                    mixer_buffers[dst] = dst_buf
                                send_lane = auto_lanes.get(("mixer_send", t_idx, None, None, dst, None))
                                if send_lane:
                                    base_send = _FADER_UNITY if lvl is None else float(lvl)
                                    blk = _eval_lane_blocks(
                                        send_lane,
                                        default_val=base_send,
                                        win_start_sec=chunk_win_start_sec,
                                        n_samples=cn,
                                        sr=sample_rate,
                                        tempo=tempo,
                                        tempo_map=tempo_map,
                                    )
                                    s_gains = np.array([_fl_fader_gain(v) for v in blk], dtype=np.float64)
                                    dst_buf += buf * _expand_blocks_to_samples(s_gains, cn)[:, None]
                                else:
                                    s_gain = 1.0 if lvl is None else _fl_fader_gain(float(lvl))
                                    if s_gain > 1e-6:
                                        if abs(s_gain - 1.0) < 1e-4:
                                            dst_buf += buf
                                        else:
                                            dst_buf += buf * np.float32(s_gain)
                        mixer_buffers.pop(t_idx, None)
                        del buf

                master_chunk = mixer_buffers.pop(0)
                if pb_board is not None and not pb_failed:
                    try:
                        master_chunk = _run_pedalboard_chunk(
                            pb_board, master_chunk, sample_rate, streaming=is_multi_chunk
                        )
                    except Exception as exc:
                        warnings.append(
                            f"pedalboard processing failed ({exc}); falling back to Tier 1 DSP output."
                        )
                        pb_failed = True
                        engine = "dsp"

                master_chunk = np.nan_to_num(master_chunk, nan=0.0, posinf=0.0, neginf=0.0)
                _flush_subnormals(master_chunk)
                chunk_raw_pk = float(np.max(np.abs(master_chunk))) if master_chunk.size else 0.0
                if chunk_raw_pk > raw_peak:
                    raw_peak = chunk_raw_pk

                if not is_multi_chunk:
                    limited = _soft_clip_master(master_chunk, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                    _emit_limited_master(master_wf, limited)
                else:
                    halo = min(_LIMITER_HALO_SAMPLES, cn // 2)
                    if lim_pending_tail is None:
                        if halo > 0 and chunk_end < n_samples:
                            lim_full = _soft_clip_master(
                                master_chunk, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate
                            )
                            _emit_limited_master(master_wf, lim_full[:-halo])
                            ctx_start = max(0, cn - 2 * halo)
                            lim_prev_ctx = master_chunk[ctx_start : cn - halo].copy()
                            lim_pending_tail = master_chunk[cn - halo :].copy()
                        else:
                            lim_full = _soft_clip_master(
                                master_chunk, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate
                            )
                            _emit_limited_master(master_wf, lim_full)
                    else:
                        prev_len = lim_prev_ctx.shape[0] if lim_prev_ctx is not None else 0
                        pend_len = lim_pending_tail.shape[0]
                        parts = [lim_prev_ctx, lim_pending_tail, master_chunk] if lim_prev_ctx is not None else [lim_pending_tail, master_chunk]
                        work = np.concatenate(parts, axis=0)
                        lim_work = _soft_clip_master(work, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                        if halo > 0 and chunk_end < n_samples:
                            _emit_limited_master(master_wf, lim_work[prev_len : prev_len + pend_len + cn - halo])
                            ctx_start = max(0, work.shape[0] - 2 * halo)
                            lim_prev_ctx = work[ctx_start : work.shape[0] - halo].copy()
                            lim_pending_tail = work[work.shape[0] - halo :].copy()
                        else:
                            _emit_limited_master(master_wf, lim_work[prev_len:])
                            lim_prev_ctx = None
                            lim_pending_tail = None
                del master_chunk

            # Flush any remaining limiter halo tail (master + streaming track stems).
            if lim_pending_tail is not None:
                prev_len = lim_prev_ctx.shape[0] if lim_prev_ctx is not None else 0
                work = np.concatenate([lim_prev_ctx, lim_pending_tail], axis=0) if lim_prev_ctx is not None else lim_pending_tail
                lim_work = _soft_clip_master(work, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                _emit_limited_master(master_wf, lim_work[prev_len:])
            for s_h in stem_handles.values():
                if s_h["lim_pending_tail"] is not None:
                    p_ctx = s_h["lim_prev_ctx"]
                    p_len = p_ctx.shape[0] if p_ctx is not None else 0
                    s_work = (
                        np.concatenate([p_ctx, s_h["lim_pending_tail"]], axis=0)
                        if p_ctx is not None
                        else s_h["lim_pending_tail"]
                    )
                    s_lim = _soft_clip_master(s_work, ceiling_dbfs=_SOFT_CLIP_CEILING_DBFS, sr=sample_rate)
                    _write_stereo_wav_frames(s_h["wf"], s_lim[p_len:])
                    s_h["lim_prev_ctx"] = None
                    s_h["lim_pending_tail"] = None

        for s_h in stem_handles.values():
            s_h["wf"].close()

        if not eff_overwrite and out_wav.exists():
            raise FileExistsError(f"output_path already exists: {out_wav}; pass overwrite=True to replace it")
        os.replace(tmp_master_path, out_wav)

        # Finalize per-channel silence, per-track RMS, and optional stems atomically.
        denom_samples = max(1, n_samples * 2)
        for cm in active_ch_meta.values():
            ch_rms = math.sqrt(cm["sum_sq"] / float(denom_samples))
            if _linear_to_dbfs(ch_rms) < _SILENCE_RMS_THRESH_DBFS and cm["ch"]["name"] not in silent_channels:
                silent_channels.append(cm["ch"]["name"])

        track_rms_dbfs: dict[str, float] = {}
        for t_idx in topo_order:
            tm = track_meta_cache[t_idx]
            t_rms = math.sqrt(tm["sum_sq"] / float(denom_samples))
            t_rms_db = round(_linear_to_dbfs(t_rms), 2)
            track_rms_dbfs[str(t_idx)] = t_rms_db
            s_h = stem_handles.get(t_idx)
            if s_h is not None:
                if t_rms_db > _SILENCE_RMS_THRESH_DBFS:
                    if not eff_overwrite and s_h["path"].exists():
                        raise FileExistsError(
                            f"output_path already exists: {s_h['path']}; pass overwrite=True to replace it"
                        )
                    os.replace(s_h["tmp"], s_h["path"])
                    stems_result[str(t_idx)] = {
                        "track": t_idx,
                        "name": tm["info"]["name"],
                        "path": str(s_h["path"]),
                        "rms_dbfs": t_rms_db,
                        "peak_dbfs": round(_linear_to_dbfs(tm["peak"]), 2),
                    }
                elif s_h["tmp"].exists():
                    try:
                        s_h["tmp"].unlink()
                    except OSError:
                        pass
    finally:
        if tmp_master_path.exists():
            try:
                tmp_master_path.unlink()
            except OSError:
                pass
        # Always close still-open stem writers and unlink any uncommitted temp stem files on error.
        for s_h in stem_handles.values():
            try:
                s_h["wf"].close()
            except Exception:
                pass
            if s_h["tmp"].exists():
                try:
                    s_h["tmp"].unlink()
                except OSError:
                    pass

    raw_peak_dbfs = _linear_to_dbfs(raw_peak)
    clipping = raw_peak > 1.0
    if clipping:
        warnings.append(
            f"Master signal exceeded 0.0 dBFS before safety limiter (raw peak {raw_peak_dbfs:+.2f} dBFS)."
        )

    final_rms = math.sqrt(final_sum_sq / float(denom_samples)) if n_samples > 0 else 0.0
    peak_dbfs = _linear_to_dbfs(final_peak)
    rms_dbfs = _linear_to_dbfs(final_rms)
    is_silent = final_peak < 1e-5 or rms_dbfs < _SILENCE_RMS_THRESH_DBFS
    if is_silent:
        warnings.append("Rendered audio is silent.")

    # Automated BS.1770 loudness & phase audit.
    integrated_lufs: float | None = None
    true_peak_dbtp: float | None = None
    stereo_corr: float | None = (
        float(max(-1.0, min(1.0, corr_lr / math.sqrt(corr_ll * corr_rr))))
        if (n_samples >= 32 and corr_ll > 1e-12 and corr_rr > 1e-12)
        else None
    )
    low_corr: float | None = None
    phase_issues: list[str] = []

    if not is_silent:
        loud = _measure_loudness_safe(out_wav)
        if loud:
            integrated_lufs = loud.get("integrated_lufs")
            true_peak_dbtp = loud.get("true_peak_dbtp")
            if loud.get("correlation") is not None:
                stereo_corr = float(loud["correlation"])
            if loud.get("low_end_correlation") is not None:
                low_corr = float(loud["low_end_correlation"])

    if stereo_corr is not None and stereo_corr < 0.0:
        msg = f"Negative full-band stereo phase correlation ({stereo_corr:+.2f}); mono cancellation risk."
        phase_issues.append(msg)
        warnings.append(msg)
    if low_corr is not None and low_corr < 0.0:
        msg = f"Negative low-end (<200 Hz) phase correlation ({low_corr:+.2f}); check sub/bass mono compatibility."
        phase_issues.append(msg)
        warnings.append(msg)

    render_ms = (time.perf_counter() - t_start) * 1000.0
    actual_duration_sec = n_samples / float(sample_rate)

    audit: dict[str, Any] = {
        "silent": bool(is_silent),
        "peak_dbfs": round(peak_dbfs, 2),
        "raw_peak_dbfs": round(raw_peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "integrated_lufs": round(float(integrated_lufs), 2) if integrated_lufs is not None else None,
        "true_peak_dbtp": round(float(true_peak_dbtp), 2) if true_peak_dbtp is not None else None,
        "stereo_correlation": round(float(stereo_corr), 3) if stereo_corr is not None else None,
        "low_end_correlation": round(float(low_corr), 3) if low_corr is not None else None,
        "phase_issues": phase_issues,
        "clipping": bool(clipping),
        "missing_samples": missing_samples,
        "blocked_by_sandbox": blocked_by_sandbox,
        "silent_channels": silent_channels,
        "track_rms_dbfs": track_rms_dbfs,
        "duration_sec": round(actual_duration_sec, 4),
        "render_ms": round(render_ms, 2),
        "engine": engine,
        "warnings": list(warnings),
    }

    result: dict[str, Any] = {
        "ok": True,
        "flp_path": str(guarded_flp),
        "output_path": str(out_wav),
        "sample_rate": sample_rate,
        "channels": 2,
        "bit_depth": 16,
        "duration_sec": round(actual_duration_sec, 4),
        "tempo": tempo,
        "time_signature": graph["time_signature"],
        "render_mode": graph["render_mode"],
        "engine": engine,
        "render_ms": round(render_ms, 2),
        "notes_rendered": notes_rendered,
        "audio_clips_rendered": audio_clips_rendered,
        "automation_lanes_active": automation_lanes_active,
        "audit": audit,
        "warnings": list(warnings),
    }

    if include_track_stems:
        result["stems"] = stems_result

    if run_critique:
        try:
            from . import musical_critique

            result["critique"] = musical_critique.critique_audio(out_wav, bpm=tempo)
        except Exception as exc:
            warn = f"musical_critique failed: {exc}"
            warnings.append(warn)
            audit["warnings"] = list(warnings)
            result["warnings"] = list(warnings)
            result["critique"] = {"ok": False, "error": str(exc)}

    return result


__all__ = [
    "inspect_flp_render_graph",
    "pedalboard_available",
    "render_flp_preview",
]
