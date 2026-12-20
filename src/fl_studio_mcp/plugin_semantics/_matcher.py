"""Noise filtering, profile lookup, fuzzy matching, and conflict-free parameter mapping.

Resolution priority:
1. User live-learned profile cache (`_live_cache`, confidence 1.0, `verified_live`)
2. Curated `PLUGIN_PROFILES` (`verified_live` if in `VERIFIED_LIVE_PLUGINS`, else `curated_unverified_vst`)
3. Heuristic fuzzy synonym/token matcher (confidence 0.60..0.90, `heuristic_fuzzy`)

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._controls import ELECTRONIC_FUZZY_SPECS
from ._live_cache import (
    _compact_plugin_key,
    _normalize_param_label,
    _strip_plugin_suffixes,
)
from ._profiles import PLUGIN_PROFILES


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `plugin_semantics.*` works."""
    return sys.modules[__package__]


def _safe_regex_search(pattern: str, text: str) -> bool:
    try:
        return re.search(pattern, text, re.IGNORECASE) is not None
    except re.error:
        return False

# ---------------------------------------------------------------------------
# Plugin Name Normalization & Profile Lookup
# ---------------------------------------------------------------------------

_PLUGIN_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_PLUGIN_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _plugin_tokens(name: str, *, split_camel: bool = False) -> tuple[str, ...]:
    cleaned = _strip_plugin_suffixes(name)
    if split_camel:
        cleaned = _PLUGIN_CAMEL_RE.sub(r"\1 \2", cleaned)
    return tuple(_PLUGIN_TOKEN_RE.findall(cleaned.casefold()))


def _contains_token_seq(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


_PROFILE_LOOKUP: dict[str, str] = {}
_PROFILE_TOKEN_PATTERNS_RAW: list[tuple[tuple[str, ...], str]] = []
_PROFILE_CAMEL_PATTERNS_RAW: list[tuple[tuple[str, ...], str]] = []
_SEEN_TOKEN_PATS: set[tuple[tuple[str, ...], str]] = set()
_SEEN_CAMEL_PATS: set[tuple[tuple[str, ...], str]] = set()

for _pname, _pdef in PLUGIN_PROFILES.items():
    for _raw_alias in (_pname, *_pdef["aliases"]):
        _PROFILE_LOOKUP[_compact_plugin_key(_raw_alias)] = _pname
        _toks = _plugin_tokens(_raw_alias, split_camel=False)
        if _toks and (len(_toks) >= 2 or len(_toks[0]) >= 3):
            _entry = (_toks, _pname)
            if _entry not in _SEEN_TOKEN_PATS:
                _SEEN_TOKEN_PATS.add(_entry)
                _PROFILE_TOKEN_PATTERNS_RAW.append(_entry)
        _ctoks = _plugin_tokens(_raw_alias, split_camel=True)
        if len(_ctoks) >= 2:
            _centry = (_ctoks, _pname)
            if _centry not in _SEEN_CAMEL_PATS:
                _SEEN_CAMEL_PATS.add(_centry)
                _PROFILE_CAMEL_PATTERNS_RAW.append(_centry)

_PROFILE_TOKEN_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        _PROFILE_TOKEN_PATTERNS_RAW,
        key=lambda item: (len(item[0]), sum(len(t) for t in item[0])),
        reverse=True,
    )
)
_PROFILE_CAMEL_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        _PROFILE_CAMEL_PATTERNS_RAW,
        key=lambda item: (len(item[0]), sum(len(t) for t in item[0])),
        reverse=True,
    )
)


def _get_curated_profile(plugin_name: str) -> dict[str, Any] | None:
    """Resolve a plugin display name against static curated `PLUGIN_PROFILES` only."""
    key = _compact_plugin_key(plugin_name)
    if not key:
        return None
    profiles = _pkg().PLUGIN_PROFILES
    canonical = _PROFILE_LOOKUP.get(key)
    if canonical is not None:
        return profiles.get(canonical)
    # Word/token-boundary fallback for versioned vendor wrappers (e.g. "Xfer Records - Serum v1.36"),
    # avoiding unanchored substring collisions like "Reflex"/"FlexVerb"/"TapeFlex" -> FLEX,
    # "Revitalizer" -> Vital, or "SubMassive" -> Massive X.
    raw_toks = _plugin_tokens(plugin_name, split_camel=False)
    for alias_toks, canon in _PROFILE_TOKEN_PATTERNS:
        if _contains_token_seq(raw_toks, alias_toks):
            return profiles.get(canon)
    # CamelCase-split fallback strictly for multi-token vendor+plugin aliases (e.g. "XferSerum v1.3").
    camel_toks = _plugin_tokens(plugin_name, split_camel=True)
    if camel_toks != raw_toks:
        for alias_toks, canon in _PROFILE_CAMEL_PATTERNS:
            if _contains_token_seq(camel_toks, alias_toks):
                return profiles.get(canon)
    return None


def _resolve_profiles(
    plugin_name: str,
    *,
    include_learned: bool = True,
    base_dir: Path | str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(learned_profile, curated_profile)` for `plugin_name`."""
    pkg = _pkg()
    curated = pkg._get_curated_profile(plugin_name)
    learned: dict[str, Any] | None = None
    if include_learned:
        learned = pkg.get_learned_profile(plugin_name, base_dir=base_dir)
        if learned is None and curated is not None:
            learned = pkg.get_learned_profile(curated["canonical_name"], base_dir=base_dir)
    return learned, curated


def get_plugin_profile(
    plugin_name: str,
    *,
    include_learned: bool = True,
    base_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Resolve a plugin display name to its learned or curated profile dict, or `None`."""
    learned, curated = _resolve_profiles(
        plugin_name, include_learned=include_learned, base_dir=base_dir,
    )
    if learned is not None and curated is not None:
        merged_controls = dict(curated.get("controls") or {})
        merged_controls.update(learned.get("controls") or {})
        return {**curated, **learned, "controls": merged_controls}
    if learned is not None:
        return learned
    return curated


# ---------------------------------------------------------------------------
# Wrapper Noise Filtering
# ---------------------------------------------------------------------------

_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*$"),
    re.compile(r"^(?:midi\s*)?cc\s*#?\s*\d+\b", re.IGNORECASE),
    re.compile(r"^(?:channel|poly(?:phonic)?)\s*(?:aftertouch|pressure)\b", re.IGNORECASE),
    re.compile(r"^aftertouch$", re.IGNORECASE),
    re.compile(r"^(?:midi\s*)?pitch\s*bend(?:\s*range)?$", re.IGNORECASE),
    re.compile(r"^(?:param(?:eter)?|ctrl|control|unused|reserved)\s*#?\s*\d+$", re.IGNORECASE),
    re.compile(r"^(?:unused|reserved|empty|not\s*assigned|none|n/?a|-+|_+|<unused>)$", re.IGNORECASE),
)


def is_noise_parameter(name: str) -> bool:
    """Return True when a VST parameter name is unmapped/MIDI wrapper noise."""
    cleaned = (name or "").strip()
    if not cleaned:
        return True
    return any(rx.match(cleaned) for rx in _pkg()._NOISE_PATTERNS)


# ---------------------------------------------------------------------------
# Fuzzy Auto-Matcher Rules for Unknown VSTs (confidence 0.60..0.90)
# ---------------------------------------------------------------------------
# Each entry: (semantic_key, [(regex, confidence), ...], exclude_regexes, token_keywords)

_FUZZY_SPECS: tuple[tuple[str, tuple[tuple[str, float], ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ("cutoff", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf|lp)\s*(?:cutoff|freq(?:uency)?)\b", 0.89),
        (r"\bcutoff\b", 0.84),
        (r"\bfilter\s*freq\b", 0.80),
        (r"\btone\b", 0.66),
    ), (r"\blfo\b", r"\bmod\b", r"\benv\b", r"\bkey\b", r"\bvel\b", r"\bfilter\s*[23]\b", r"\bhigh\s*pass\b", r"\blow\s*cut\b", r"\bhigh\s*cut\b"), ("cutoff", "filter", "freq")),
    ("resonance", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:res(?:o|onance)?|q)\b", 0.89),
        (r"\bresonance\b", 0.84),
        (r"\breso\b", 0.80),
        (r"\bfilter\s*q\b", 0.76),
    ), (r"\blfo\b", r"\bmod\b", r"\bfilter\s*[23]\b"), ("resonance", "reso", "emphasis")),
    ("filter_drive", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:drive|sat(?:uration)?|fat|overload)\b", 0.88),
        (r"\bfilter\s*gain\b", 0.74),
    ), (r"\bfilter\s*[23]\b",), ("filter", "drive")),
    ("filter_env_amount", (
        (r"\b(?:filter|flt|vcf|cutoff)\s*(?:env(?:elope)?|mod)\s*(?:amt|amount|depth)?\b", 0.88),
        (r"\benv\s*(?:mod|to\s*cutoff|amount|depth)\b", 0.78),
    ), (r"\blfo\b", r"\battack\b", r"\bdecay\b", r"\bsustain\b", r"\brelease\b"), ("filter", "env", "amount")),
    ("env_attack", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:atk|attack)\b", 0.89),
        (r"^attack(?:\s*time)?$", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\blfo\b", r"\bmod\b", r"\bcomp(?:ressor)?\b", r"\blimit"), ("amp", "env", "attack")),
    ("env_decay", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:dec|decay)\b", 0.89),
        (r"^decay(?:\s*time)?$", 0.74),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\breverb\b", r"\brev\b", r"\bplate\b", r"\broom\b"), ("amp", "env", "decay")),
    ("env_sustain", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:sus|sustain)\b", 0.89),
        (r"\bsustain(?:\s*level)?\b", 0.80),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b"), ("sustain",)),
    ("env_release", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:rel|release)\b", 0.89),
        (r"^release(?:\s*time)?$", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\bcomp(?:ressor)?\b", r"\blimit"), ("amp", "env", "release")),
    ("osc1_level", (
        (r"\b(?:osc(?:illator)?|engine|vco|op(?:erator)?)\s*[a1]\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
    ), (r"\bsub\b", r"\bnoise\b"), ("osc1", "osc", "level")),
    ("osc2_level", (
        (r"\b(?:osc(?:illator)?|engine|vco|op(?:erator)?)\s*[b2]\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
    ), (r"\bsub\b", r"\bnoise\b"), ("osc2", "level")),
    ("sub_level", (
        (r"\bsub\s*(?:osc(?:illator)?|harmonic)?\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
        (r"\bsub\s*osc\b", 0.76),
    ), (r"\bpan\b", r"\boct\b", r"\btune\b"), ("sub", "level")),
    ("noise_level", (
        (r"\bnoise\s*(?:1\s*)?(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
        (r"^noise$", 0.72),
    ), (r"\bgate\b", r"\bcolor\b", r"\bpitch\b", r"\bpan\b"), ("noise", "level")),
    ("detune", (
        (r"\b(?:osc\s*[a1]?|unison)\s*detune\b", 0.88),
        (r"\bdetune\b", 0.82),
    ), (r"\blfo\b", r"\bdelay\b"), ("detune",)),
    ("unison_voices", (
        (r"\b(?:osc\s*[a1]?\s*)?unison\s*(?:voices|order|count)\b", 0.88),
        (r"\bunison\b", 0.72),
    ), (r"\bdetune\b", r"\bblend\b", r"\bpan\b", r"\bphase\b", r"\bspread\b"), ("unison", "voices")),
    ("pitch_tune", (
        (r"\b(?:master|main|osc\s*[a1]?)\s*(?:coarse|semi(?:tone)?|transpose|pitch|tune)\b", 0.86),
        (r"\b(?:coarse\s*pitch|transpose|tuning)\b", 0.80),
    ), (r"\benv\b", r"\blfo\b", r"\bglide\b", r"\bbend\b", r"\bunison\b"), ("pitch", "tune", "transpose")),
    ("glide", (
        (r"\b(?:porta(?:mento)?|glide)\s*(?:time|speed|rate)?\b", 0.88),
        (r"\bslide\s*time\b", 0.76),
    ), (r"\bmode\b", r"\bon\b", r"\bmono\b", r"\blegato\b"), ("glide", "portamento")),
    ("drive", (
        (r"\b(?:dist(?:ortion)?|overdrive|tube|tape|pre\s*-?\s*amp)\s*(?:drive|amt|amount|gain|level)\b", 0.88),
        (r"\bdrive\b", 0.82),
        (r"\bpre\s*-?\s*amp\b", 0.80),
        (r"\boverdrive\b", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\btype\b", r"\bmode\b"), ("drive", "overdrive", "distortion", "preamp")),
    ("saturation", (
        (r"\bsat(?:uration)?(?:\s*(?:amt|amount|level|threshold|drive))?\b", 0.88),
        (r"\b(?:warmth|grit|crunch|punish)\b", 0.72),
    ), (r"\btype\b", r"\bmode\b"), ("saturation", "warmth")),
    ("mix", (
        (r"\b(?:dry\s*/?\s*wet|wet\s*/?\s*dry)\b", 0.88),
        (r"^(?:global\s*|master\s*|fx\s*)?mix$", 0.86),
        (r"\b(?:reverb|delay|chorus|dist(?:ortion)?)\s*mix\b", 0.78),
    ), (r"\bosc\b", r"\bsub\b", r"\bnoise\b"), ("mix", "dry/wet")),
    ("wet", (
        (r"\bwet\s*(?:level|gain|signal|mix)?\b", 0.86),
        (r"\b(?:reverb|delay)\s*wet\b", 0.82),
    ), (r"\bdry\b", r"\binput\b"), ("wet",)),
    ("dry", (
        (r"\bdry\s*(?:level|gain|signal)?\b", 0.86),
    ), (r"\bwet\b",), ("dry",)),
    ("decay_time", (
        (r"\b(?:reverb|rev|plate|room|hall|tail)\s*(?:decay|time|size)\b", 0.88),
        (r"\bdecay\s*time\b", 0.82),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("reverb", "decay", "tail")),
    ("pre_delay", (
        (r"\bpre\s*-?\s*delay(?:\s*time)?\b", 0.89),
    ), (), ("predelay",)),
    ("feedback", (
        (r"\b(?:delay|echo)?\s*feedback(?:\s*level)?\b", 0.88),
        (r"\bregen(?:eration)?\b", 0.74),
    ), (r"\bfilter\b", r"\bvcf\b"), ("feedback", "regen")),
    ("delay_time", (
        (r"\b(?:delay|echo)\s*time(?:\s*l)?\b", 0.88),
    ), (r"\bpre\b", r"\bfeedback\b"), ("delay", "time")),
    ("threshold", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)?\s*thresh(?:old)?\b", 0.88),
    ), (r"\bgate\b", r"\bsat(?:uration)?\b"), ("threshold", "thresh")),
    ("ratio", (
        (r"\b(?:comp(?:ressor)?)?\s*ratio\b", 0.88),
    ), (r"\bpitch\b", r"\bop\b", r"\bfm\b"), ("ratio",)),
    ("attack_ms", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)\s*attack(?:\s*(?:time|ms))?\b", 0.89),
        (r"\battack\s*\(?\s*ms\s*\)?\b", 0.84),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("compressor", "attack", "ms")),
    ("release_ms", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)\s*release(?:\s*(?:time|ms))?\b", 0.89),
        (r"\brelease\s*\(?\s*ms\s*\)?\b", 0.84),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("compressor", "release", "ms")),
    ("makeup_gain", (
        (r"\bmake\s*-?\s*up(?:\s*gain)?\b", 0.89),
        (r"\bcomp(?:ressor)?\s*gain\b", 0.82),
    ), (r"\bauto\b",), ("makeup", "gain")),
    ("ceiling", (
        (r"\b(?:limit(?:er)?|output|master)?\s*ceiling\b", 0.89),
        (r"\bout\s*ceil(?:ing)?\b", 0.84),
    ), (), ("ceiling",)),
    ("highpass_hz", (
        (r"\b(?:high\s*-?\s*pass|hp(?:f)?|low\s*-?\s*cut)\s*(?:freq(?:uency)?|hz|cutoff)?\b", 0.88),
    ), (r"\bslope\b", r"\bmode\b", r"\bon\b", r"\benable\b", r"\bq\b"), ("highpass", "hpf", "lowcut")),
    ("lowpass_hz", (
        (r"\b(?:low\s*-?\s*pass|lp(?:f)?|high\s*-?\s*cut)\s*(?:freq(?:uency)?|hz|cutoff)?\b", 0.88),
    ), (r"\bslope\b", r"\bmode\b", r"\bon\b", r"\benable\b", r"\bq\b"), ("lowpass", "lpf", "highcut")),
    ("stereo_width", (
        (r"\b(?:stereo\s*)?(?:width|separation|spread|dimension|imager)\b", 0.88),
    ), (r"\bdetune\b", r"\bband\b", r"\bfilter\b", r"\beq\b"), ("stereo", "width", "separation")),
    ("output_gain", (
        (r"\b(?:master|main|output|out|post)\s*(?:vol(?:ume)?|gain|level)\b", 0.88),
        (r"^(?:output|volume|level)$", 0.72),
    ), (r"\bosc\b", r"\bsub\b", r"\bnoise\b", r"\breverb\b", r"\bdelay\b", r"\bfx\b", r"\bwet\b", r"\bdry\b"), ("output", "master", "volume")),
    *ELECTRONIC_FUZZY_SPECS,
)


def _tokenize_param(name: str) -> set[str]:
    return set(_TOKEN_RE.findall(_normalize_param_label(name)))


def _parse_spec_safe_range(spec: Mapping[str, Any]) -> tuple[float, float] | None:
    raw_sr = spec.get("safe_range")
    if isinstance(raw_sr, (list, tuple)) and len(raw_sr) == 2:
        try:
            lo, hi = float(raw_sr[0]), float(raw_sr[1])
            if math.isfinite(lo) and math.isfinite(hi):
                lo, hi = (lo, hi) if lo <= hi else (hi, lo)
                lo = max(0.0, min(1.0, lo))
                hi = max(lo, min(1.0, hi))
                if (lo, hi) != (0.0, 1.0):
                    return (lo, hi)
        except (TypeError, ValueError):
            pass
    return None


def _collect_profile_candidates(
    profile: Mapping[str, Any],
    useful: list[dict[str, Any]],
    *,
    tier: int,
    candidates: list[tuple[int, float, int, int, str, dict[str, Any], int | None, tuple[float, float] | None]],
) -> None:
    prof_controls = profile.get("controls") or {}
    if not isinstance(prof_controls, Mapping):
        return
    sem_controls = _pkg().SEMANTIC_CONTROLS
    for sem_key, spec in prof_controls.items():
        if sem_key not in sem_controls or not isinstance(spec, Mapping):
            continue
        raw_pol = spec.get("polarity")
        spec_pol = int(raw_pol) if isinstance(raw_pol, int) and not isinstance(raw_pol, bool) and raw_pol in (-1, 1) else None
        spec_sr = _parse_spec_safe_range(spec)
        if tier == 2:
            # Learned cache entries come from JSON on disk: match strictly via exact normalized
            # parameter-label equality (never evaluate untrusted regexes from plugin_profiles.json).
            raw_pname = spec.get("param_name")
            if not isinstance(raw_pname, str):
                continue
            target_norm = _normalize_param_label(raw_pname)
            if not target_norm:
                continue
            for p in useful:
                if p["norm"] == target_norm:
                    candidates.append((tier, 1.0, -len(p["name"]), -p["index"], sem_key, p, spec_pol, spec_sr))
            continue

        raw_pats = spec.get("patterns")
        patterns: tuple[str, ...]
        if isinstance(raw_pats, (list, tuple)) and raw_pats:
            patterns = tuple(str(x) for x in raw_pats if x)
        else:
            pname = str(spec.get("param_name") or "").strip()
            norm_p = _normalize_param_label(pname)
            patterns = (f"^{re.escape(norm_p)}$",) if norm_p else ()
        if not patterns:
            continue
        excludes = tuple(str(x) for x in (spec.get("exclude") or ()) if x)
        for p in useful:
            norm = p["norm"]
            if excludes and any(_safe_regex_search(ex, norm) for ex in excludes):
                continue
            for rank, pat in enumerate(patterns):
                if _safe_regex_search(pat, norm):
                    conf = max(0.95, round(1.0 - 0.02 * rank, 4))
                    candidates.append((tier, conf, -len(p["name"]), -p["index"], sem_key, p, spec_pol, spec_sr))
                    break


def map_plugin_parameters(
    plugin_name: str,
    params: Sequence[Mapping[str, Any]],
    *,
    use_learned_cache: bool = True,
    base_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Filter wrapper noise and map a plugin's raw parameters into canonical semantic controls.

    Resolution priority:
    1. User live-learned profile cache (`profile_verification="verified_live"`, confidence 1.0,
       only when at least 1 control actually matches from the learned profile).
    2. Curated `PLUGIN_PROFILES` (`"verified_live"` for FL stock plugins in
       `VERIFIED_LIVE_PLUGINS`, else `"curated_unverified_vst"`, confidence 0.95..1.00).
    3. Fuzzy synonym/token auto-matcher (`"heuristic_fuzzy"`, confidence 0.60..0.90).
    """
    pkg = _pkg()
    learned, curated = _resolve_profiles(
        plugin_name, include_learned=use_learned_cache, base_dir=base_dir,
    )

    total_params = len(params)
    filtered_noise = 0
    useful: list[dict[str, Any]] = []
    is_noise_fn = pkg.is_noise_parameter

    for raw in params:
        raw_idx = raw.get("idx", raw.get("index"))
        if raw_idx is None or isinstance(raw_idx, bool):
            filtered_noise += 1
            continue
        pname = str(raw.get("name") or "").strip()
        if is_noise_fn(pname):
            filtered_noise += 1
            continue
        raw_val = raw.get("value", 0.0)
        try:
            val = float(raw_val)
            if not math.isfinite(val):
                val = 0.0
        except (TypeError, ValueError):
            val = 0.0
        display = str(raw.get("display", raw.get("value_string", "")) or "")
        useful.append({
            "index": int(raw_idx),
            "name": pname,
            "norm": _normalize_param_label(pname),
            "tokens": _tokenize_param(pname),
            "value": val,
            "display": display,
        })

    # Candidate tuple: (tier, confidence, -len(name), -index, semantic_key, param_dict, polarity_override, safe_range)
    # tier: 2 = user live-learned, 1 = static curated, 0 = heuristic fuzzy
    candidates: list[tuple[int, float, int, int, str, dict[str, Any], int | None, tuple[float, float] | None]] = []

    if learned is not None:
        _collect_profile_candidates(learned, useful, tier=2, candidates=candidates)

    if curated is not None:
        _collect_profile_candidates(curated, useful, tier=1, candidates=candidates)

    for sem_key, inc_rules, exc_rules, keywords in pkg._FUZZY_SPECS:
        kw_set = set(keywords)
        for p in useful:
            norm = p["norm"]
            if exc_rules and any(_safe_regex_search(ex, norm) for ex in exc_rules):
                continue
            best_conf = 0.0
            for pat, conf in inc_rules:
                if _safe_regex_search(pat, norm):
                    if conf > best_conf:
                        best_conf = conf
            if best_conf == 0.0 and len(kw_set) >= 2:
                overlap = len(kw_set & p["tokens"])
                if overlap >= 2:
                    ratio = overlap / len(kw_set)
                    best_conf = round(0.60 + 0.20 * ratio, 4)
            if best_conf >= 0.60:
                best_conf = min(0.90, best_conf)
                candidates.append((0, best_conf, -len(p["name"]), -p["index"], sem_key, p, None, None))

    # Global highest-priority, highest-confidence greedy assignment preventing duplicate parameter indices.
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    assigned_controls: dict[str, dict[str, Any]] = {}
    used_indices: set[int] = set()
    learned_matched = False
    sem_controls = pkg.SEMANTIC_CONTROLS

    for tier, conf, _neg_len, _neg_idx, sem_key, p, pol_override, sr_override in candidates:
        if sem_key in assigned_controls or p["index"] in used_indices:
            continue
        used_indices.add(p["index"])
        if tier == 2:
            learned_matched = True
        ctrl_polarity = (
            pol_override
            if pol_override is not None
            else int(sem_controls.get(sem_key, {}).get("polarity", 1))
        )
        if sem_key == "stereo_width" and "stereo separation" in p["norm"]:
            ctrl_polarity = -1
        elif sem_key == "saturation" and "saturation threshold" in p["norm"]:
            ctrl_polarity = -1
        ctrl_entry: dict[str, Any] = {
            "index": p["index"],
            "name": p["name"],
            "value": round(p["value"], 6),
            "display": p["display"],
            "confidence": round(conf, 4),
            "polarity": ctrl_polarity,
        }
        if sr_override is not None:
            ctrl_entry["safe_range"] = sr_override
        assigned_controls[sem_key] = ctrl_entry

    if learned is not None and learned_matched:
        profile_matched = True
        profile_name: str | None = str(
            learned.get("canonical_name")
            or (curated["canonical_name"] if curated is not None else _strip_plugin_suffixes(plugin_name))
        )
        profile_verification = "verified_live"
    elif curated is not None:
        profile_matched = True
        profile_name = curated["canonical_name"]
        profile_verification = (
            "verified_live" if profile_name in pkg.VERIFIED_LIVE_PLUGINS else "curated_unverified_vst"
        )
    else:
        profile_matched = False
        profile_name = None
        profile_verification = "heuristic_fuzzy"

    return {
        "plugin": str(plugin_name or "").strip(),
        "profile": profile_name,
        "profile_matched": profile_matched,
        "profile_verification": profile_verification,
        "total_params": total_params,
        "filtered_noise_params": filtered_noise,
        "controls": assigned_controls,
        "unmapped_useful_count": max(0, len(useful) - len(assigned_controls)),
    }
