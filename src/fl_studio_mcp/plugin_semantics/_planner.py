"""Musical macro resolution, display-unit validation, and bounded sound-shape planning.

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

import math
import re
import sys
from typing import Any, Mapping

from ._live_cache import _normalize_param_label


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `plugin_semantics.*` works."""
    return sys.modules[__package__]


def resolve_macro_name(macro: str) -> str:
    """Resolve a macro name or alias into its canonical key in `SOUND_MACROS`."""
    pkg = _pkg()
    macros = pkg.SOUND_MACROS
    aliases = pkg.MACRO_ALIASES
    norm = re.sub(r"[\s\-]+", "_", (macro or "").strip().casefold()).strip("_")
    if norm in macros:
        return norm
    if norm in aliases:
        return aliases[norm]
    valid = ", ".join(sorted(macros))
    raise ValueError(f"Unknown sound macro {macro!r}. Choose from: {valid}")


_DISPLAY_RATIO_RE = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)\s*:\s*(\d+(?:\.\d*)?|\.\d+)$")
_DISPLAY_AMOUNT_RE = re.compile(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-z%]*)$")
_RECOGNIZED_DISPLAY_UNITS: frozenset[str] = frozenset({
    "",
    "hz", "khz",
    "ms", "s", "sec", "secs", "seconds",
    "db", "dbfs",
    "%",
    "st", "semitone", "semitones", "cent", "cents", "ct",
    "ratio", "x",
    "bpm", "voices",
})


def _validate_display_target(ctrl_key: str, text: str) -> str:
    """Validate a real-unit display string (finite number + recognized unit or A:B ratio)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Control {ctrl_key!r} display value cannot be empty")
    norm = cleaned.lower().replace("−", "-").replace(",", ".")
    rm = _DISPLAY_RATIO_RE.fullmatch(norm)
    if rm is not None:
        left = float(rm.group(1))
        right = float(rm.group(2))
        if not (math.isfinite(left) and math.isfinite(right)) or right == 0.0:
            raise ValueError(
                f"Control {ctrl_key!r} ratio target {cleaned!r} must have a finite non-zero denominator"
            )
        return cleaned
    am = _DISPLAY_AMOUNT_RE.fullmatch(norm)
    if am is None:
        raise ValueError(
            f"Control {ctrl_key!r} display target {cleaned!r} must be a finite number with an optional "
            "recognized unit (e.g. '80 Hz', '2.4 s', '-6 dB', '35%') or A:B ratio (e.g. '4:1')"
        )
    num = float(am.group(1))
    unit = am.group(2)
    if not math.isfinite(num):
        raise ValueError(f"Control {ctrl_key!r} display target {cleaned!r} must be finite")
    if unit not in _RECOGNIZED_DISPLAY_UNITS:
        raise ValueError(
            f"Control {ctrl_key!r} has unrecognized unit {unit!r} in display target {cleaned!r}"
        )
    return cleaned


def _control_bounds(
    profile: dict[str, Any] | None,
    ctrl_key: str,
    control_info: Mapping[str, Any] | None = None,
) -> tuple[int, float, float]:
    """Return `(polarity, safe_lo, safe_hi)` for a semantic control."""
    base = _pkg().SEMANTIC_CONTROLS.get(ctrl_key, {})
    polarity = int(base.get("polarity", 1))
    lo, hi = base.get("safe_range", (0.0, 1.0))
    if profile is not None:
        prof_ctrl = (profile.get("controls") or {}).get(ctrl_key)
        if isinstance(prof_ctrl, Mapping):
            raw_prof_pol = prof_ctrl.get("polarity")
            if isinstance(raw_prof_pol, int) and not isinstance(raw_prof_pol, bool) and raw_prof_pol in (-1, 1):
                polarity = raw_prof_pol
            raw_sr = prof_ctrl.get("safe_range")
            if isinstance(raw_sr, (list, tuple)) and len(raw_sr) == 2:
                try:
                    s_lo, s_hi = float(raw_sr[0]), float(raw_sr[1])
                    if math.isfinite(s_lo) and math.isfinite(s_hi):
                        lo, hi = (s_lo, s_hi) if s_lo <= s_hi else (s_hi, s_lo)
                except (TypeError, ValueError):
                    pass
    if control_info is not None:
        raw_pol = control_info.get("polarity")
        if isinstance(raw_pol, int) and not isinstance(raw_pol, bool) and raw_pol in (-1, 1):
            polarity = raw_pol
        elif ctrl_key == "stereo_width" and "stereo separation" in _normalize_param_label(str(control_info.get("name") or "")):
            polarity = -1
    eff_lo = max(0.0, min(1.0, float(lo)))
    eff_hi = max(eff_lo, min(1.0, float(hi)))
    return polarity, eff_lo, eff_hi


def plan_sound_shape(
    semantic_map: Mapping[str, Any],
    *,
    controls: Mapping[str, float | int | str] | None = None,
    macro: str | None = None,
    intensity: float = 0.5,
) -> dict[str, Any]:
    """Compute bounded parameter changes from a semantic `macro` and/or explicit `controls`.

    - `intensity` is clamped to `0.0..1.0` and scales relative macro deltas / toward-goal steps
      from each control's current normalized value.
    - Explicit `controls` accept normalized `float` (`0.0..1.0`, clamped, `mode="normalized"`)
      or real-unit display strings (e.g. `"80 Hz"`, `"2.4 s"`, `"-6 dB"`, `mode="display"`),
      and take precedence over any macro delta targeting the same control.
    - Reports explicit `changes`, `skipped_controls` (valid semantic keys not mapped on this
      plugin), and `unknown_controls` (keys not in `SEMANTIC_CONTROLS`).
    """
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)) or not math.isfinite(float(intensity)):
        raise ValueError(f"intensity must be a finite number between 0.0 and 1.0, got {intensity!r}")
    eff_intensity = max(0.0, min(1.0, float(intensity)))

    if not macro and not controls:
        raise ValueError("Provide `macro` and/or `controls` to shape sound")

    pkg = _pkg()
    mapped_controls: Mapping[str, Mapping[str, Any]] = semantic_map.get("controls") or {}
    profile_name = semantic_map.get("profile")
    plugin_label = str(semantic_map.get("plugin") or "").strip()
    curated_profile = pkg.PLUGIN_PROFILES.get(str(profile_name)) if profile_name else None
    learned_lookup = str(profile_name or plugin_label).strip()
    learned_profile = pkg.get_learned_profile(learned_lookup) if learned_lookup else None
    if learned_profile is None and plugin_label and plugin_label != learned_lookup:
        learned_profile = pkg.get_learned_profile(plugin_label)

    if learned_profile is not None and curated_profile is not None:
        merged_controls = dict(curated_profile.get("controls") or {})
        merged_controls.update(learned_profile.get("controls") or {})
        profile: dict[str, Any] | None = {**curated_profile, **learned_profile, "controls": merged_controls}
    elif learned_profile is not None:
        profile = learned_profile
    else:
        profile = curated_profile

    planned_by_control: dict[str, dict[str, Any]] = {}
    skipped: set[str] = set()
    unknown: set[str] = set()

    canonical_macro: str | None = None
    if macro is not None and str(macro).strip():
        canonical_macro = pkg.resolve_macro_name(str(macro))
        recipe = pkg.SOUND_MACROS[canonical_macro]
        mode = recipe["mode"]
        entries: dict[str, float] = recipe["deltas"] if mode == "relative" else recipe["targets"]

        for ctrl_key, raw_spec in entries.items():
            if ctrl_key not in mapped_controls:
                skipped.add(ctrl_key)
                continue
            info = mapped_controls[ctrl_key]
            cur = max(0.0, min(1.0, float(info.get("value", 0.0))))
            polarity, lo, hi = pkg._control_bounds(profile, ctrl_key, info)
            if mode == "relative":
                raw_target = cur + float(raw_spec) * polarity * eff_intensity
            else:
                goal = float(raw_spec)
                if polarity < 0:
                    goal = 1.0 - goal
                raw_target = cur + (goal - cur) * eff_intensity
            clamped_target = max(lo, min(hi, raw_target))
            was_clamped = not math.isclose(clamped_target, raw_target, abs_tol=1e-9)
            if abs(clamped_target - cur) < 1e-4:
                continue
            planned_by_control[ctrl_key] = {
                "control": ctrl_key,
                "index": int(info["index"]),
                "name": str(info["name"]),
                "mode": "normalized",
                "before": round(cur, 6),
                "before_display": str(info.get("display", "") or ""),
                "target": round(clamped_target, 6),
                "delta": round(clamped_target - cur, 6),
                "clamped": was_clamped,
                "source": f"macro:{canonical_macro}",
            }

    if controls is not None:
        if not isinstance(controls, Mapping):
            raise ValueError("`controls` must be a mapping of semantic control names to target values")
        for raw_key, raw_val in controls.items():
            ctrl_key = re.sub(r"[\s\-]+", "_", str(raw_key).strip().casefold()).strip("_")
            if ctrl_key not in pkg.SEMANTIC_CONTROLS:
                unknown.add(str(raw_key).strip() or ctrl_key)
                continue
            if isinstance(raw_val, str):
                validated_text = pkg._validate_display_target(ctrl_key, raw_val)
            elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                fval = float(raw_val)
                if not math.isfinite(fval):
                    raise ValueError(f"Control {ctrl_key!r} value must be finite, got {raw_val!r}")
                validated_text = None
            else:
                raise ValueError(
                    f"Control {ctrl_key!r} value must be a float (0.0..1.0) or unit string (e.g. '80 Hz'), "
                    f"got {type(raw_val).__name__}"
                )
            if ctrl_key not in mapped_controls:
                skipped.add(ctrl_key)
                continue
            info = mapped_controls[ctrl_key]
            cur = max(0.0, min(1.0, float(info.get("value", 0.0))))

            if validated_text is not None:
                planned_by_control[ctrl_key] = {
                    "control": ctrl_key,
                    "index": int(info["index"]),
                    "name": str(info["name"]),
                    "mode": "display",
                    "before": round(cur, 6),
                    "before_display": str(info.get("display", "") or ""),
                    "target": validated_text,
                    "delta": None,
                    "clamped": False,
                    "source": "control",
                }
            else:
                fval = float(raw_val)
                clamped_val = max(0.0, min(1.0, fval))
                planned_by_control[ctrl_key] = {
                    "control": ctrl_key,
                    "index": int(info["index"]),
                    "name": str(info["name"]),
                    "mode": "normalized",
                    "before": round(cur, 6),
                    "before_display": str(info.get("display", "") or ""),
                    "target": round(clamped_val, 6),
                    "delta": round(clamped_val - cur, 6),
                    "clamped": not math.isclose(clamped_val, fval, abs_tol=1e-9),
                    "source": "control",
                }

    changes = list(planned_by_control.values())
    return {
        "ok": True,
        "plugin": str(semantic_map.get("plugin") or ""),
        "profile": profile_name,
        "profile_matched": bool(semantic_map.get("profile_matched")),
        "macro": canonical_macro,
        "intensity": round(eff_intensity, 4),
        "changes": changes,
        "skipped_controls": sorted(skipped),
        "unknown_controls": sorted(unknown),
    }
