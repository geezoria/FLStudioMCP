"""Mixer: track volume/pan/mute/solo/arm/name/color/stereo-sep/routes/FX slots."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from ... import (
    closed_loop_mix,
    ears_pro,
    fx_chains,
    fx_intents,
    live_audio,
    mcp_ux,
    mix_balance,
    mix_converge,
    mix_doctor,
    mix_macros,
    mix_session,
    musical_critique,
    session_console,
    vocal_engine,
)
from ...bridge_client import get_client
from .._meta import ToolRegistrar
from . import _ai_mix, _core, _diagnostics, _fx_eq, _helpers, _vocal
from ._core import (
    _BULK_ATOMS,
    _BULK_REPEATS,
    _PREFLIGHT_BULK_PATTERN,
    _BulkMatcher,
    _active_insert,
    _bulk_match,
    _bulk_subpattern,
    _compile_bulk_pattern,
    _compile_fixed_sub,
    _default_name,
    _destinations,
    _edit,
    _expand_bulk_branches,
    _make_bulk_branch_matcher,
    _organize_plan,
    _regex_compiler,
    _regex_parser,
    _run_edits,
    _solo_audible,
    _strip_bulk_groups,
    _verify_layout,
)
from ._diagnostics import _compare_masking_impl
from ._fx_eq import (
    EQ2_WIDTH_NOTE,
    _EQ2_SHAPES,
    _READBACK_NUMBER,
    _apply_eq2_limiter_plan,
    _eq2_limiter_slots,
    _parse_display,
    _read_eq2_limiter_state,
)
from ._helpers import (
    AUDIO_EXTRA_HINT,
    METER_SETTLE,
    PEAK_SAMPLE_INTERVAL,
    _AUDIO_PREVIEW_MAX_FILES,
    _DeferredRegistrar,
    _audio_deps_error,
    _audio_preview_dir,
    _call_batch_checked,
    _capture_live_section,
    _confirm_destructive_action,
    _decode_float32_wav_stdlib,
    _is_pcm16_wav,
    _load_live_memory_roles,
    _make_balance_progress_cb,
    _prune_audio_previews,
    _restore_solo_mute,
    _retain_audio_preview,
    _retain_mixed_audio_preview,
    _section,
    _stage_preset,
    _watch_peaks,
    _wav_bytes_sampwidth,
    _write_pcm16_wav_bytes,
)

log = logging.getLogger(__name__)

# Canonical 52-tool registration order matching the modularized tools/mixer package.
_TOOL_ORDER: tuple[str, ...] = (
    "mixer_count",
    "mixer_track_info",
    "mixer_all_tracks",
    "mixer_set_volume",
    "mixer_set_pan",
    "mixer_mute",
    "mixer_solo",
    "mixer_arm",
    "mixer_set_name",
    "mixer_set_color",
    "mixer_bulk",
    "mixer_organize",
    "mixer_set_stereo_separation",
    "mixer_set_send_level",
    "mixer_route",
    "mixer_fx_slots",
    "mixer_set_slot",
    "mixer_set_slots_enabled",
    "mixer_load_effect",
    "mixer_peaks",
    "mixer_set_volume_db",
    "mixer_peak_watch",
    "mixer_diagnose",
    "mixer_select",
    "mixer_get_eq",
    "mixer_set_eq_band",
    "mixer_link_to_channel",
    "mix_checkpoint_save",
    "mix_checkpoint_delete",
    "mix_checkpoint_list",
    "mix_checkpoint_diff",
    "mix_checkpoint_restore",
    "mixer_gain_stage",
    "mixer_list_intents",
    "mixer_apply_intent",
    "mixer_list_chains",
    "mixer_apply_chain",
    "mixer_listen",
    "mixer_compare_masking",
    "mixer_setup_sidechain",
    "mixer_setup_send",
    "mixer_auto_fix",
    "mixer_auto_match_reference",
    "mixer_auto_unmask",
    "mixer_fit_eq2_master",
    "mixer_analyze_sections",
    "mixer_balance",
    "mixer_bounce_stems",
    "mixer_vocal_chain",
    "mixer_vocal_balance",
    "mixer_critique_mix",
    "mixer_converge_mix",
    "mixer_match_reference",
)


def register(tools: ToolRegistrar, describe_toolsets=None) -> None:
    """Register all 53 mixer tools in their exact canonical order."""
    refs: dict[str, Callable[..., Any]] = {}
    collector = _DeferredRegistrar(refs=refs)
    _core.register(collector, refs=refs)
    _fx_eq.register(collector, refs=refs)
    _diagnostics.register(collector, describe_toolsets=describe_toolsets, refs=refs)
    _ai_mix.register(collector, refs=refs)
    _vocal.register(collector, refs=refs)

    collected = collector.entries
    expected = set(_TOOL_ORDER)
    actual = set(collected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"Mixer tool registration mismatch: missing={missing!r}, extra={extra!r}")

    for name in _TOOL_ORDER:
        kind, args, kwargs, fn = collected[name]
        getattr(tools, kind)(*args, **kwargs)(fn)


__all__ = [
    "AUDIO_EXTRA_HINT",
    "EQ2_WIDTH_NOTE",
    "METER_SETTLE",
    "PEAK_SAMPLE_INTERVAL",
    "_AUDIO_PREVIEW_MAX_FILES",
    "_BULK_ATOMS",
    "_BULK_REPEATS",
    "_BulkMatcher",
    "_EQ2_SHAPES",
    "_PREFLIGHT_BULK_PATTERN",
    "_READBACK_NUMBER",
    "_TOOL_ORDER",
    "_active_insert",
    "_ai_mix",
    "_apply_eq2_limiter_plan",
    "_audio_deps_error",
    "_audio_preview_dir",
    "_bulk_match",
    "_bulk_subpattern",
    "_call_batch_checked",
    "_capture_live_section",
    "_compare_masking_impl",
    "_compile_bulk_pattern",
    "_compile_fixed_sub",
    "_confirm_destructive_action",
    "_core",
    "_decode_float32_wav_stdlib",
    "_default_name",
    "_destinations",
    "_diagnostics",
    "_edit",
    "_eq2_limiter_slots",
    "_expand_bulk_branches",
    "_fx_eq",
    "_helpers",
    "_is_pcm16_wav",
    "_load_live_memory_roles",
    "_make_balance_progress_cb",
    "_make_bulk_branch_matcher",
    "_organize_plan",
    "_parse_display",
    "_prune_audio_previews",
    "_read_eq2_limiter_state",
    "_regex_compiler",
    "_regex_parser",
    "_restore_solo_mute",
    "_retain_audio_preview",
    "_retain_mixed_audio_preview",
    "_run_edits",
    "_section",
    "_solo_audible",
    "_stage_preset",
    "_strip_bulk_groups",
    "_verify_layout",
    "_vocal",
    "_watch_peaks",
    "_wav_bytes_sampwidth",
    "_write_pcm16_wav_bytes",
    "closed_loop_mix",
    "ears_pro",
    "fx_chains",
    "fx_intents",
    "get_client",
    "live_audio",
    "log",
    "mcp_ux",
    "mix_balance",
    "mix_converge",
    "mix_doctor",
    "mix_macros",
    "mix_session",
    "musical_critique",
    "register",
    "session_console",
    "time",
    "vocal_engine",
]
