"""Real LLM & deterministic offline trajectory evaluation harness for fLMCP.

Runs 20 end-to-end producer benchmark trajectories (`TRAJECTORY_SCENARIOS`) across
all 11 compact domain routers (`fl_transport`, `fl_patterns`, `fl_channels`,
`fl_mixer`, `fl_plugins`, `fl_piano_roll`, `fl_playlist`, `fl_compose`,
`fl_audio`, `fl_flp`, `fl_project`) and all 4 discovery tools (`fl_ping`,
`fl_list_toolsets`, `fl_search_tools`, `fl_enable_toolsets`).

Two execution engines share the exact same isolated MCP server harness, compact
`list_tools()` schemas, and objective `verify(ctx)` assertions:
- `run_offline_trajectories`: deterministic multi-turn scripted trajectories via
  in-memory MCP client/server (`Client(build_app())`) in isolated temp workspaces.
- `run_live_llm_trajectories`: real LLM tool-calling loops over stdlib
  `urllib.request` supporting `"anthropic"`, `"openai"`, and `"gemini"`.

Pure standard library plus in-memory MCP client/server. Python 3.10+ compatible.
Heavy audio dependencies are never imported eagerly, and this module never prints
to stdout.
"""

from __future__ import annotations

from ._mock_bridge import (
    _ISOLATED_ENV_KEYS,
    _PROVIDER_API_KEY_ENVS,
    _VALIDATION_ERROR_MARKERS,
    COMPACT_ROUTER_NAMES,
    DEFAULT_PROVIDER_MODELS,
    DISCOVERY_TOOL_NAMES,
    InMemoryMockBridge,
    _drill_chords_and_kicks,
    _env,
    _make_factory_fst,
    _patch_mock_bridge,
    _patched,
    _synth_kick_wav,
    _synth_sibilant_vocal_and_beat,
    _synth_snare_wav,
    _synth_stereo_mix_wav,
    _synth_three_section_pair,
    _write_multitrack_midi,
    _write_pcm16_mono_wav,
    _write_pcm16_stereo_wav,
)
from ._runners import (
    _aggregate_report,
    _compute_call_metrics,
    _http_post_json,
    _run_anthropic_loop,
    _run_gemini_loop,
    _run_openai_loop,
    _run_scenario,
    _select_scenarios,
    _serialize_tool_output,
    _tool_to_dict,
    format_eval_markdown,
    run_live_llm_trajectories,
    run_offline_trajectories,
    strict_exit_code,
)
from ._scenarios import (
    SCENARIO_BY_ID,
    TRAJECTORY_SCENARIOS,
    _patches_18_setup,
)
from ._scenarios_core import (
    TrajectoryContext,
    TrajectoryFailure,
    TrajectoryScenario,
    _check,
    _extract_result_payload,
    _extract_result_text,
    _has_audio_extra,
    _is_validation_error_text,
)

__all__ = [
    "COMPACT_ROUTER_NAMES",
    "DEFAULT_PROVIDER_MODELS",
    "DISCOVERY_TOOL_NAMES",
    "SCENARIO_BY_ID",
    "TRAJECTORY_SCENARIOS",
    "InMemoryMockBridge",
    "TrajectoryContext",
    "TrajectoryFailure",
    "TrajectoryScenario",
    "format_eval_markdown",
    "run_live_llm_trajectories",
    "run_offline_trajectories",
    "strict_exit_code",
    "_ISOLATED_ENV_KEYS",
    "_PROVIDER_API_KEY_ENVS",
    "_VALIDATION_ERROR_MARKERS",
    "_aggregate_report",
    "_check",
    "_compute_call_metrics",
    "_drill_chords_and_kicks",
    "_env",
    "_extract_result_payload",
    "_extract_result_text",
    "_has_audio_extra",
    "_http_post_json",
    "_is_validation_error_text",
    "_make_factory_fst",
    "_patch_mock_bridge",
    "_patched",
    "_patches_18_setup",
    "_run_anthropic_loop",
    "_run_gemini_loop",
    "_run_openai_loop",
    "_run_scenario",
    "_select_scenarios",
    "_serialize_tool_output",
    "_synth_kick_wav",
    "_synth_sibilant_vocal_and_beat",
    "_synth_snare_wav",
    "_synth_stereo_mix_wav",
    "_synth_three_section_pair",
    "_tool_to_dict",
    "_write_multitrack_midi",
    "_write_pcm16_mono_wav",
    "_write_pcm16_stereo_wav",
]
