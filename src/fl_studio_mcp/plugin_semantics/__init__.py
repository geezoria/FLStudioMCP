"""Semantic plugin sound-design ontology, live-learned VST profile cache, and planner.

Maps raw automatable parameter lists from FL Studio generators and mixer FX into a
35-control canonical musical ontology using:
- Wrapper noise filtering (MIDI CC #0..127, aftertouch, pitch bend, blank/placeholder slots)
- Durable user-learned live VST profiles persisted via `state_store` (`"plugin_profiles"`)
- 33 curated plugin profiles (7 FL stock plugins verified live + 26 static curated profiles)
- Fuzzy synonym/token auto-matching for any unknown 3rd-party VST
- Global unique-index conflict resolution and honest `profile_verification` metadata
- 12 relative/bounded musical sound-design macros (+ aliases) and explicit real-unit /
  normalized parameter shaping via `plan_sound_shape`.

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

from ._live_cache import (
    LEARNED_PROFILES_NAMESPACE,
    _compact_plugin_key,
    _normalize_param_label,
    _strip_plugin_suffixes,
    clear_learned_profiles,
    get_learned_profile,
    load_learned_profiles,
    save_learned_profile,
)
from ._matcher import (
    _FUZZY_SPECS,
    _NOISE_PATTERNS,
    _get_curated_profile,
    _tokenize_param,
    get_plugin_profile,
    is_noise_parameter,
    map_plugin_parameters,
)
from ._planner import (
    _control_bounds,
    _validate_display_target,
    plan_sound_shape,
    resolve_macro_name,
)
from ._profiles import (
    MACRO_ALIASES,
    PLUGIN_PROFILES,
    SEMANTIC_CONTROLS,
    SOUND_MACROS,
    VERIFIED_LIVE_PLUGINS,
)

__all__ = [
    "LEARNED_PROFILES_NAMESPACE",
    "MACRO_ALIASES",
    "PLUGIN_PROFILES",
    "SEMANTIC_CONTROLS",
    "SOUND_MACROS",
    "VERIFIED_LIVE_PLUGINS",
    "clear_learned_profiles",
    "get_learned_profile",
    "get_plugin_profile",
    "is_noise_parameter",
    "load_learned_profiles",
    "map_plugin_parameters",
    "plan_sound_shape",
    "resolve_macro_name",
    "save_learned_profile",
    "_FUZZY_SPECS",
    "_NOISE_PATTERNS",
    "_compact_plugin_key",
    "_control_bounds",
    "_get_curated_profile",
    "_normalize_param_label",
    "_strip_plugin_suffixes",
    "_tokenize_param",
    "_validate_display_target",
]
