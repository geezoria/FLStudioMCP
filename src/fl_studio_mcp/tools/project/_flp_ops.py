"""Offline FLP inspection, auditing, diffing, building, arranging, automation,
MIDI-to-FLP compilation, blueprint song arrangement, and Live <-> Offline sync tools."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from ._helpers import _mod, _pkg


def _safe_record_preview_meters(pkg: Any, audit: Any) -> None:
    """Push preview audit loudness/peak/correlation into Session Console meters (best-effort)."""
    if not isinstance(audit, dict) or audit.get("silent"):
        return
    try:
        tp = audit.get("true_peak_dbtp")
        pkg.session_console.record_meters({
            "integrated_lufs": audit.get("integrated_lufs"),
            "true_peak_dbtp": tp if tp is not None else audit.get("peak_dbfs"),
            "correlation": audit.get("stereo_correlation"),
        })
    except Exception:  # noqa: BLE001 - telemetry must never break preview tools
        pass


def _safe_record_delivery_compliance(pkg: Any, res: Any) -> None:
    """Push Delivery Pack compliance & loudness telemetry into Session Console (best-effort)."""
    if not isinstance(res, dict) or not res.get("ok"):
        return
    comp = res.get("delivery_compliance")
    if not isinstance(comp, dict):
        return
    try:
        payload = dict(comp)
        audio = res.get("audio_metrics")
        if isinstance(audio, dict):
            for key in (
                "integrated_lufs",
                "true_peak_dbtp",
                "lra_lu",
                "correlation",
                "low_end_correlation",
                "mono_loss_db",
                "low_end_mono_loss_db",
                "dc_offset",
            ):
                if key not in payload and audio.get(key) is not None:
                    payload[key] = audio[key]
        fn = getattr(pkg.session_console, "record_delivery_compliance", None)
        if callable(fn):
            fn(payload)
    except Exception:  # noqa: BLE001 - telemetry must never break delivery pack export
        pass


def _summarize_inspect_patterns(
    res: dict[str, Any],
    *,
    include_notes: bool,
    pattern_index: int | None,
    include_clips: bool = False,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Strip raw `notes` arrays and summarize large (>60) clip arrays unless requested."""
    return _mod("flp_builder").summarize_inspect_flp(
        res,
        path=path,
        include_notes=include_notes,
        pattern_index=pattern_index,
        include_clips=include_clips,
    )


def register(tools: Any) -> None:
    """Register the 10 offline FLP inspection, preview, beat-sketch, build, MIDI, automation, and arrangement tools."""

    @tools.read("Inspect Saved FL Studio Project")
    def project_inspect_flp(
        path: Annotated[str, Field(description="Absolute or relative filesystem path to an existing saved `.flp` project file.")],
        include_notes: Annotated[bool, Field(description="If False (default), strip raw `notes` arrays from `patterns[*]` and return concise summaries (`note_count`, `channels_used`, `pitch_range`, `length_bars`); set True for all notes.")] = False,
        pattern_index: Annotated[int | None, Field(description="Optional 1-based pattern index to return full `notes` for while keeping all other patterns summarized.")] = None,
        include_clips: Annotated[bool, Field(description="If False (default), summarize `arrangements[*].clips` when total clips exceed 60 (`clip_count`, `clips_omitted`, `clips_by_track`, `clips_by_pattern`, `sample_clips` [first 12]); set True for every clip.")] = False,
    ) -> dict[str, Any]:
        """Parse a saved `.flp` project file offline without requiring FL Studio to be open.

        Returns PPQ, tempo, channels and sample paths, pattern summaries (or full notes
        when `include_notes=True` or `pattern_index` is specified), mixer track names,
        arrangements, numbered Playlist tracks, clip summaries (or full placements with
        `include_clips=True`), and marker tick positions. Use `project_snapshot` instead
        for live unsaved FL Studio state.
        """
        if not isinstance(include_notes, bool):
            raise ValueError(f"include_notes must be true or false, got {include_notes!r}")
        if not isinstance(include_clips, bool):
            raise ValueError(f"include_clips must be true or false, got {include_clips!r}")
        if pattern_index is not None and (isinstance(pattern_index, bool) or not isinstance(pattern_index, int) or pattern_index < 1):
            raise ValueError(f"pattern_index must be a 1-based integer >= 1, got {pattern_index!r}")
        _pkg().path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        res = _mod("flp_parser").inspect_flp(path)
        return _summarize_inspect_patterns(
            res, include_notes=include_notes, pattern_index=pattern_index, include_clips=include_clips, path=path,
        )

    @tools.read("Audit Saved FLP Project Assets")
    def project_audit_flp(
        path: Annotated[str, Field(description="Absolute or relative path to a saved `.flp` project file to audit offline.")],
        search_dirs: Annotated[list[str] | None, Field(description="Optional list of extra sample/plugin library directories to check when resolving stored paths by filename.")] = None,
    ) -> dict[str, Any]:
        """Audit a saved `.flp` project offline for missing sample WAVs, missing wrapped VST paths, unrouted channels, and unused patterns.

        Expands FL Studio path macros (`%FLStudioFactoryData%`, `%FLStudioUserData%`, `%Data%`)
        and searches the project folder plus optional `search_dirs`. Useful before sharing,
        archiving, or running `project_render`. Runs locally without FL Studio open.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        pkg._guard_path_list(search_dirs, mode="read", purpose="search directory")
        return _mod("flp_writer").audit_flp(path, search_dirs=search_dirs)

    @tools.read("Diff Two Saved FLP Projects")
    def project_diff_flp(
        path_a: Annotated[str, Field(description="Baseline saved `.flp` project file path (`before`).")],
        path_b: Annotated[str, Field(description="Comparison saved `.flp` project file path (`after`).")],
    ) -> dict[str, Any]:
        """Compare metadata, tempo, channels, sample/plugin paths, mixer track names, patterns, and Playlist arrangements between two saved `.flp` files.

        Use to review structural differences between project revisions or to verify changes
        produced by `project_flp_arrange`. Runs offline without opening FL Studio.
        """
        pg = _pkg().path_guard
        pg.guard_path(path_a, mode="read", purpose="project", allow_missing=True)
        pg.guard_path(path_b, mode="read", purpose="project", allow_missing=True)
        return _mod("flp_writer").diff_flp(path_a, path_b)

    @tools.write("Arrange Playlist in Saved FLP", destructive=True)
    def project_flp_arrange(
        source_path: Annotated[str, Field(description="Path to an existing saved `.flp` project file (read-only input; never overwritten in place).")],
        output_path: Annotated[str | None, Field(description="Destination `.flp` path for the patched copy (must differ from `source_path`). Omit to write `<stem>_arranged.flp` beside the source.")] = None,
        placements: Annotated[list[dict[str, Any]] | None, Field(description="List of pattern clip objects: `pattern` (1-based int), `track` (1-based Playlist lane, default 1), `start_bar` (1-based float) or `position_ticks`, `length_bars` or `length_ticks`, plus optional `repeat` (1–512) and `step_bars`/`step_ticks`.")] = None,
        markers: Annotated[list[dict[str, Any]] | None, Field(description="Optional list of timeline markers: `name` (str), `bar` (1-based float) or `position_ticks`, plus optional time-signature `numerator` (1–32) and `denominator` (power of 2).")] = None,
        track_names: Annotated[dict[str, str] | None, Field(description="Optional mapping of 1-based Playlist track index string (e.g. `'1'`) to replacement track label.")] = None,
        arrangement_index: Annotated[int, Field(description="0-based arrangement index to patch inside the `.flp` (default 0, the primary arrangement).")] = 0,
        beats_per_bar: Annotated[float | None, Field(description="Quarter-note beats per bar used when converting `start_bar`/`length_bars`/`bar` into project ticks. Omit (`None`, default) to auto-derive from `source_path`'s `time_signature` (e.g. 3.5 for 7/8, 4.0 for 4/4).")] = None,
        replace_clips: Annotated[bool, Field(description="If True, replace existing clips in the target arrangement with `placements`; False (default) appends to existing clips.")] = False,
        overwrite: Annotated[bool, Field(description="If True, allow replacing an existing `output_path` file (still refuses overwriting `source_path`). Default False.")] = False,
        dry_run: Annotated[bool, Field(description="If True (default), validate and round-trip verify the patched `.flp` in memory without writing to disk; set False to publish atomically.")] = True,
    ) -> dict[str, Any]:
        """Place pattern clips, timeline markers, and Playlist track names offline in a copy of a saved `.flp` project (copy-on-write).

        Workaround for FL Studio's live scripting API inability to place Playlist clips.
        Preserves every untouched FL event (including plugin wrapper states and FL 26 extended
        events) byte-for-byte, clones existing pattern clip metadata when available, and
        re-parses the rebuilt binary before saving atomically. Always preview with `dry_run=True`
        first, then open the generated `.flp` in FL Studio.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(source_path, mode="read", purpose="source project", allow_missing=True)
        output_path = pkg._guard_optional_path(output_path, mode="write", purpose="output project")
        eff_bpb = _mod("flp_builder").resolve_arrange_beats_per_bar(source_path, beats_per_bar)
        res = _mod("flp_writer").arrange_flp(
            source_path, output_path, placements=placements, markers=markers,
            track_names=track_names, arrangement_index=arrangement_index,
            beats_per_bar=eff_bpb, replace_clips=replace_clips,
            overwrite=overwrite, dry_run=dry_run,
        )
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            out = res.get("output_path") or res.get("path") or output_path
            pkg._safe_record_disk_commit(out, summary="Arranged FLP playlist", source="flp_arrange")
        return res

    @tools.write("Compile or Enrich FLP Project Offline", destructive=True)
    def project_flp_build(
        output_path: Annotated[str, Field(description="Destination `.flp` file path to write (must end with `.flp` and differ from `source_path` if supplied).")],
        source_path: Annotated[str | None, Field(description="Optional existing `.flp` project to enrich copy-on-write (preserving untouched chunks verbatim). Omit to compile a brand-new standalone FL Studio 26 `.flp` from scratch.")] = None,
        tempo: Annotated[float | None, Field(description="Project tempo in BPM (10–999; default 128.0 when compiling from scratch, or preserve source tempo when enriching).")] = None,
        title: Annotated[str | None, Field(description="Optional project title metadata written into the `.flp`.")] = None,
        author: Annotated[str | None, Field(description="Optional project author metadata written into the `.flp`.")] = None,
        genre: Annotated[str | None, Field(description="Optional project genre metadata written into the `.flp`.")] = None,
        channels: Annotated[list[dict[str, Any]] | None, Field(description="List of Channel Rack channel specs to add: `name`, `kind` ('sampler'|'generator'|'audio_clip'|'automation_clip'), optional `sample_path` (local WAV path), `plugin` (e.g. '3x Osc', 'FLEX', 'Sytrus', 'FPC'), Patch Mine `patch_path` / `patch_graft` / `patch_id` (real `.fst`/`.flp` binary state; pass `patch_channel_index` or alias `channel_index` for multi-channel `.flp` sources; fresh builds auto-bump FL version for FL 25/26 grafts), `points` (for `automation_clip`), `mixer_track` (0..500), and `color` ('#RRGGBB' or named color).")] = None,
        patterns: Annotated[list[dict[str, Any]] | None, Field(description="List of pattern specs with real binary notes: `index` (1-based), optional `name`, and `notes` list (`channel` 0-based, `midi` 0..127, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `velocity`, `pan`, `color`, `slide`, `porta`, `muted`).")] = None,
        sections: Annotated[list[dict[str, Any]] | None, Field(description="Optional high-level song arrangement sections (e.g. `[{'name': 'Intro', 'bars': 8, 'patterns': [1, 2]}, {'name': 'Drop', 'bars': 16, 'patterns': [1, 2, 3]}]`) automatically expanded into stacked Playlist clips and timeline markers.")] = None,
        placements: Annotated[list[dict[str, Any]] | None, Field(description="Optional explicit Playlist pattern clip placements (`pattern`, `track`, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `repeat`, `step_bars`).")] = None,
        markers: Annotated[list[dict[str, Any]] | None, Field(description="Optional explicit Playlist timeline markers (`name`, `bar`/`position_ticks`, optional `numerator`/`denominator`).")] = None,
        track_names: Annotated[dict[str, str] | None, Field(description="Optional mapping of 1-based Playlist lane index strings (e.g. `'1'`) to labels.")] = None,
        mixer_tracks: Annotated[dict[str, str | dict[str, Any]] | None, Field(description="Optional mapping of 0-based Mixer track index strings to track names (`'1': 'Kick'`) and/or `{name?, volume?, volume_db?, pan?, stereo_sep?, mute?}` dicts (applies `ev 204` names, `ev 225` params, and `ev 236` mute bit on both fresh builds and existing `.flp` enrichment).")] = None,
        mixer_chains: Annotated[dict[str, Any] | None, Field(description="Optional mapping of 0-based Mixer track index strings (e.g. `'0'` for Master, `'1'` for Insert 1) to a mixer preset `.fst`/`.flp` path, `{patch_id}`, a Patch Mine `extract_mixer_chain_graft` dict, or `{patch_path, source_mixer_track?, allow_newer?}` to graft full FX chains and `ev 225` plugin states.")] = None,
        beats_per_bar: Annotated[float | None, Field(description="Quarter-note beats per bar used to convert bar coordinates into ticks. Omit for 4.0 (4/4), or for the bar length of `time_sig_num`/`time_sig_den` when given (7/8 → 3.5).")] = None,
        replace_clips: Annotated[bool, Field(description="When enriching `source_path`, set True to replace existing Playlist clips instead of appending (default False).")] = False,
        overwrite: Annotated[bool, Field(description="If True, allow replacing an existing `output_path` (still refuses overwriting `source_path`). Default False.")] = False,
        dry_run: Annotated[bool, Field(description="If True (default), compile and round-trip verify the `.flp` in memory without writing to disk; set False to write atomically.")] = True,
        mixer_routes: Annotated[list[dict[str, Any]] | None, Field(description="Optional Mixer routing edits: `[{src, dst, enabled?=True, level?, sidechain?=False}]` with 0-based Mixer track numbers (src 1..500, dst 0 = Master). `level` is a linear send level (0.8 = unity); `sidechain=True` routes at level 0 (sidechain-only); `enabled=False` removes the route. Master can't route out and feedback loops are refused.")] = None,
        time_sig_num: Annotated[int | None, Field(description="Optional project time-signature numerator (1–16). Overrides the meter derived from `beats_per_bar`; bars are then counted in this meter.")] = None,
        time_sig_den: Annotated[int | None, Field(description="Optional project time-signature denominator (2, 4, 8 or 16). E.g. 7/8 → `time_sig_num=7, time_sig_den=8`.")] = None,
        replace_patterns: Annotated[list[dict[str, Any]] | None, Field(description="When enriching `source_path`: rewrite existing patterns in place, `[{index (1-based), notes?, name?}]`. `notes` uses the same fields as `patterns[].notes` and replaces every note (an empty list clears the pattern).")] = None,
        auto_graft_factory: Annotated[bool, Field(description="If True (default), bare `kind='generator'` channels with a `plugin` name automatically graft an installed FL Studio factory `.fst` preset state when available so the compiled `.flp` plays audibly out of the box.")] = True,
    ) -> dict[str, Any]:
        """Compile a complete FL Studio `.flp` project from scratch or enrich an existing `.flp` copy-on-write with channels, local WAV samples, binary pattern notes, mixer routing, and multi-section Playlist arrangements.

        Breaks past FL Studio's two biggest live scripting API limits (no live instrument/sample
        loading and no live Playlist clip placement). Encodes exact 24-byte `FL_PatternNotes`
        (event 224) records, Sampler/Generator channels, and tiled song `sections` into a
        round-trip verified `.flp` binary. Use `project_flp_arrange` when only patching clips/
        markers in an existing file. Always preview with `dry_run=True` first, then open the
        generated `.flp` in FL Studio or render offline via `project_render`.

        Also sets odd meters (`time_sig_num`/`time_sig_den`, e.g. 7/8), writes Mixer routing
        and sidechain sends (`mixer_routes`) and rewrites existing patterns in place
        (`replace_patterns`).
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        source_path = pkg._guard_optional_path(source_path, mode="read", purpose="source project")
        pkg._guard_channel_specs(channels)
        pkg._guard_mixer_chains(mixer_chains)
        res = _mod("flp_builder").build_flp(
            output_path, source_path=source_path, tempo=tempo, title=title, author=author,
            genre=genre, channels=channels, patterns=patterns, sections=sections,
            placements=placements, markers=markers, track_names=track_names,
            mixer_tracks=mixer_tracks, mixer_chains=mixer_chains, beats_per_bar=beats_per_bar,
            replace_clips=replace_clips, overwrite=overwrite, dry_run=dry_run,
            mixer_routes=mixer_routes, time_sig_num=time_sig_num, time_sig_den=time_sig_den,
            replace_patterns=replace_patterns, auto_graft_factory=auto_graft_factory,
        )
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            out = res.get("output_path") or res.get("path") or output_path
            summary = f"Built FLP ({title})" if title else "Built FLP project"
            pkg._safe_record_disk_commit(out, summary=summary, source="flp_build")
        return res

    @tools.write("Add FLP Automation Clip", destructive=True)
    def project_flp_add_automation(
        source_path: Annotated[str, Field(description="Existing saved `.flp` to copy from (never modified).")],
        output_path: Annotated[str, Field(description="Destination `.flp` path; must differ from `source_path`.")],
        name: Annotated[str, Field(description="Automation Clip channel name shown in the Channel Rack and Playlist (e.g. 'Filter Sweep').")],
        points: Annotated[list[dict[str, Any]] | None, Field(description="Explicit envelope points in time order: `{value 0..1, bar|time_bars (0-based bars from clip start) or position_beats, tension -1..1 optional, mode optional}`. Omit when using `curve_preset`.")] = None,
        curve_preset: Annotated[
            Literal["sidechain_duck", "trance_gate", "lfo_pump", "buildup_sweep", "vocal_throw"] | None,
            Field(description="Optional rhythmic automation preset generating `points` automatically: `'sidechain_duck'`, `'trance_gate'`, `'lfo_pump'`, `'buildup_sweep'`, or `'vocal_throw'`."),
        ] = None,
        curve_params: Annotated[dict[str, Any] | None, Field(description="Optional preset parameters: sidechain_duck {pattern='4x4'|'dnb_2step'|'half_time'|'custom_beats', depth=0.85, attack_bars=0.015, release_bars=0.18, tension=-0.35, beats?, ceiling=1.0}; trance_gate {step_pattern='1011011010110101', step_bars=0.0625, depth=0.9, smooth=0.08, ceiling=1.0}; lfo_pump {shape='sine'|'saw_up'|'saw_down'|'triangle'|'square', rate_bars=0.25, rate_end_bars?, depth=0.8, center=0.5, phase=0.0}; buildup_sweep {cutout_beats=1.0, start_val=0.1, peak_val=0.95, drop_val=0.1, tension=0.35}; vocal_throw {phrases?, send_level=0.75, tail_bars=0.35, attack_bars=0.04, pre_cut_bars=0.03, floor=0.0}.")] = None,
        bars: Annotated[float | None, Field(description="Optional clip length in bars when using `curve_preset` (default preset length if omitted).")] = None,
        start_bar: Annotated[float, Field(description="1-based Playlist bar where the clip starts (default 1.0).")] = 1.0,
        track: Annotated[int, Field(description="1-based Playlist track for the clip (default 1).")] = 1,
        beats_per_bar: Annotated[float | None, Field(description="Quarter-note beats per bar for bar-to-tick conversion. Omit (`None`, default) to auto-derive from `source_path`'s `time_signature` (e.g. 3.5 for 7/8, 4.0 for 4/4).")] = None,
        overwrite: Annotated[bool, Field(description="If True, replace an existing `output_path`; False (default) refuses.")] = False,
        dry_run: Annotated[bool, Field(description="If True (default), build and round-trip verify in memory without writing; set False to write `output_path`.")] = True,
        target: Annotated[
            dict[str, Any] | None,
            Field(description=(
                "Optional parameter to link the clip to (written as FL's `ev 227` controller link). "
                "`kind` is one of: mixer_volume, mixer_pan, mixer_stereo_sep, mixer_hpf {track 0..}; mixer_send "
                "{track, dst}; slot_mix, slot_mute {track, slot 0-based}; plugin_param {track, slot, param} "
                "or {channel, param}; channel_plugin_param {channel, param}; channel_volume, channel_pan, "
                "channel_pitch, channel_cutoff, channel_hpf, channel_ofs_vol, channel_ofs_pan {channel 0-based}; "
                "tempo; master_volume. Caveat: `mixer_hpf` modulates Track EQ Band 0 shelf frequency (inaudible "
                "unless Band 0 gain < 0 dB) and `channel_hpf` modulates channel filter cutoff (switch channel "
                "filter type to HPF in FL). Mixer tracks are 0-based (0 = Master). Omit to leave unlinked."
            )),
        ] = None,
        formula: Annotated[str | None, Field(description="Optional FL link formula applied to the clip value (e.g. 'Input*0.5'); needs `target`.")] = None,
    ) -> dict[str, Any]:
        """Add a native FL Automation Clip (channel with an `ev 234` envelope) plus its Playlist clip to a copy of a saved `.flp`, verified by re-parsing.

        Accepts either hand-crafted `points` (`bar` or `time_bars`) or a 1-call rhythmic
        `curve_preset` (`sidechain_duck`, `trance_gate`, `lfo_pump`, `buildup_sweep`,
        `vocal_throw`). Offline copy-on-write; FL Studio need not run. With `target` the clip
        is linked to that parameter (`linked: True`, verified as `link_round_trip`). Returns
        `channel_index` (0-based), `length_ticks`, `points_preview` (first 4 + last 2 points),
        `linked`, `target` and `verification`.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(source_path, mode="read", purpose="source project", allow_missing=True)
        pkg.path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        flp_b = _mod("flp_builder")
        eff_points, eff_preset, eff_bpb, fl_bpb, preview_pts = flp_b.prepare_add_automation_args(
            source_path, points=points, curve_preset=curve_preset, curve_params=curve_params,
            bars=bars, beats_per_bar=beats_per_bar,
        )
        res = pkg._add_automation_clip(
            source_path, output_path, name=name, points=eff_points,
            curve_preset=eff_preset, curve_params=None if eff_preset is None else curve_params,
            bars=None if eff_preset is None else bars,
            start_bar=start_bar, track=track, beats_per_bar=fl_bpb,
            overwrite=overwrite, dry_run=dry_run, target=target, formula=formula,
        )
        if isinstance(res, dict):
            if res.get("ok"):
                res["beats_per_bar"] = eff_bpb
                res["points_preview"] = preview_pts
            hpf_warn = flp_b.hpf_target_warning(target)
            if hpf_warn:
                existing = res.get("new_warnings")
                if not isinstance(existing, list):
                    existing = []
                    res["new_warnings"] = existing
                if hpf_warn not in existing:
                    existing.append(hpf_warn)
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            out = res.get("output_path") or res.get("path") or output_path
            pkg._safe_record_disk_commit(out, summary=f"Added automation clip '{name}'", source="flp_add_automation")
        return res

    @tools.write("Compile Multitrack MIDI to FLP", destructive=True)
    def project_midi_to_flp(
        midi_path: Annotated[str, Field(description="Standard MIDI file (`.mid`/`.midi`, type 0 or 1) to compile.")],
        output_path: Annotated[str, Field(description="Destination `.flp` path (must end with `.flp` and differ from `source_path`).")],
        source_path: Annotated[str | None, Field(description="Optional saved `.flp` to add the MIDI tracks to, copy-on-write (never modified). New channels, patterns, Playlist lanes and Mixer inserts go after the existing ones. Omit to compile a new project.")] = None,
        patch_mine_match: Annotated[bool, Field(description="If True, give each part a generator patch from the user's Patch Mine that matches its inferred role (bass, lead, pad…), when one is found; otherwise a default generator. Default False.")] = False,
        split_by_channel: Annotated[bool, Field(description="If True (default), a MIDI track that uses several MIDI channels becomes one instrument per channel.")] = True,
        assign_mixer_tracks: Annotated[bool, Field(description="If True (default), route each instrument to its own named Mixer insert with headroom staging.")] = True,
        overwrite: Annotated[bool, Field(description="If True, replace an existing `output_path`; False (default) refuses.")] = False,
        dry_run: Annotated[bool, Field(description="If True, compile and verify in memory without writing. Default False (write `output_path`).")] = False,
        auto_graft_factory: Annotated[bool, Field(description="If True (default) and Patch Mine does not supply a patch, automatically graft installed FL Studio factory `.fst` presets for stock/orchestral generators so the compiled `.flp` plays audibly out of the box.")] = True,
        automate_tempo: Annotated[bool, Field(description="If True (default), compile mid-song MIDI tempo changes into a linked `ev 227`/`ev 234` Tempo Automation clip alongside descriptive markers.")] = True,
        automate_cc: Annotated[bool, Field(description="If True (default), compile MIDI CC7 (Volume) events into linked `channel_volume` automation clips and report extracted CC1/CC11 counts.")] = True,
        emit_expression_clips: Annotated[bool, Field(description="If True, also emit unlinked automation clips for MIDI CC1 (Mod Wheel) and CC11 (Expression) events (default False, warning instead).")] = False,
        orchestral_buses: Annotated[bool, Field(description="If True, create and route orchestral section buses (`Strings`, `Brass`, `Woodwinds`, `Percussion`, `Choir` -> Master) automatically (default False).")] = False,
    ) -> dict[str, Any]:
        """Compile a multitrack MIDI file into a round-trip verified FL Studio `.flp` (offline; FL need not run).

        Each populated MIDI track (or track/channel pair with `split_by_channel`) becomes a
        Channel Rack instrument with its own pattern (1-based), Playlist lane, role color and
        headroom-staged Mixer insert; tempo changes (`automate_tempo`), CC7 volume curves
        (`automate_cc`), optional orchestral section buses (`orchestral_buses`), odd meters,
        and markers carry over. Open the result in FL or render it with `project_render`.
        """
        pkg = _pkg()
        compile_midi_to_flp = _mod("midi_to_flp").compile_midi_to_flp
        pkg.path_guard.guard_path(midi_path, mode="read", purpose="MIDI file", allow_missing=True)
        pkg.path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        source_path = pkg._guard_optional_path(source_path, mode="read", purpose="source project")
        compile_kwargs: dict[str, Any] = {
            "source_path": source_path,
            "patch_mine_match": patch_mine_match,
            "split_by_channel": split_by_channel,
            "assign_mixer_tracks": assign_mixer_tracks,
            "overwrite": overwrite,
            "dry_run": dry_run,
        }
        sig_params = inspect.signature(compile_midi_to_flp).parameters
        for opt_name, opt_val, default_val in (
            ("auto_graft_factory", auto_graft_factory, True),
            ("automate_tempo", automate_tempo, True),
            ("automate_cc", automate_cc, True),
            ("emit_expression_clips", emit_expression_clips, False),
            ("orchestral_buses", orchestral_buses, False),
        ):
            if opt_val != default_val or opt_name in sig_params:
                compile_kwargs[opt_name] = opt_val
        res = compile_midi_to_flp(midi_path, output_path, **compile_kwargs)
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            out = res.get("output_path") or res.get("path") or output_path
            pkg._safe_record_disk_commit(out, summary="Compiled MIDI to FLP", source="midi_to_flp")
        return res

    @tools.write("Arrange Song from Reference Blueprint", destructive=True)
    def project_arrange_song(
        project_path: Annotated[str, Field(description="Saved `.flp` sketch (loop or a few patterns) to arrange into a full song.")],
        blueprint: Annotated[dict[str, Any] | None, Field(description="Optional explicit structure: {sections: [{name, bars (or start_bar/end_bar), density 0..1?, energy_target 0..1?, energy_lufs?, active_roles? (e.g. ['kick','bass']), transition_in? ('riser'|'fill'|'impact'), filter_sweep?}]}. Takes precedence over `reference_path` and `template`.")] = None,
        reference_path: Annotated[str | None, Field(description="Optional reference track (audio file) whose section structure and energy curve to follow (needs the `[audio]` extra). Used when `blueprint` is omitted.")] = None,
        template: Annotated[str, Field(description="Built-in structure used when neither `blueprint` nor `reference_path` is given: pop_standard (default), edm_festival, house_club, trap_banger, uk_drill_banger, or dnb_roller.")] = "pop_standard",
        include_fills: Annotated[bool, Field(description="Add 1-bar drum fills before section changes (default True).")] = True,
        include_transitions: Annotated[bool, Field(description="Add tempo-synced riser/impact Audio Clips at transitions (default True).")] = True,
        include_automation: Annotated[bool, Field(description="Add filter-sweep / energy Automation Clips into builds (default True).")] = True,
        assets_dir: Annotated[str | None, Field(description="Folder for generated transition WAVs; default next to the project.")] = None,
        beats_per_bar: Annotated[float | None, Field(description="Quarter-note beats per bar (0.25..32). Omit (`None`, default) to auto-derive from the project's `time_signature` (e.g. 3.5 for 7/8, 4.0 for 4/4).")] = None,
        commit: Annotated[bool, Field(description="False (default) previews: the transaction stays open, so `project_tx_preview`/`project_tx_commit`/`project_tx_abort` take its `tx_id`. True writes the arranged `.flp` as a new archived version (restorable with `project_version_rollback`).")] = False,
        reopen: Annotated[bool, Field(description="With `commit=True`, ask FL Studio to reload the arranged file and wait up to 15 s for it to confirm.")] = False,
    ) -> dict[str, Any]:
        """Arrange a saved `.flp` sketch into a full song following a blueprint, a reference track or a genre template (offline transaction).

        Clones and thins the sketch's patterns per section (originals stay untouched), places
        them on the Playlist with section markers, and optionally adds drum fills, riser/impact
        clips and automation. Returns the normalized `blueprint`, the `planned_energy_curve`
        (also shown in the Session Console energy chart, `energy_recorded`), `channel_roles`,
        a structural `preview` and the open `tx_id`. A commit refuses with
        `error='concurrent_edit'` when a running FL has unsaved changes.
        """
        pkg = _pkg()
        song_arranger = _mod("song_arranger")

        pkg.path_guard.guard_path(
            project_path, mode="write" if commit else "read", purpose="project", allow_missing=True,
        )
        reference_path = pkg._guard_optional_path(reference_path, mode="read", purpose="reference audio")
        assets_dir = pkg._guard_optional_path(assets_dir, mode="write", purpose="assets directory")
        result = song_arranger.arrange_song_from_blueprint(
            project_path, blueprint=blueprint, reference_path=reference_path, template=template,
            include_fills=include_fills, include_transitions=include_transitions,
            include_automation=include_automation, assets_dir=assets_dir,
            beats_per_bar=beats_per_bar, commit=False, reopen=False,
        )
        if not isinstance(result, dict):
            return result
        result["energy_recorded"] = pkg._record_planned_energy(result.get("planned_energy_curve"))
        tx_id = result.get("tx_id")
        if commit and tx_id and result.get("ok"):
            pkg._guard_tx_paths(tx_id, mode="write")
            commit_res = pkg.get_tx_manager().commit(
                tx_id,
                check_changed_fn=pkg._changed_flag_check(),
                reopen_fn=pkg._reopen_fn(reopen),
            )
            result["commit"] = commit_res
            result["committed"] = bool(commit_res.get("ok"))
            if result["committed"]:
                committed_path = commit_res.get("path") or commit_res.get("output_path") or project_path
                if commit_res.get("reloaded") is True:
                    pkg._safe_record_reloaded(committed_path)
                else:
                    pkg._safe_record_disk_commit(
                        committed_path,
                        version_id=commit_res.get("version_id"),
                        summary=f"Arranged song ({template})",
                        source="arrange_song",
                    )
            else:
                still_open = pkg._tx_is_open(tx_id)
                result["ok"] = False
                result["error"] = commit_res.get("error") or "commit_failed"
                if commit_res.get("reason"):
                    result["reason"] = commit_res["reason"]
                result["tx_open"] = still_open
                if still_open:
                    tail = (
                        "The transaction is still open: retry fl_flp(action='tx_commit') "
                        "(or project_tx_commit) or call fl_flp(action='tx_abort') (or project_tx_abort)."
                    )
                else:
                    tail = (
                        "The transaction was discarded and nothing was written: save your work in FL, "
                        "then run project_arrange_song again."
                    )
                result["hint"] = f"{commit_res.get('hint') or 'The arrangement was not written.'} {tail}".strip()
                result.setdefault("warnings", []).append(
                    f"Transaction commit did not complete: {result['error']}. {tail}"
                )
        elif tx_id and not result.get("committed"):
            result["hint"] = (
                "Preview only: review `preview`, then call fl_flp(action='tx_commit', args={'tx_id': ...}) "
                "(or project_tx_commit(tx_id)) to write the arrangement or "
                "fl_flp(action='tx_abort', args={'tx_id': ...}) (or project_tx_abort(tx_id)) to discard it."
            )
        return result

    @tools.write("Preview FLP Audio Headless", destructive=True)
    def project_flp_preview(
        path: Annotated[str, Field(description="Path to an existing saved `.flp` project file to render headlessly without closing FL Studio.")],
        output_path: Annotated[str | None, Field(description="Optional destination `.wav` path for the 16-bit stereo preview; omit to write to a fresh unique temporary file.")] = None,
        overwrite: Annotated[bool, Field(description="If True, allow replacing an existing `.wav` file at `output_path`; False (default) refuses to overwrite existing files (ignored when `output_path` is omitted).")] = False,
        sample_rate: Annotated[int, Field(description="Output sample rate in Hz (8000..96000, default 22050 for sub-second previews).")] = 22050,
        max_seconds: Annotated[float, Field(description="Maximum preview render duration in seconds (0 < max_seconds <= 300.0, default 20.0).")] = 20.0,
        start_bar: Annotated[float | None, Field(description="Optional 1-based inclusive starting Playlist bar to render (defaults to bar 1).")] = None,
        end_bar: Annotated[float | None, Field(description="Optional 1-based exclusive ending Playlist bar to render (must exceed `start_bar`).")] = None,
        use_pedalboard: Annotated[bool, Field(description="If True, enable optional Spotify `pedalboard` Tier 2 Master hosting/limiting when installed (falls back cleanly to built-in DSP).")] = False,
        vst_plugins: Annotated[list[str] | None, Field(description="Optional list of local VST3/AU plugin paths to chain on Master via `pedalboard` when installed.")] = None,
        run_critique: Annotated[bool, Field(description="If True, also run `musical_critique.critique_audio` on the rendered preview WAV (default False).")] = False,
        include_media: Annotated[bool, Field(description="If True (default), attach an inline playable audio preview in `_media` for Claude and Session Console.")] = True,
    ) -> dict[str, Any]:
        """Render any saved `.flp` project headlessly to stereo 16-bit WAV in under a second while FL Studio stays open, with automated audio sanity auditing.

        Parses binary `FLhd`/`FLdt` notes, Audio Clips, Sampler pitches, role-aware synths,
        automation curves, and mixer routing directly in Python (no external FL CLI launch).
        Refuses to overwrite an existing file at `output_path` unless `overwrite=True`.
        Returns `output_path`, `audit` (silence, clipping, missing samples, per-track RMS,
        BS.1770 LUFS, and stereo/low-end phase correlation), optional `critique`, and an
        inline audio attachment when `include_media=True`. Use `project_render` when you
        need bit-exact FL Studio plugin rendering while interactive FL is closed.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        output_path = pkg._guard_optional_path(output_path, mode="write", purpose="preview audio")
        pkg._guard_path_list(vst_plugins, mode="read", purpose="VST plugin")
        res = _mod("flp_preview").render_flp_preview(
            path,
            output_path=output_path,
            overwrite=overwrite,
            sample_rate=sample_rate,
            max_seconds=max_seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            use_pedalboard=use_pedalboard,
            vst_plugins=vst_plugins,
            run_critique=run_critique,
        )
        if isinstance(res, dict) and res.get("ok"):
            _safe_record_preview_meters(pkg, res.get("audit"))
        if include_media and isinstance(res, dict) and res.get("ok") and res.get("output_path"):
            wav_path = Path(str(res["output_path"]))
            if wav_path.is_file() and wav_path.stat().st_size > 0:
                try:
                    res["_media"] = [
                        pkg.mcp_ux.make_media_entry(
                            "audio",
                            wav_path,
                            label=f"FLP Preview: {Path(path).stem}",
                            max_audio_sec=min(float(max_seconds), 15.0),
                        )
                    ]
                except (OSError, ValueError):
                    pass
        return res

    @tools.write("Sketch Full Beat FLP & Preview", destructive=True)
    def project_flp_sketch_beat(
        output_path: Annotated[str, Field(description="Destination `.flp` path for the compiled beat sketch (must end with `.flp`).")],
        style: Annotated[
            str,
            Field(
                description=(
                    "Beat style blueprint or alias. Canonical styles (13): `'dark_trap'` (default), `'uk_drill'`, "
                    "`'trap'`, `'boom_bap'`, `'house'`, `'dnb'`, `'lofi'`, `'amapiano'`, `'afrobeats'`, "
                    "`'uk_garage'`, `'melodic_techno'`, `'rnb_neosoul'`, `'phonk'`. Aliases such as `'drill'`, "
                    "`'ukg'`, `'2step'`, `'neosoul'`, `'rnb'`, `'afterlife'`, `'drift_phonk'`, `'memphis'`, "
                    "`'chillhop'`, `'jungle'` are normalized automatically."
                )
            ),
        ] = "dark_trap",
        key: Annotated[str, Field(description="Root pitch class (e.g. `'F'`, `'C#'`, `'A'`, `'D'`; default `'F'`).")] = "F",
        scale: Annotated[str, Field(description="Scale name (e.g. `'minor'`, `'phrygian_dominant'`, `'dorian'`, `'major'`; default `'minor'`).")] = "minor",
        bpm: Annotated[float | None, Field(description="Optional tempo override in BPM (40..240); omit to use the style's authentic default BPM.")] = None,
        bars: Annotated[int, Field(description="Arrangement length in bars (1..64, default 8).")] = 8,
        kit_dir: Annotated[str | None, Field(description="Optional folder for the pitch-tuned drum + 808 WAV kit; defaults to `<stem>_kit/` beside `output_path`.")] = None,
        include_preview: Annotated[bool, Field(description="If True (default), also render an instant headless stereo `.wav` preview when `dry_run=False`.")] = True,
        preview_sample_rate: Annotated[int, Field(description="Sample rate in Hz for the headless preview WAV (8000..96000, default 44100 for crisp hi-hats).")] = 44100,
        overwrite: Annotated[bool, Field(description="If True, allow replacing an existing `output_path`; False (default) refuses.")] = False,
        dry_run: Annotated[bool, Field(description="If True (default), compile and round-trip verify the full beat in memory without writing; set False to write the kit, `.flp`, and optional preview WAV.")] = True,
        include_media: Annotated[bool, Field(description="If True (default) and a preview WAV is rendered, attach an inline playable `_media` audio preview.")] = True,
    ) -> dict[str, Any]:
        """Compile a complete, mix-balanced beat sketch `.flp` + tuned drum/808 WAV kit + instant headless audio preview in 1 offline call.

        Builds a key-tuned drum & 808 kit (`cut_self=True`, zero pitch droop), voice-led chord
        progression, motif melody, kick-locked sliding 808, style-authentic drums with bar-4/8
        fills, Kick->808 sidechain routing, verified `.flp` binary, and optional crisp 44.1 kHz
        preview WAV. Runs completely offline without closing FL Studio. Pass `dry_run=False` to
        write to disk and follow up with `project_sync_handoff` to load in FL Studio.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(output_path, mode="write", purpose="output project", allow_missing=True)
        kit_dir = pkg._guard_optional_path(kit_dir, mode="write", purpose="kit directory")
        res = _mod("flp_builder").sketch_beat_flp(
            output_path,
            style=style,
            key=key,
            scale=scale,
            bpm=bpm,
            bars=bars,
            kit_dir=kit_dir,
            include_preview=include_preview,
            preview_sample_rate=preview_sample_rate,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        if isinstance(res, dict) and res.get("ok"):
            eff_style = res.get("style")
            if isinstance(eff_style, str) and isinstance(style, str):
                raw_style_norm = style.strip().lower()
                if raw_style_norm and raw_style_norm != eff_style.lower():
                    res["style_alias_note"] = f"Normalized style alias {style!r} -> {eff_style!r}."
                    res.setdefault("alias_note", res["style_alias_note"])
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            out = res.get("output_path") or output_path
            eff_style = res.get("style") or style
            pkg._safe_record_disk_commit(out, summary=f"Sketched {eff_style} beat ({key} {scale})", source="flp_sketch_beat")
            prev = res.get("preview")
            if isinstance(prev, dict) and prev.get("ok"):
                _safe_record_preview_meters(pkg, prev.get("audit"))
            prev_wav = prev.get("output_path") if isinstance(prev, dict) else None
            if include_media and prev_wav:
                wav_path = Path(str(prev_wav))
                if wav_path.is_file() and wav_path.stat().st_size > 0:
                    try:
                        res["_media"] = [
                            pkg.mcp_ux.make_media_entry(
                                "audio",
                                wav_path,
                                label=f"Beat Sketch: {eff_style} ({key} {scale})",
                                max_audio_sec=15.0,
                            )
                        ]
                    except (OSError, ValueError):
                        pass
        return res

    @tools.write("Export Release / Beat-Lease Delivery Pack", destructive=True)
    def project_export_delivery_pack(
        flp_path: Annotated[str, Field(description="Path to the saved `.flp` project to package for client/label/BeatStars delivery.")],
        output_dir: Annotated[str, Field(description="Destination folder where Master WAV, stems ZIP, MIDI pack, JSON report, and Markdown certificate will be written.")],
        renderer: Annotated[Literal["auto", "preview", "fl", "fl_studio"], Field(description="Audio renderer for Master WAV: `'auto'` (default; uses headless streaming preview or FL CLI), `'preview'` (fast offline streaming renderer), or `'fl'` / `'fl_studio'` (real FL64/OsxFL CLI render).")] = "auto",
        stems_renderer: Annotated[Literal["auto", "preview", "fl", "fl_studio"], Field(description="Audio renderer for per-track stems: `'auto'` (default; fast `<500 ms` offline preview stems), `'preview'` (force offline preview stems), or `'fl'` / `'fl_studio'` (real 1:1 FL64/OsxFL per-track trackout stems via mixer mute-soloing, capped at 24 active tracks).")] = "auto",
        platform: Annotated[Literal["spotify", "apple_music", "youtube", "club", "broadcast", "soundcloud"], Field(description="Primary target delivery platform for compliance certificate (default `'spotify'`).")] = "spotify",
        include_stems: Annotated[bool, Field(description="Export per-track mixer stems (default True).")] = True,
        include_midi: Annotated[bool, Field(description="Export Type-1 full-arrangement and per-channel `.mid` files (default True).")] = True,
        include_mp3: Annotated[bool, Field(description="Also export a 320 kbps MP3 alongside the Master WAV (default False).")] = False,
        zip_stems: Annotated[bool, Field(description="Bundle exported stems into `<stem>_stems.zip` with safe relative paths (default True).")] = True,
        max_seconds: Annotated[float | None, Field(description="Optional max render duration cap in seconds when using headless preview.")] = None,
        overwrite: Annotated[bool, Field(description="If True, allow replacing existing files in `output_dir`; False (default) refuses.")] = False,
        dry_run: Annotated[bool, Field(description="If True (default), inspect the `.flp` and return the planned delivery manifest without writing any files; set False to export.")] = True,
    ) -> dict[str, Any]:
        """Export a complete client/label/BeatStars delivery bundle from a saved `.flp` in 1 offline call.

        Produces Master WAV (+ optional MP3), per-track Stems (`stems_renderer='auto'` for fast
        preview stems, or `'fl'` / `'fl_studio'` for real 1:1 FL Studio trackout stems) +
        `<stem>_stems.zip`, Type-1 arrangement + per-channel MIDI pack (`midi/*.mid`), BS.1770
        multi-platform compliance audit (`DELIVERY_REPORT.json`), and a human-readable
        `DELIVERY_CERTIFICATE.md`. Always preview with `dry_run=True` first; set `dry_run=False`
        to write atomically.
        """
        from ... import delivery_pack

        pkg = _pkg()
        pkg.path_guard.guard_path(flp_path, mode="read", purpose="source project", allow_missing=False)
        pkg.path_guard.guard_path(output_dir, mode="write", purpose="delivery pack directory", allow_missing=True)
        res = delivery_pack.export_delivery_pack(
            flp_path,
            output_dir,
            renderer=renderer,
            stems_renderer=stems_renderer,
            platform=platform,
            include_stems=include_stems,
            include_midi=include_midi,
            include_mp3=include_mp3,
            zip_stems=zip_stems,
            max_seconds=max_seconds,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        if not dry_run and isinstance(res, dict) and res.get("ok"):
            _safe_record_delivery_compliance(pkg, res)
        return res
