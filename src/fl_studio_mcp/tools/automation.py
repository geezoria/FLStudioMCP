"""Parameter automation via processRECEvent (records live automation clips)."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from .. import fl_windows
from ..bridge_client import get_client
from ._meta import ToolRegistrar

_PointsNormDesc = (
    "Ordered list of automation breakpoints `{time_bars: float, value: float}` where "
    "`time_bars` counts from playback start (>= 0) and `value` is normalized 0.0..1.0."
)
_PointsPanDesc = (
    "Ordered list of automation breakpoints `{time_bars: float, value: float}` where "
    "`time_bars` counts from playback start (>= 0) and `value` spans -1.0 (left) to +1.0 (right)."
)


def _record(action: str, **params: Any) -> dict[str, Any]:
    result = get_client().call(action, **params)
    if isinstance(result, dict) and result.get("ok", True):
        # Arming Record may open FL's "What would you like to record?" prompt.
        # The bridge waits for it; answering it lets the recording start.
        answered = fl_windows.answer_record_prompt(fl_windows.NOTES_AND_AUTOMATION)
        if answered:
            result["record_prompt"] = (f"FL asked what to record; answered '{answered}'. "
                                       "Tick 'Don't show this in the future' in that "
                                       "prompt to skip it.")
    return result


def register(tools: ToolRegistrar) -> None:
    @tools.write("Record Tempo Automation", destructive=True)
    def automation_record_tempo(
        points: Annotated[
            list[dict],
            Field(description="Ordered list of `{time_bars: float, bpm: float}` breakpoints (time offset from playback start in bars, target tempo in BPM)."),
        ],
    ) -> dict[str, Any]:
        """Record a live master tempo automation curve into FL Studio across the given `{time_bars, bpm}` points.

        Use for dynamic tempo ramps or drops; use `transport_set_tempo` for a single static
        project BPM. Arms FL's Record, plays from the current position (in Song mode creates
        automation clips; in Pattern mode writes into the looping pattern, so keep points
        within its length), and stops after the final point. Automatically answers FL's
        "What would you like to record?" prompt with "Notes and automation" on Windows and
        macOS (with Accessibility granted); elsewhere answer it within 20 s and ensure FL's
        recording filter has Automation enabled.
        """
        return _record("automation.recordTempo", points=points)

    @tools.write("Record Channel Volume Automation", destructive=True)
    def automation_record_channel_volume(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index whose volume knob will be automated."),
        ],
        points: Annotated[list[dict], Field(description=_PointsNormDesc)],
    ) -> dict[str, Any]:
        """Record live pre-mixer volume automation (0.0..1.0) on a 0-based Channel Rack instrument.

        Use for dynamic fades/swells on a channel; use `channel_set_volume` for a static
        level or `automation_record_mixer_volume` to automate the post-FX Mixer fader.
        Arms FL's Record, plays from the current playhead until the last `time_bars` point,
        and stops automatically (creates Song-mode automation clips or Pattern-mode events;
        auto-answers the Record prompt on Windows and macOS with Accessibility).
        """
        return _record("automation.recordChannelVolume", channel=channel, points=points)

    @tools.write("Record Channel Pan Automation", destructive=True)
    def automation_record_channel_pan(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index whose stereo pan knob will be automated."),
        ],
        points: Annotated[list[dict], Field(description=_PointsPanDesc)],
    ) -> dict[str, Any]:
        """Record live stereo pan automation (-1.0 left to +1.0 right) on a 0-based Channel Rack instrument.

        Use for rhythmic auto-panning or stereo sweeps; use `channel_set_pan` for a fixed
        pan position. Arms FL's Record, plays live from the current playhead position while
        injecting REC events, and stops after the last point (auto-answers FL's Record
        prompt on Windows and macOS with Accessibility; revert with `project_undo`).
        """
        return _record("automation.recordChannelPan", channel=channel, points=points)

    @tools.write("Record Mixer Volume Automation", destructive=True)
    def automation_record_mixer_volume(
        track: Annotated[
            int,
            Field(description="Mixer track index whose fader will be automated (0 = Master, 1..N = insert tracks)."),
        ],
        points: Annotated[list[dict], Field(description=_PointsNormDesc)],
    ) -> dict[str, Any]:
        """Record live post-FX fader automation (0.0..1.0, where 0.8 = 0 dB) on a Mixer track.

        Use for dynamic mix rides, intro fade-ins, or drop boosts; use `mixer_set_volume_db`
        for static fader levels or `automation_record_channel_volume` for pre-FX channel
        automation. Arms FL's Record, plays from the current position until the final point,
        and stops (creates automation clips in Song mode; auto-answers Record prompt on Windows and macOS with Accessibility).
        """
        return _record("automation.recordMixerVolume", track=track, points=points)

    @tools.write("Record Plugin Parameter Automation", destructive=True)
    def automation_record_plugin_param(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index when `location='channel'`, or Mixer track index (0 = Master, 1..N) when `location='mixer'`."),
        ],
        param: Annotated[
            int,
            Field(description="0-based automatable plugin parameter index (resolve via `plugin_find_param` or `plugin_params`)."),
        ],
        points: Annotated[list[dict], Field(description=_PointsNormDesc)],
        slot: Annotated[
            int,
            Field(description="0-based Mixer FX slot index (see `mixer_fx_slots`) when `location='mixer'`; keep -1 when `location='channel'`."),
        ] = -1,
        location: Annotated[
            Literal["channel", "mixer"],
            Field(description="Target plugin location: 'channel' (Channel Rack synth/generator, default) or 'mixer' (Mixer FX slot)."),
        ] = "channel",
    ) -> dict[str, Any]:
        """Record live normalized automation (0.0..1.0) on any Channel Rack or Mixer FX plugin parameter.

        Use for filter cutoff sweeps, reverb wet throws, or build-up risers; use
        `plugin_set_param_value` or `plugin_set_param` for a static setting. Arms FL's
        Record, plays live across `points`, and stops automatically (creates Song-mode
        automation clips or Pattern-mode events; auto-answers FL's Record prompt on Windows and macOS with Accessibility).
        """
        return _record("automation.recordPluginParam",
                       channel=channel, param=param, slot=slot,
                       location=location, points=points)
