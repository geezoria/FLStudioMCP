"""Tests for live audio capture helpers, WAV export, masking analysis, and mixer live tools."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import live_audio, loudness, win_process_loopback as wpl
from fl_studio_mcp.tools import audio as audio_tools, mixer as mixer_tools
from test_fl_windows import Registrar


def _write_sine(path: Path, freq_hz: float, amp: float = 0.25, sr: int = 48000, seconds: float = 1.0) -> Path:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    stereo = np.column_stack([wave, wave])
    sf.write(str(path), stereo, sr, subtype="FLOAT")
    return path


def test_write_float32_wav_roundtrips_with_loudness(tmp_path):
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = (0.2 * np.sin(2.0 * math.pi * 1000.0 * t)).astype("<f4")
    stereo = np.ascontiguousarray(np.column_stack([sig, sig]), dtype="<f4")
    wav = live_audio.write_float32_wav(tmp_path / "tone.wav", stereo.tobytes(), sr, 2)
    rep = loudness.report(str(wav))
    assert rep["sample_rate"] == sr and rep["channels"] == 2
    assert rep["integrated_lufs"] is not None and -20.0 < rep["integrated_lufs"] < -10.0


def test_pcm_conversions_and_surround_downmix():
    # PCM16 stereo -> float32 stereo
    pcm16 = np.array([[16384, -16384], [0, 32767]], dtype="<i2").tobytes()
    out, ch = live_audio._convert_pcm_to_f32_stereo(pcm16, 2, 16, False)
    arr = np.frombuffer(out, dtype="<f4").reshape(2, 2)
    assert ch == 2 and np.allclose(arr[0], [0.5, -0.5], atol=1e-4)

    # PCM24 mono -> float32 mono
    val = (1 << 22).to_bytes(3, "little", signed=True)
    out24, ch24 = live_audio._convert_pcm_to_f32_stereo(val, 1, 24, False)
    assert ch24 == 1 and math.isclose(float(np.frombuffer(out24, dtype="<f4")[0]), 0.5, abs_tol=1e-4)

    # 6-channel float32 -> stereo downmix folding center channel
    six = np.array([[0.2, 0.2, 0.1, 0.0, 0.0, 0.0]], dtype="<f4").tobytes()
    out6, ch6 = live_audio._convert_pcm_to_f32_stereo(six, 6, 32, True)
    arr6 = np.frombuffer(out6, dtype="<f4").reshape(1, 2)
    assert ch6 == 2 and np.allclose(arr6[0], [0.2 + 0.1 * 0.70710678] * 2, atol=1e-5)


def test_analyze_masking_flags_clash_and_passes_separated_tracks(tmp_path):
    kick = _write_sine(tmp_path / "kick.wav", 85.0, amp=0.3)
    bass = _write_sine(tmp_path / "bass.wav", 90.0, amp=0.28)
    hat = _write_sine(tmp_path / "hat.wav", 9000.0, amp=0.25)
    silent = _write_sine(tmp_path / "silent.wav", 100.0, amp=0.0)

    clash = live_audio.analyze_masking(kick, bass, label_a="Kick", label_b="Bass")
    assert clash["ok"] and clash["clashes"]
    assert clash["clashes"][0]["band"] == "Low Bass"
    assert "sidechain" in clash["clashes"][0]["suggestion"].lower()

    clean = live_audio.analyze_masking(kick, hat, label_a="Kick", label_b="Hat")
    assert clean["ok"] and clean["clashes"] == []

    empty = live_audio.analyze_masking(kick, silent, label_a="Kick", label_b="Silent")
    assert empty["ok"] and empty["clashes"] == [] and "silent" in empty["suggestions"][0].lower()


def test_audio_capture_live_cleans_up_temp_file(tmp_path, monkeypatch):
    created = tmp_path / "tmp_cap.wav"
    _write_sine(created, 440.0, seconds=0.6)

    def fake_capture(seconds, output_path=None, backend="auto", device=None):
        return {
            "ok": True, "backend": "wasapi_loopback", "device": "Mock Out",
            "path": str(created), "sample_rate": 48000, "channels": 2,
            "seconds": seconds, "silent_capture": False, "temporary": output_path is None,
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    reg = Registrar()
    audio_tools.register(reg)
    res = reg.tools["audio_capture_live"](seconds=1.0, analyze=True)
    assert res["ok"] and res["loudness"]["integrated_lufs"] is not None
    assert res["capture"]["path"] is None
    assert not created.exists()


def test_mixer_compare_masking_restores_solo_and_mute_state(tmp_path, monkeypatch):
    wav_a = _write_sine(tmp_path / "a.wav", 85.0, amp=0.3, seconds=0.6)
    wav_b = _write_sine(tmp_path / "b.wav", 92.0, amp=0.28, seconds=0.6)
    wavs = iter([wav_a, wav_b])

    class FakeClient:
        def __init__(self):
            self.calls = []
            self.batches = []
            self.playing = False

        def call(self, action, **p):
            self.calls.append((action, p))
            if action == "mixer.allTracks":
                assert p.get("include_empty") is True
                return {"tracks": [
                    {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
                    {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False},
                    {"index": 2, "name": "Bass", "is_muted": False, "is_solo": False},
                    {"index": 3, "name": "Muted Pad", "is_muted": True, "is_solo": False},
                ]}
            if action == "transport.status":
                return {"is_playing": self.playing, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            if action == "transport.start":
                self.playing = True
            if action == "transport.stop":
                self.playing = False
            return {"ok": True}

        def call_batch(self, edits):
            self.batches.append(edits)
            return [{"ok": True} for _ in edits]

    client = FakeClient()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: client)
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    monkeypatch.setattr(live_audio, "capture_live", lambda seconds, **kw: {
        "ok": True, "path": str(next(wavs)), "silent_capture": False, "temporary": True,
    })
    reg = Registrar()
    mixer_tools.register(reg)
    res = reg.tools["mixer_compare_masking"](track_a=1, track_b=2, seconds=1.0)
    assert res["ok"] and res["clashes"][0]["band"] == "Low Bass"
    assert ("mixer.solo", {"track": 1, "solo": True}) in client.calls
    assert ("mixer.solo", {"track": 2, "solo": True}) in client.calls
    assert ("mixer.solo", {"track": 2, "solo": False}) in client.calls
    restored_mutes = {p["track"]: p["muted"] for batch in client.batches for a, p in batch if a == "mixer.mute"}
    assert restored_mutes == {0: False, 1: False, 2: False, 3: True}
    assert not wav_a.exists() and not wav_b.exists()


def test_list_capture_devices_returns_structured_dict():
    info = live_audio.list_capture_devices()
    assert info["ok"] is True
    assert info["wasapi_loopback_supported"] is (sys.platform == "win32")
    assert isinstance(info["wasapi_render_devices"], list)
    assert isinstance(info["input_devices"], list)


def test_mixer_compare_masking_unsolos_track_a_when_first_capture_fails(monkeypatch):
    import pytest

    class Client:
        def __init__(self):
            self.calls = []
            self.batches = []

        def call(self, action, **p):
            self.calls.append((action, p))
            if action == "mixer.allTracks":
                assert p.get("include_empty") is True
                return {"tracks": [
                    {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
                    {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False},
                    {"index": 2, "name": "Bass", "is_muted": True, "is_solo": False},
                ]}
            if action == "transport.status":
                return {"is_playing": False, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            return {"ok": True}

        def call_batch(self, edits):
            self.batches.append(edits)
            return [{"ok": True} for _ in edits]

    client = Client()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: client)
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    monkeypatch.setattr(live_audio, "capture_live", lambda *a, **kw: (_ for _ in ()).throw(OSError("device lost")))
    reg = Registrar()
    mixer_tools.register(reg)
    with pytest.raises(OSError, match="device lost"):
        reg.tools["mixer_compare_masking"](track_a=1, track_b=2, seconds=1.0)
    assert ("mixer.solo", {"track": 1, "solo": False}) in client.calls
    assert ("mixer.solo", {"track": 2, "solo": False}) not in client.calls
    assert ("transport.stop", {}) in client.calls
    restored = {p["track"]: p["muted"] for batch in client.batches for a, p in batch if a == "mixer.mute"}
    assert restored == {0: False, 1: False, 2: True}


def test_mixer_listen_stops_playback_and_deletes_temp_wav_on_report_error(tmp_path, monkeypatch):
    import pytest

    wav = _write_sine(tmp_path / "listen.wav", 440.0, seconds=0.5)
    calls = []

    class Client:
        def call(self, action, **p):
            calls.append(action)
            if action == "transport.status":
                return {"is_playing": False, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: Client())
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    monkeypatch.setattr(live_audio, "capture_live", lambda *a, **kw: {
        "ok": True, "path": str(wav), "silent_capture": False, "temporary": True,
    })
    monkeypatch.setattr(loudness, "report", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad audio")))
    reg = Registrar()
    mixer_tools.register(reg)
    with pytest.raises(ValueError, match="bad audio"):
        reg.tools["mixer_listen"](seconds=1.0)
    assert "transport.start" in calls and "transport.stop" in calls
    assert not wav.exists()


# --- `auto` falls back to the output endpoint when FL's process is silent --------


class _Loopbacks:
    """Stand-ins for the two Windows loopback captures; each writes a marker file."""

    def __init__(self, monkeypatch, *, process_silent: bool = True, endpoint_silent: bool = False,
                 endpoint_error: Exception | None = None):
        self.process_calls: list[tuple[float, Path, int | None]] = []
        self.endpoint_calls: list[tuple[float, Path, object]] = []
        self._process_silent = process_silent
        self._endpoint_silent = endpoint_silent
        self._endpoint_error = endpoint_error
        monkeypatch.setattr(live_audio.sys, "platform", "win32")
        monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
        monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: 4321)
        monkeypatch.setattr(wpl, "capture_windows_process_loopback", self._process)
        monkeypatch.setattr(live_audio, "capture_wasapi_loopback", self._endpoint)

    def _process(self, seconds, output_path, *, pid=None, sample_rate=48000):
        self.process_calls.append((seconds, Path(output_path), pid))
        Path(output_path).write_bytes(b"process")
        return {"ok": True, "backend": "wasapi_process_loopback", "path": str(output_path),
                "isolated_pid": pid, "silent_capture": self._process_silent}

    def _endpoint(self, seconds, output_path, device=None):
        self.endpoint_calls.append((seconds, Path(output_path), device))
        if self._endpoint_error is not None:
            raise self._endpoint_error
        Path(output_path).write_bytes(b"endpoint")
        return {"ok": True, "backend": "wasapi", "path": str(output_path),
                "device": "Speakers", "silent_capture": self._endpoint_silent}


def test_auto_retries_a_silent_process_capture_on_the_output_endpoint(tmp_path, monkeypatch, caplog):
    fakes = _Loopbacks(monkeypatch)
    target = (tmp_path / "auto.wav").resolve()
    with caplog.at_level("WARNING", logger="fl_studio_mcp.live_audio"):
        out = live_audio.capture_live(1.0, output_path=target, backend="auto")
    assert out["backend"] == "wasapi" and out["fallback_from"] == "wasapi_process_silent"
    assert out["silent_capture"] is False and "hint" not in out and out["temporary"] is False
    assert out["path"] == str(target) and target.read_bytes() == b"endpoint"
    assert fakes.process_calls == [(1.0, target, 4321)]
    # The retry records the default output device into a staging file next to the target.
    [(seconds, staged, device)] = fakes.endpoint_calls
    assert seconds == 1.0 and device is None and staged != target and staged.parent == target.parent
    assert list(tmp_path.iterdir()) == [target]
    assert "captured silence" in caplog.text


def test_auto_keeps_the_process_capture_when_the_endpoint_is_silent_too(tmp_path, monkeypatch):
    fakes = _Loopbacks(monkeypatch, endpoint_silent=True)
    target = (tmp_path / "auto.wav").resolve()
    out = live_audio.capture_live(1.0, output_path=target, backend="auto")
    assert out["backend"] == "wasapi_process_loopback" and out["isolated_pid"] == 4321
    assert out["silent_capture"] is True and out["endpoint_loopback_silent"] is True
    assert "fallback_from" not in out and "endpoint_loopback_error" not in out
    assert "default output device was silent too" in out["hint"] and "backend='wasapi'" in out["hint"]
    assert target.read_bytes() == b"process" and list(tmp_path.iterdir()) == [target]
    assert len(fakes.endpoint_calls) == 1


def test_auto_keeps_the_process_capture_when_the_endpoint_retry_fails(tmp_path, monkeypatch):
    fakes = _Loopbacks(monkeypatch, endpoint_error=OSError("no default render device"))
    target = (tmp_path / "auto.wav").resolve()
    out = live_audio.capture_live(1.0, output_path=target, backend="auto")
    assert out["backend"] == "wasapi_process_loopback" and out["silent_capture"] is True
    assert out["endpoint_loopback_error"] == "OSError: no default render device"
    assert "fallback_from" not in out and "endpoint_loopback_silent" not in out
    assert "endpoint loopback retry failed (OSError: no default render device)" in out["hint"]
    assert target.read_bytes() == b"process" and list(tmp_path.iterdir()) == [target]
    assert len(fakes.endpoint_calls) == 1


def test_auto_does_not_retry_an_audible_process_capture(tmp_path, monkeypatch):
    fakes = _Loopbacks(monkeypatch, process_silent=False)
    out = live_audio.capture_live(1.0, output_path=tmp_path / "auto.wav", backend="auto")
    assert out["backend"] == "wasapi_process_loopback" and out["silent_capture"] is False
    assert "fallback_from" not in out and "hint" not in out
    assert fakes.endpoint_calls == []


def test_auto_silent_retry_moves_endpoint_audio_into_the_temporary_file(monkeypatch):
    fakes = _Loopbacks(monkeypatch)
    out = live_audio.capture_live(1.0, backend="auto")
    target = Path(out["path"])
    try:
        assert out["temporary"] is True and out["fallback_from"] == "wasapi_process_silent"
        assert target.read_bytes() == b"endpoint" and target == fakes.process_calls[0][1]
        assert not fakes.endpoint_calls[0][1].exists()
    finally:
        target.unlink(missing_ok=True)


def test_explicit_process_backend_reports_silence_without_an_endpoint_retry(tmp_path, monkeypatch):
    fakes = _Loopbacks(monkeypatch)
    out = live_audio.capture_live(1.0, output_path=tmp_path / "p.wav", backend="wasapi_process")
    assert out["backend"] == "wasapi_process_loopback" and out["silent_capture"] is True
    assert out["hint"].startswith("Captured digital silence") and "fallback_from" not in out
    assert fakes.endpoint_calls == []


@pytest.mark.parametrize("device", ["Speakers (Realtek)", "4321", True, 4321.0])
def test_process_backend_rejects_a_device_that_is_not_a_pid(tmp_path, monkeypatch, device):
    fakes = _Loopbacks(monkeypatch)
    with pytest.raises(ValueError, match="integer PID"):
        live_audio.capture_live(1.0, output_path=tmp_path / "p.wav", backend="wasapi_process", device=device)
    assert fakes.process_calls == [] and fakes.endpoint_calls == []
    assert not (tmp_path / "p.wav").exists()
    # An integer PID (or none) still reaches the process capture.
    live_audio.capture_live(1.0, output_path=tmp_path / "p.wav", backend="wasapi_process", device=777)
    assert fakes.process_calls[-1][2] == 777
