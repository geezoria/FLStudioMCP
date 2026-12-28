"""Producer Ears 2.0 (EQ 2 fitter, limiter ceiling, sections, PNG renders) and project memory."""

from __future__ import annotations

import base64
import json
import math
import struct
import zlib
from pathlib import Path

import pytest

from fl_studio_mcp import ears_pro as ep
from fl_studio_mcp import project_memory as pm

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _audio():
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    return np, sf


def _parse_png(data: bytes):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks.append((kind, body))
        pos += 12 + length
    assert chunks[0][0] == b"IHDR" and chunks[-1][0] == b"IEND"
    width, height, depth, color, comp, filt, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (depth, color, comp, filt, interlace) == (8, 2, 0, 0, 0)
    raw = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    assert len(raw) == height * (1 + width * 3)
    rows = [raw[y * (1 + width * 3) + 1:(y + 1) * (1 + width * 3)] for y in range(height)]
    assert all(raw[y * (1 + width * 3)] == 0 for y in range(height))
    return width, height, rows


def _tilt_delta(db_per_octave: float = 1.5) -> list[float]:
    mid = math.log2(1000)
    return [db_per_octave * (math.log2(c) - mid) for c in ep.BAND_CENTERS]


# ---------------------------------------------------------------------------
# EQ 2 fitter (pure python)
# ---------------------------------------------------------------------------


def test_band_grid_is_30_third_octaves():
    assert len(ep.BAND_CENTERS) == 30
    assert ep.BAND_CENTERS[0] == pytest.approx(25.0)
    assert ep.BAND_CENTERS[-1] == pytest.approx(18000.0)
    ratio = ep.BAND_CENTERS[1] / ep.BAND_CENTERS[0]
    assert math.log2(ratio) == pytest.approx(1 / 3, abs=0.01)


def test_band_responses_reach_their_gain():
    assert ep.band_response_db("peaking", 1000, 6.0, 1.0, [1000])[0] == pytest.approx(6.0, abs=1e-6)
    assert ep.band_response_db("low_shelf", 100, -4.0, 0.707, [5])[0] == pytest.approx(-4.0, abs=0.05)
    assert ep.band_response_db("high_shelf", 10000, 3.0, 0.707, [90000])[0] == pytest.approx(3.0, abs=0.05)
    assert ep.band_response_db("high_shelf", 10000, 3.0, 0.707, [50])[0] == pytest.approx(0.0, abs=0.01)


def test_fit_reduces_tilt_error_monotonically_and_respects_step_clamp():
    delta = _tilt_delta(1.5)  # mix too bright, too thin: needs low boost, high cut
    fit = ep.fit_eq2_bands(delta, max_step_db=2.5)
    history = fit["history_db"]
    assert history[0] == pytest.approx(fit["rms_error_before_db"], abs=1e-3)
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:]))
    assert fit["rms_error_after_db"] < 0.5 * fit["rms_error_before_db"]
    assert len(fit["bands"]) == 7
    shapes = [b["shape"] for b in fit["bands"]]
    assert shapes == ["low_shelf"] + ["peaking"] * 5 + ["high_shelf"]
    for band in fit["bands"]:
        assert abs(band["gain_db"]) <= 2.5 + 1e-9
        assert 0.5 <= band["bw_q"] <= 4.0
    assert fit["bands"][0]["gain_db"] > 0 and fit["bands"][-1]["gain_db"] < 0
    assert fit["step_limited"]
    assert {e["band"] for e in fit["edits"]} <= set(range(1, 8))
    assert set(fit["edits"][0]) == {
        "band", "freq_hz", "gain_db", "bw_q", "shape", "target_width_norm", "delta_width_norm",
    }
    assert len(fit["width_param_targets"]) == len(fit["edits"])


def test_fit_iterations_converge_within_total_clamp():
    raw = _tilt_delta(1.5)  # the mix without any EQ
    measured, bands, errors = raw, None, []
    for _ in range(6):
        fit = ep.fit_eq2_bands(measured, current_bands=bands, max_step_db=2.5)
        # Simulate applying the EQ and re-measuring the mix.
        measured = [r + e for r, e in zip(raw, fit["eq_curve_db"])]
        for row in fit["bands"]:
            assert abs(row["delta_db"]) <= 2.5 + 1e-6
            assert abs(row["gain_db"]) <= 6.0 + 1e-9
        errors.append(fit["rms_error_after_db"])
        bands = [{"band": r["band"], "freq_hz": r["freq_hz"], "gain_db": r["gain_db"], "bw_q": r["bw_q"]}
                 for r in fit["bands"]]
    assert all(b <= a + 1e-3 for a, b in zip(errors, errors[1:]))
    assert errors[-1] <= 0.7
    assert fit["converged"]


def test_fit_with_flat_delta_makes_no_edits():
    fit = ep.fit_eq2_bands([0.0] * 30)
    assert fit["edits"] == []
    assert fit["rms_error_after_db"] == 0
    assert fit["converged"]


def test_fit_removes_actual_starting_response_before_constraining_frequency():
    measured = ep.band_response_db("peaking", 3000.0, 2.0, 1.0)
    fit = ep.fit_eq2_bands(measured, current_bands=[
        {"band": 2, "freq_hz": 3000.0, "gain_db": 2.0},
        {"band": 1, "freq_hz": 80.1, "gain_db": 0.0},
    ], fit_freq=False)
    assert fit["bands"][1]["before"]["freq_hz"] == 3000.0
    # Without the original EQ the mix is flat, so the new curve is the residual.
    assert fit["predicted_residual_db"] == fit["eq_curve_db"]
    edits = {edit["band"]: edit for edit in fit["edits"]}
    assert edits[1]["freq_hz"] == 80.0  # even a silent band below the usual edit threshold
    lo, hi = ep.EQ2_LAYOUT[1]["freq_range"]
    assert lo <= edits[2]["freq_hz"] <= hi


def test_fit_clamps_starting_frequency_to_input_nyquist():
    current = {"relative_db": [0.0] * ep.N_BANDS, "sample_rate": 48000}
    fit = ep.fit_eq2_bands(current, current, current_bands=[{"band": 7, "freq_hz": 30000}])
    assert fit["bands"][6]["before"]["freq_hz"] == 22800.0
    assert fit["edits"][0]["freq_hz"] == 14000.0


def test_fit_rejects_bad_input():
    with pytest.raises(ValueError):
        ep.fit_eq2_bands([0.0] * 29)
    with pytest.raises(ValueError):
        ep.fit_eq2_bands([0.0] * 30, max_step_db=0)
    with pytest.raises(ValueError, match="Unknown target"):
        ep.spectral_delta_db([0.0] * 30, "not_a_genre")


def test_genre_target_delta_is_level_matched():
    flat = [10 * math.log10(1 / 30)] * 30
    spec = ep.spectral_delta_db(flat, "modern_trap")
    weighted_mean = sum(d * w for d, w in zip(spec["delta_db"], spec["weights"])) / sum(spec["weights"])
    assert weighted_mean == pytest.approx(0.0, abs=1e-9)
    # A flat spectrum is bass-light compared with trap: delta is negative at the bottom.
    assert spec["delta_db"][2] < spec["delta_db"][-5]


# ---------------------------------------------------------------------------
# Limiter ceiling from true peak
# ---------------------------------------------------------------------------


def test_limiter_ceiling_accounts_for_intersample_overshoot():
    plan = ep.limiter_ceiling_plan(0.4, -1.6, ceiling_dbtp=-1.0, current_ceiling_db=0.0, margin_db=0.1)
    assert plan["intersample_overshoot_db"] == pytest.approx(2.0)
    assert plan["ceiling_db"] == pytest.approx(-3.1)
    assert plan["predicted_true_peak_max_dbtp"] <= -1.0
    assert not plan["true_peak_ok"]


def test_limiter_ceiling_rises_gently_when_there_is_headroom():
    plan = ep.limiter_ceiling_plan(-6.0, -6.2, ceiling_dbtp=-1.0, current_ceiling_db=-5.0, max_step_db=2.5)
    assert plan["ceiling_db"] == pytest.approx(-2.5)
    assert plan["change_db"] == pytest.approx(2.5)
    silent = ep.limiter_ceiling_plan(None, None)
    assert silent["change_db"] == 0.0
    with pytest.raises(ValueError):
        ep.limiter_ceiling_plan(-3, -3, ceiling_dbtp=1.0)


def test_limiter_ceiling_holds_while_over_the_ceiling():
    # The peak is over the ceiling although the limiter sits far below what the maths asks
    # for (bypassed limiter, clipping upstream): raising the ceiling would only let more
    # through, so it holds and says to check the chain.
    plan = ep.limiter_ceiling_plan(0.5, 0.5, ceiling_dbtp=-1.0, current_ceiling_db=-8.0, max_step_db=2.5)
    assert plan["ceiling_db"] == pytest.approx(-8.0) and plan["change_db"] == 0.0
    assert not plan["true_peak_ok"] and "chain order" in plan["reason"]
    near = ep.limiter_ceiling_plan(0.5, 0.5, ceiling_dbtp=-1.0, current_ceiling_db=-2.0, max_step_db=2.5)
    assert near["ceiling_db"] == pytest.approx(-2.0) and near["change_db"] == 0.0
    assert not near["true_peak_ok"] and "chain order" in near["reason"]
    # Lowering ignores the step limit.
    low = ep.limiter_ceiling_plan(0.4, -1.6, ceiling_dbtp=-1.0, current_ceiling_db=0.0, max_step_db=0.5)
    assert low["ceiling_db"] == pytest.approx(-3.1)


def test_true_peak_ceiling_from_real_intersample_peaks(tmp_path):
    np, sf = _audio()
    rate = 48000
    n = np.arange(rate * 2)
    # fs/4 sine at 45° phase: every sample sits at ±0.707 of the true peak (≈3 dB overshoot).
    x = 0.99 * np.sin(2 * np.pi * n / 4 + np.pi / 4)
    path = tmp_path / "isp.wav"
    sf.write(path, np.stack([x, x], axis=1), rate, subtype="FLOAT")
    plan = ep.plan_eq2_limiter_iteration(path, [0.0] * 30, ceiling_dbtp=-1.0)
    lim = plan["limiter"]
    assert lim["intersample_overshoot_db"] == pytest.approx(3.0, abs=0.3)
    assert lim["ceiling_db"] <= -1.0 - lim["intersample_overshoot_db"]
    assert lim["predicted_true_peak_max_dbtp"] <= -1.0
    assert lim["owned_tag"] == "fLMCP Limiter" and plan["eq"]["owned_tag"] == "fLMCP EQ2"


def test_plan_uses_injected_report_and_fits_reference(tmp_path):
    np, sf = _audio()
    from scipy import signal

    rate = 48000
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((rate * 4, 2)) * 0.1
    b, a = signal.butter(2, 3000, "high", fs=rate)
    mix = ref + signal.lfilter(b, a, ref, axis=0) * (10 ** (4 / 20) - 1)
    sf.write(tmp_path / "ref.wav", ref, rate)
    sf.write(tmp_path / "mix.wav", mix, rate)
    fake = {"true_peak_dbtp": -0.2, "sample_peak_dbfs": -0.9, "integrated_lufs": -12.0, "flags": []}
    plan = ep.plan_eq2_limiter_iteration(tmp_path / "mix.wav", str(tmp_path / "ref.wav"),
                                         report_fn=lambda p, t: fake)
    eq = plan["eq"]
    assert eq["rms_error_after_db"] < eq["rms_error_before_db"]
    assert sum(b["gain_db"] for b in eq["bands"][4:]) < 0  # cut the extra top end
    assert plan["limiter"]["ceiling_db"] == pytest.approx(-1.0 - 0.7 - 0.1)
    assert not plan["converged"]


def test_too_short_audio_is_refused_not_fitted(tmp_path):
    np, sf = _audio()
    rate = 48000
    blip = tmp_path / "blip.wav"
    sf.write(blip, np.stack([np.full(100, 0.3)] * 2, axis=1), rate)
    with pytest.raises(ValueError, match="too short"):
        ep.band_spectrum(blip)
    with pytest.raises(ValueError, match="too short"):
        ep.plan_eq2_limiter_iteration(blip, "modern_trap", report_fn=lambda p, t: {})
    # Just above the minimum still measures.
    ok = tmp_path / "ok.wav"
    n = int(ep.MIN_SPECTRUM_SECONDS * rate) + 1
    sf.write(ok, np.random.default_rng(1).standard_normal((n, 2)) * 0.1, rate)
    assert len(ep.band_spectrum(ok)["relative_db"]) == 30


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _song(tmp_path, np, sf, rate=44100):
    rng = np.random.default_rng(3)

    def part(sec, amp, tone):
        t = np.arange(int(sec * rate)) / rate
        x = rng.standard_normal((len(t), 2)) * amp
        return x + (np.sin(2 * np.pi * tone * t) * amp * 2)[:, None]

    x = np.concatenate([part(8, 0.02, 220), part(8, 0.15, 55), part(8, 0.04, 440)])
    path = tmp_path / "song.wav"
    sf.write(path, x, rate)
    return path


def test_analysis_duration_checked_before_decoding(tmp_path, monkeypatch):
    np, sf = _audio()
    wav = tmp_path / "long.wav"
    sf.write(str(wav), np.zeros((8000, 2)), 8000)
    monkeypatch.setattr(ep, "MAX_ANALYSIS_SECONDS", 1.0)
    assert ep._read_audio(wav)[0].dtype == np.float32
    monkeypatch.setattr(ep, "MAX_ANALYSIS_SECONDS", 0.5)
    monkeypatch.setattr(sf.SoundFile, "read", lambda *a, **kw: pytest.fail("decoded overlong audio"))
    with pytest.raises(ValueError, match="0.5 second analysis limit"):
        ep.analyze_sections(wav, bpm=120)
    with pytest.raises(ValueError, match="0.5 second analysis limit"):
        ep.render_spectrogram_png(wav)


def test_analyze_sections_intro_vs_drop_contrast(tmp_path):
    np, sf = _audio()
    path = _song(tmp_path, np, sf)
    out = ep.analyze_sections(path, markers=[{"time": 0, "name": "intro"}, {"time": 8, "name": "drop"},
                                             {"time": 16, "name": "outro"}])
    secs = out["sections"]
    assert [s["label"] for s in secs] == ["intro", "drop", "outro"]
    for key in ("start_sec", "end_sec", "integrated_lufs", "rms_dbfs", "true_peak_dbtp", "crest_db",
                "stereo_width", "low_end_correlation", "spectral_centroid_hz", "energy_score"):
        assert key in secs[0]
    assert secs[1]["integrated_lufs"] > secs[0]["integrated_lufs"] + 12
    assert secs[1]["energy_score"] > secs[0]["energy_score"]
    assert 0 <= min(s["energy_score"] for s in secs) <= max(s["energy_score"] for s in secs) <= 100
    c = out["contrast"]
    assert c["intro_index"] == 0 and c["drop_index"] == 1
    assert c["drop_vs_intro_lufs_delta"] == pytest.approx(
        secs[1]["integrated_lufs"] - secs[0]["integrated_lufs"], abs=0.02)
    assert c["dynamic_range_health"]["status"] in ("healthy", "extreme")
    assert out["envelope"]["lufs"] and out["reference"] is None
    json.dumps(out)  # JSON-clean


def test_analyze_sections_by_bars_and_reference(tmp_path):
    np, sf = _audio()
    path = _song(tmp_path, np, sf)
    rate = 44100
    flat = np.random.default_rng(4).standard_normal((rate * 24, 2)) * 0.05
    sf.write(tmp_path / "flat.wav", flat, rate)
    # 120 bpm, 4 bars of 4/4 = 8 s per section.
    out = ep.analyze_sections(path, bpm=120, bars_per_section=4, reference_path=tmp_path / "flat.wav")
    assert [s["start_sec"] for s in out["sections"]] == [0.0, 8.0, 16.0]
    assert out["reference"]["contrast"]["dynamic_range_health"]["status"] == "flat"
    comp = out["comparison"]
    assert len(comp) == 3 and comp[1]["lufs_delta"] > 0 > comp[0]["lufs_delta"]
    assert out["contrast"]["vs_reference"]["drop_vs_intro_lufs_delta_diff"] > 10
    with pytest.raises(ValueError):
        ep.analyze_sections(path)


def test_section_bounds_folds_short_tail():
    bounds = ep.section_bounds(17.0, bpm=120, bars_per_section=4)
    assert [b["start_sec"] for b in bounds] == [0.0, 8.0]
    assert bounds[-1]["end_sec"] == 17.0
    marked = ep.section_bounds(10.0, markers=[3.0, 3.01, 6.0, 12.0])
    assert [b["start_sec"] for b in marked] == [0.0, 3.0, 6.0]


# ---------------------------------------------------------------------------
# PNG renders
# ---------------------------------------------------------------------------


def test_encode_png_roundtrip():
    rgb = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9])
    data = ep.encode_png(2, 2, rgb)
    w, h, rows = _parse_png(data)
    assert (w, h) == (2, 2) and rows[0] == rgb[:6] and rows[1] == rgb[6:]
    with pytest.raises(ValueError):
        ep.encode_png(3, 2, rgb)
    with pytest.raises(ValueError):
        ep.png_dimensions(b"not a png at all, sorry" * 2)
    assert len(ep.colormap_lut()) == 256


def test_render_spectrogram_png(tmp_path):
    np, sf = _audio()
    path = _song(tmp_path, np, sf)
    out = ep.render_spectrogram_png(path, tmp_path / "out" / "spec.png", width=640, height=256,
                                    markers=[8, 16], return_base64=True)
    data = Path(out["path"]).read_bytes()
    assert base64.b64decode(out["base64"]) == data
    w, h, rows = _parse_png(data)
    assert (w, h) == (640, 256) == (out["width"], out["height"])
    assert len(set(rows[40])) > 10  # real image content
    assert not list((tmp_path / "out").glob("*.tmp"))
    with pytest.raises(ValueError):
        ep.render_spectrogram_png(path, width=10)
    with pytest.raises(ValueError):
        ep.render_spectrogram_png(path, height=5000)


@pytest.mark.parametrize("frames", [0, 1, 37, 4800])
def test_render_spectrogram_silent_and_short(tmp_path, frames):
    np, sf = _audio()
    path = tmp_path / "quiet.wav"
    sf.write(path, np.zeros((max(frames, 1), 2)), 48000)
    out = ep.render_spectrogram_png(path, width=128, height=96)
    assert out["silent"]
    w, h, rows = _parse_png(base64.b64decode(out["base64"]))
    assert (w, h) == (128, 96)


def test_render_section_comparison_png(tmp_path):
    np, sf = _audio()
    path = _song(tmp_path, np, sf)
    analysis = ep.analyze_sections(path, markers=[0, 8, 16], labels=["intro", "drop", "outro"],
                                   reference_path=path)
    out = ep.render_section_comparison_png(analysis, tmp_path / "cmp.png", width=800, height=300)
    w, h, rows = _parse_png(Path(out["path"]).read_bytes())
    assert (w, h) == (800, 300) and out["reference_sections"] == 3
    solo = ep.render_section_comparison_png(path, bpm=120, bars_per_section=4, width=320, height=200)
    assert _parse_png(base64.b64decode(solo["base64"]))[:2] == (320, 200)
    with pytest.raises(ValueError):
        ep.render_section_comparison_png({"sections": []})


# ---------------------------------------------------------------------------
# Project memory
# ---------------------------------------------------------------------------


def test_memory_path_next_to_flp_or_in_bridge(tmp_path):
    flp = tmp_path / "My Song.flp"
    assert pm.memory_path(flp) == tmp_path / "My Song.flmcp.json"
    assert pm.memory_path(None, project_name="Hello, World!", bridge_dir=tmp_path) == (
        tmp_path / "project_memory" / "hello-world.flmcp.json")
    assert pm.slugify("") == "untitled"


def test_memory_crud_roundtrip(tmp_path):
    flp = tmp_path / "beat.flp"
    mem = pm.load_memory(flp)
    assert mem["schema_version"] == 1 and mem["project_name"] == "beat" and mem["channel_roles"] == {}
    pm.update_roles(mem, {0: "kick", "1": {"role": "808", "mixer_track": 3, "notes": "glide"}})
    pm.update_roles(mem, {5: "bass"}, kind="mixer")
    pm.set_preferences(mem, target_lufs=-9, ceiling_dbtp=-1.0, favorite_plugins=["Serum", "serum", "Pro-Q 3"],
                       genre="trap")
    pm.set_musical_context(mem, key="F#", scale="minor", bpm=142, time_signature="4/4")
    pm.record_decision(mem, "mix", "Cut 300 Hz on the 808", details={"db": -2})
    path = pm.save_memory(mem)
    assert path == tmp_path / "beat.flmcp.json"
    assert not list(tmp_path.glob("*.tmp"))
    loaded = pm.load_memory(flp)
    assert loaded["channel_roles"]["0"]["role"] == "kick" and loaded["channel_roles"]["0"]["locked"]
    assert loaded["channel_roles"]["1"]["mixer_track"] == 3
    assert loaded["mixer_roles"]["5"]["role"] == "bass"
    assert loaded["producer_preferences"]["favorite_plugins"] == ["Serum", "Pro-Q 3"]
    assert loaded["musical_context"]["bpm"] == 142.0
    assert loaded["decisions"][0]["summary"] == "Cut 300 Hz on the 808"
    assert loaded["updated_at"]
    # Remove an entry.
    pm.update_roles(loaded, {"1": None})
    assert "1" not in loaded["channel_roles"]
    with pytest.raises(ValueError):
        pm.update_roles(loaded, {2: "banjo"})
    with pytest.raises(ValueError):
        pm.set_preferences(loaded, target_lufs=3)
    with pytest.raises(ValueError):
        pm.set_preferences(loaded, nope=1)


def test_memory_without_flp_uses_bridge_dir(tmp_path):
    mem = pm.load_memory(project_name="Untitled Jam", bridge_dir=tmp_path)
    pm.record_decision(mem, "composition", "Chords in F minor")
    path = pm.save_memory(mem, bridge_dir=tmp_path)
    assert path.parent == tmp_path / "project_memory"
    assert pm.load_memory(project_name="Untitled Jam", bridge_dir=tmp_path)["decisions"]


def test_corrupt_memory_is_moved_aside(tmp_path):
    flp = tmp_path / "x.flp"
    (tmp_path / "x.flmcp.json").write_text("{not json", encoding="utf-8")
    mem = pm.load_memory(flp)
    assert mem["channel_roles"] == {}
    assert list(tmp_path.glob("x.flmcp.json.corrupt-*"))


def test_unreadable_memory_is_left_in_place(tmp_path, monkeypatch):
    flp = tmp_path / "locked.flp"
    side = tmp_path / "locked.flmcp.json"
    mem = pm.load_memory(flp)
    pm.update_roles(mem, {0: "kick"})
    pm.save_memory(mem)
    saved = side.read_bytes()
    real_read = Path.read_bytes

    def locked(self):
        if self == side:
            raise PermissionError(13, "The process cannot access the file because it is being used")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    # A transient read failure answers defaults for this call and never renames the file.
    assert pm.load_memory(flp)["channel_roles"] == {}
    monkeypatch.undo()
    assert side.read_bytes() == saved
    assert not list(tmp_path.glob("*.corrupt-*"))
    assert pm.load_memory(flp)["channel_roles"]["0"]["role"] == "kick"


def test_unreadable_memory_is_never_overwritten_by_defaults(tmp_path, monkeypatch):
    flp = tmp_path / "locked.flp"
    side = tmp_path / "locked.flmcp.json"
    mem = pm.load_memory(flp)
    assert pm.READ_ERROR_KEY not in mem  # a new project has no read error
    pm.update_roles(mem, {0: "kick"})
    pm.save_memory(mem)
    assert pm.READ_ERROR_KEY not in pm.load_memory(flp)  # nor a normal load
    saved = side.read_bytes()
    real_read = Path.read_bytes

    def locked(self):
        if self == side:
            raise PermissionError(13, "Access is denied")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", locked)
    stale = pm.load_memory(flp)
    assert "Access is denied" in stale[pm.READ_ERROR_KEY]
    pm.record_decision(stale, "mix", "would wipe the kick role")
    with pytest.raises(OSError, match="Refusing to overwrite .*initial load failed"):
        pm.save_memory(stale)
    monkeypatch.undo()
    assert side.read_bytes() == saved
    assert pm.load_memory(flp)["channel_roles"]["0"]["role"] == "kick"


def test_corrupt_memory_quarantine_names_never_collide(tmp_path, monkeypatch):
    side = tmp_path / "x.flmcp.json"
    monkeypatch.setattr(pm.time, "time", lambda: 1_700_000_000.25)
    side.write_text("{one", encoding="utf-8")
    pm.load_memory(path=side)
    monkeypatch.setattr(pm.time, "time", lambda: 1_700_000_000.75)  # same second
    side.write_text("{two", encoding="utf-8")
    pm.load_memory(path=side)
    aside = sorted(tmp_path.glob("x.flmcp.json.corrupt-*"))
    assert [a.name for a in aside] == ["x.flmcp.json.corrupt-1700000000250000",
                                       "x.flmcp.json.corrupt-1700000000750000"]
    assert sorted(a.read_text(encoding="utf-8") for a in aside) == ["{one", "{two"]


def test_non_finite_memory_values_are_dropped_not_quarantined(tmp_path):
    side = tmp_path / "inf.flmcp.json"
    side.write_text(
        '{"schema_version": 1, "project_name": "inf", "updated_at": NaN,'
        ' "musical_context": {"bpm": Infinity, "key": "F#", "sections": [{"bar": NaN, "name": "drop"}]},'
        ' "producer_preferences": {"target_lufs": -Infinity, "ceiling_dbtp": -1.5, "genre": "trap"},'
        ' "channel_roles": {"0": {"role": "kick", "confidence": NaN, "mixer_track": 1},'
        '                   "1": {"role": "bass", "mixer_track": Infinity}},'
        ' "decisions": [{"kind": "mix", "summary": "x", "details": {"db": Infinity}}]}',
        encoding="utf-8",
    )
    mem = pm.load_memory(path=side)
    json.dumps(mem, allow_nan=False)  # what the Session Console does with it
    assert side.is_file() and not list(tmp_path.glob("*.corrupt-*"))
    assert mem["updated_at"] is None
    assert mem["musical_context"] == {"key": "F#", "scale": None, "bpm": None, "time_signature": None,
                                      "sections": [{"bar": None, "name": "drop"}]}
    # Only the bad preference is dropped; its neighbours survive.
    prefs = mem["producer_preferences"]
    assert prefs["target_lufs"] is None and prefs["ceiling_dbtp"] == -1.5 and prefs["genre"] == "trap"
    assert mem["channel_roles"]["0"]["role"] == "kick" and mem["channel_roles"]["0"]["confidence"] is None
    assert "1" not in mem["channel_roles"]  # Infinity is not a mixer track
    assert mem["decisions"][0]["details"] == {"db": None}

    with pytest.raises(ValueError, match="integer"):
        pm._opt_int(math.inf, "mixer_track")
    with pytest.raises(ValueError):
        pm.update_roles(pm.default_memory("x"), {0: {"role": "kick", "mixer_track": math.inf}})
    # A finite confidence is kept as written.
    kept = pm.normalize_memory({"channel_roles": {"2": {"role": "pad", "confidence": 0.8}}})
    assert kept["channel_roles"]["2"]["confidence"] == 0.8

    # A top level that isn't an object is still corrupt: moved aside.
    bad = tmp_path / "list.flmcp.json"
    bad.write_text("[Infinity]", encoding="utf-8")
    assert pm.load_memory(path=bad)["channel_roles"] == {}
    assert list(tmp_path.glob("list.flmcp.json.corrupt-*"))


def test_decisions_are_capped(tmp_path):
    mem = pm.default_memory("cap")
    for i in range(250):
        pm.record_decision(mem, "mix", f"step {i}")
    assert len(mem["decisions"]) == 200 and mem["decisions"][0]["summary"] == "step 50"
    with pytest.raises(ValueError):
        pm.record_decision(mem, "", "x")


def test_infer_channel_roles_respects_locked(tmp_path):
    channels = [
        {"index": 0, "name": "Kick 01"}, {"index": 1, "name": "808 Glide", "mixer_track": 2},
        {"index": 2, "name": "Snare Layer"}, {"index": 3, "name": "Open Hat"},
        {"index": 4, "name": "Vox Chop"}, {"index": 5, "name": "Sytrus", "plugin": "FL Keys"},
        {"index": 6, "name": "Riser FX"}, {"index": 7, "name": "Mystery"},
        {"index": 8, "name": "Warm Pad"}, {"index": 9, "name": "Arp 2"},
    ]
    mem = pm.default_memory("roles")
    pm.update_roles(mem, {0: {"role": "drums", "notes": "actually a full loop"}})  # user, locked
    inferred = pm.infer_channel_roles(channels, mem)
    assert inferred["0"]["role"] == "drums" and inferred["0"]["locked"]
    roles = {k: v["role"] for k, v in inferred.items()}
    assert roles == {"0": "drums", "1": "808", "2": "snare", "3": "hats", "4": "vocal", "5": "chords",
                     "6": "fx", "7": "other", "8": "pad", "9": "arp"}
    assert inferred["1"]["mixer_track"] == 2 and not inferred["1"]["locked"]
    pm.update_roles(mem, inferred, source="auto")
    assert mem["channel_roles"]["0"]["role"] == "drums" and mem["channel_roles"]["0"]["locked"]
    # Auto updates never overwrite a locked role, even when passed directly.
    pm.update_roles(mem, {0: "kick"}, source="auto")
    assert mem["channel_roles"]["0"]["role"] == "drums"
    assert pm.infer_channel_roles([{"index": 0, "name": "Kick"}])["0"]["role"] == "kick"


def test_resolve_role_targets(tmp_path):
    mem = pm.default_memory("t")
    pm.update_roles(mem, pm.infer_channel_roles([
        {"index": 3, "name": "Kick", "mixer_track": 1}, {"index": 4, "name": "808", "mixer_track": 2},
        {"index": 5, "name": "Hats"}, {"index": 6, "name": "Lead"}]), source="auto")
    pm.update_roles(mem, {1: {"role": "kick", "notes": "layer"}})
    pm.update_roles(mem, {10: "bass"}, kind="mixer")
    kicks = pm.resolve_role_targets(mem, "kick")
    assert [k["channel"] for k in kicks] == [1, 3]  # locked first
    assert kicks[1]["mixer_track"] == 1
    low = pm.resolve_role_targets(mem, "low_end")
    assert {(t["source"], t["role"]) for t in low} == {
        ("channel_roles", "kick"), ("channel_roles", "808"), ("mixer_roles", "bass")}
    assert [t["mixer_track"] for t in low if t["source"] == "mixer_roles"] == [10]
    assert {t["role"] for t in pm.resolve_role_targets(mem, "drums")} == {"kick", "hats"}
    assert pm.resolve_role_targets(mem, "vocal") == []
    with pytest.raises(ValueError):
        pm.resolve_role_targets(mem, "kazoo")


def test_ears_pro_eof_marker_inf_sample_and_malformed_memory(tmp_path):
    np, sf = _audio()
    from fl_studio_mcp.tools import mixer as mixer_tools
    from test_fl_windows import Registrar

    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    wav = tmp_path / "mix.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")

    # Near-EOF marker rounds to `frames` and must be skipped instead of crashing.
    sec = ep.analyze_sections(wav, markers=[0.0, 0.999999])
    assert len(sec["sections"]) == 1

    # Single +Inf float sample must be rejected cleanly as non-finite instead of returning bogus spectral data.
    inf_sig = sig.copy()
    inf_sig[100] = np.float32(np.inf)
    inf_wav = tmp_path / "inf.wav"
    sf.write(str(inf_wav), np.stack([inf_sig, inf_sig], axis=1), sr, subtype="FLOAT")
    with pytest.raises(ValueError, match="non-finite"):
        ep.band_spectrum(inf_wav)

    # mixer_analyze_sections must refuse non-.png paths and input-audio collisions.
    reg = Registrar()
    mixer_tools.register(reg)
    fn = reg.tools["mixer_analyze_sections"]
    with pytest.raises(ValueError, match="\\.png"):
        fn(audio_path=str(wav), bpm=120.0, spectrogram_png=str(wav))
    existing_png = tmp_path / "exists.png"
    existing_png.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        fn(audio_path=str(wav), bpm=120.0, spectrogram_png=str(existing_png))

    # Malformed non-string flp_path in project memory must not crash load/normalize.
    bad = tmp_path / "bad.flmcp.json"
    bad.write_text('{"flp_path": true, "project_name": 123}', encoding="utf-8")
    loaded = pm.load_memory(path=bad)
    assert loaded["project_name"] == "untitled" and loaded["flp_path"] is None


# ---------------------------------------------------------------------------
# mixer_fit_eq2_master / mixer_analyze_sections tools
# ---------------------------------------------------------------------------


class FakeChain:
    """One mixer track's FX chain behind the bridge actions the apply step uses."""

    PARAMS = {
        "Fruity Parametric EQ 2": [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width", "type")],
        "Fruity Limiter": ["Limiter ceiling", "Limiter gain"],
        "Fruity Reeverb 2": ["Room size"],
    }
    SHAPES = {round(5 / 7, 6): "Low shelf", round(6 / 7, 6): "Peaking", 1.0: "High shelf"}

    def __init__(self, slots, unverified=()):
        self.slots = list(slots)
        self.unverified = set(unverified)
        self.calls = []
        self.shown = {}
        self.values = {}

    def names(self, action):
        return [a for a, _ in self.calls if a == action]

    def param(self, slot, name):
        return self.shown.get((slot, self.PARAMS[self.slots[slot]].index(name)))

    def load(self, track, plugin):
        self.slots.append(plugin)
        return {"ok": True, "track": track, "loaded": [{"slot": len(self.slots) - 1, "name": plugin}]}

    def call(self, action, **p):
        self.calls.append((action, p))
        if action == "mixer.fxSlots":
            return {"slots": [{"slot": i, "plugin_id": i, "valid": True, "name": n, "enabled": True, "mix": 1.0}
                              for i, n in enumerate(self.slots)]}
        if action == "project.saveUndo":
            return {"ok": True}
        assert p["location"] == "mixer"
        names = self.PARAMS[self.slots[p["slot"]]]
        if action == "plugins.findParam":
            needle = p["name_contains"].casefold()
            return {"matches": [{"idx": i, "name": n, "value": 0.5} for i, n in enumerate(names)
                                if needle in n.casefold()]}
        key = (p["slot"], p["param"])
        if action == "plugins.setParamValue":
            self.shown[key] = p["target"]
            return {"ok": True}
        if action == "plugins.setParam":
            self.values[key] = p["value"]
            shape_label = self.SHAPES.get(round(p["value"], 6))
            self.shown[key] = shape_label if shape_label is not None else f"{round(p['value'] * 100.0, 1):g}%"
            return {"ok": True}
        if action == "plugins.getParam":
            shown = self.shown.get(key)
            good = names[p["param"]] not in self.unverified
            val = self.values.get(key, 0.5) if good else 0.0
            return {"value": val, "value_string": shown if good else "0 dB",
                    "verified": good and p.get("target") == shown}
        raise AssertionError(action)


_EQ, _LIM = "Fruity Parametric EQ 2", "Fruity Limiter"
_PLAN = {
    "eq": {"plugin": _EQ, "edits": [
        {"band": 1, "freq_hz": 60.0, "gain_db": 1.5, "bw_q": 0.7, "shape": "low_shelf"},
        {"band": 3, "freq_hz": 310.0, "gain_db": -2.0, "bw_q": 1.4, "shape": "peaking"},
        {"band": 7, "freq_hz": 12000.0, "gain_db": 0.75, "bw_q": 0.7, "shape": "high_shelf"},
    ]},
    "limiter": {"plugin": _LIM, "ceiling_db": -3.1, "intersample_overshoot_db": 2.0},
}


@pytest.fixture
def checkpoints(monkeypatch):
    from fl_studio_mcp.tools import mixer as mixer_tools

    saved = []
    monkeypatch.setattr(mixer_tools.mix_session, "save",
                        lambda name, **kw: saved.append((name, kw)) or {"ok": True, "name": name})
    return saved


def test_apply_eq2_plan_writes_bands_and_ceiling_after_a_checkpoint(checkpoints):
    from fl_studio_mcp.tools import mixer as mixer_tools

    chain = FakeChain(["Fruity Reeverb 2", _EQ, _LIM])
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, False, chain.load)
    assert out["ok"] is True and out["applied"] is True and out["master_track"] == 0
    assert out["targets"] == {"eq": {"plugin": _EQ, "slot": 1, "loaded": False},
                              "limiter": {"plugin": _LIM, "slot": 2, "loaded": False}}
    # The scoped checkpoint and the undo step come before the first write.
    (name, kwargs), = checkpoints
    assert name.startswith("pre-eq2-master") and out["checkpoint"] == name and name in out["undo_hint"]
    assert kwargs == {"include_plugin_params": True, "track_indices": [0]}
    order = [a for a, _ in chain.calls]
    assert order.index("project.saveUndo") < order.index("plugins.findParam")
    assert chain.names("plugins.setParamValue") and len(chain.names("project.saveUndo")) == 1

    assert chain.param(1, "Band 1 type") == "Low shelf" and chain.param(1, "Band 1 freq") == "60 Hz"
    assert chain.param(1, "Band 1 level") == "1.5 dB"
    assert chain.param(1, "Band 3 type") == "Peaking" and chain.param(1, "Band 3 freq") == "310 Hz"
    assert chain.param(1, "Band 3 level") == "-2 dB"
    assert chain.param(1, "Band 7 type") == "High shelf" and chain.param(1, "Band 7 level") == "0.75 dB"
    assert chain.param(2, "Limiter ceiling") == "-3.1 dB"
    # Bands the plan leaves alone and band widths are untouched.
    assert chain.param(1, "Band 2 level") is None and chain.param(1, "Band 3 width") is None
    assert any("width" in w.lower() for w in out["warnings"])

    rows = out["applied_edits"]
    assert len(rows) == 10 and all(r["verified"] for r in rows)
    assert [(r["plugin"], r["param"], r["target"]) for r in rows][-1] == (_LIM, "Limiter ceiling", "-3.1 dB")
    assert {r["band"] for r in rows if r["plugin"] == _EQ} == {1, 3, 7}
    assert "error" not in out


def test_apply_eq2_plan_needs_the_plugins_or_auto_load(checkpoints):
    from fl_studio_mcp.tools import mixer as mixer_tools

    # Missing plugins without auto-load: nothing is saved, loaded or written.
    bare = FakeChain(["Fruity Reeverb 2"])
    out = mixer_tools._apply_eq2_limiter_plan(bare, _PLAN, 3, False, bare.load)
    assert out["ok"] is False and out["applied"] is False and out["applied_edits"] == []
    assert _EQ in out["error"] and _LIM in out["error"] and "track 3" in out["error"]
    assert "auto_load_plugins=True" in out["hint"] and "checkpoint" not in out
    assert [a for a, _ in bare.calls] == ["mixer.fxSlots"] and checkpoints == []

    # Auto-load puts the EQ in before the limiter and then writes to the new slots.
    out = mixer_tools._apply_eq2_limiter_plan(bare, _PLAN, 3, True, bare.load)
    assert out["ok"] is True and bare.slots == ["Fruity Reeverb 2", _EQ, _LIM]
    assert out["targets"]["eq"] == {"plugin": _EQ, "slot": 1, "loaded": True}
    assert out["targets"]["limiter"] == {"plugin": _LIM, "slot": 2, "loaded": True}
    assert checkpoints[0][1]["track_indices"] == [3]
    assert bare.param(2, "Limiter ceiling") == "-3.1 dB"

    # A load that fails stops before any parameter write and keeps the checkpoint to restore.
    stuck = FakeChain([_EQ])
    out = mixer_tools._apply_eq2_limiter_plan(stuck, _PLAN, 0, True, lambda track, plugin: {"ok": False, "error": "x"})
    assert out["ok"] is False and out["applied"] is False and _LIM in out["error"] and out["checkpoint"]
    assert not stuck.names("plugins.setParamValue")


def test_apply_eq2_plan_reports_unverified_writes_and_odd_chains(checkpoints):
    from fl_studio_mcp.tools import mixer as mixer_tools

    # A write whose readback disagrees makes the whole step not ok, and says how to go back.
    chain = FakeChain([_EQ, _LIM], unverified={"Band 3 level"})
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, False, chain.load)
    assert out["ok"] is False and out["applied"] is True
    assert out["error"] == "1 of 10 parameter writes were not verified"
    assert out["checkpoint"] in out["hint"]
    bad, = [r for r in out["applied_edits"] if not r["verified"]]
    assert (bad["param"], bad["band"]) == ("Band 3 level", 3)

    # A silent bounce leaves the limiter alone; the EQ after the limiter is flagged.
    silent = {"eq": _PLAN["eq"], "limiter": {"ceiling_db": 0.0, "intersample_overshoot_db": None}}
    chain = FakeChain([_EQ, _LIM, _EQ, _LIM])
    out = mixer_tools._apply_eq2_limiter_plan(chain, silent, 0, False, chain.load)
    assert out["ok"] is True and out["targets"]["eq"]["slot"] == 2 and out["targets"]["limiter"]["slot"] == 3
    assert all(r["plugin"] == _EQ for r in out["applied_edits"])
    assert any("Several instances" in w for w in out["warnings"])
    # Nothing written at all: every readback disagrees.
    chain = FakeChain([_EQ, _LIM], unverified=set(FakeChain.PARAMS[_EQ]) | {"Limiter ceiling"})
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, False, chain.load)
    assert out["ok"] is False and out["applied"] is False and out["checkpoint"]


def test_apply_eq2_plan_never_writes_an_eq_after_the_limiter(checkpoints):
    from fl_studio_mcp.tools import mixer as mixer_tools

    # Already in the wrong order: refused before any checkpoint, load or write.
    chain = FakeChain([_LIM, _EQ])
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, False, chain.load)
    assert out["ok"] is False and out["applied"] is False and out["applied_edits"] == []
    assert "after Fruity Limiter" in out["error"] and "before Fruity Limiter" in out["hint"]
    assert "checkpoint" not in out and checkpoints == [] and [a for a, _ in chain.calls] == ["mixer.fxSlots"]

    # An auto-loaded EQ 2 lands after the existing limiter: no writes, checkpoint kept.
    chain = FakeChain([_LIM])
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, True, chain.load)
    assert chain.slots == [_LIM, _EQ]
    assert out["ok"] is False and out["applied"] is True and out["loaded"] == [_EQ]
    assert out["targets"]["eq"]["slot"] == 1 and out["targets"]["limiter"]["slot"] == 0
    assert out["checkpoint"] == checkpoints[0][0] and out["checkpoint"] in out["hint"]
    assert not chain.names("plugins.setParamValue") and not chain.names("plugins.setParam")

    # A plan without EQ edits may still set the ceiling; the order is only flagged.
    lim_only = {"eq": {"edits": []}, "limiter": _PLAN["limiter"]}
    chain = FakeChain([_LIM, _EQ])
    out = mixer_tools._apply_eq2_limiter_plan(chain, lim_only, 0, False, chain.load)
    assert out["ok"] is True and chain.param(0, "Limiter ceiling") == "-3.1 dB"
    assert any("after the limiter" in w for w in out["warnings"])


def test_apply_eq2_plan_keeps_the_checkpoint_when_a_later_step_raises(checkpoints):
    from fl_studio_mcp.tools import mixer as mixer_tools

    def boom(track, plugin):
        raise RuntimeError("bridge timed out")

    chain = FakeChain([_EQ])
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, True, boom)
    assert out["ok"] is False and out["applied"] is False and "bridge timed out" in out["error"]
    assert out["checkpoint"] == checkpoints[0][0] and out["checkpoint"] in out["hint"]

    class NoUndo(FakeChain):
        def call(self, action, **p):
            if action == "project.saveUndo":
                raise TimeoutError("no answer")
            return super().call(action, **p)

    chain = NoUndo([_EQ, _LIM])
    out = mixer_tools._apply_eq2_limiter_plan(chain, _PLAN, 0, False, chain.load)
    assert out["ok"] is False and out["applied"] is False and out["checkpoint"] == checkpoints[1][0]
    assert "TimeoutError" in out["error"] and not chain.names("plugins.setParamValue")


def test_fit_eq2_master_tool_plans_offline_and_applies_on_request(tmp_path, monkeypatch, checkpoints):
    np, sf = _audio()
    from fl_studio_mcp import session_console
    from fl_studio_mcp.tools import audio as audio_tools, mixer as mixer_tools
    from test_fl_windows import Registrar

    sr = 48000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    sig = (0.3 * np.sin(2 * np.pi * 110.0 * t) + 0.05 * np.sin(2 * np.pi * 5000.0 * t)).astype(np.float32)
    wav = tmp_path / "mix.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")

    reg = Registrar()
    mixer_tools.register(reg)
    audio_tools.register(reg)
    fit = reg.tools["mixer_fit_eq2_master"]

    def no_bridge():
        raise AssertionError("the default plan must not touch FL")

    monkeypatch.setattr(mixer_tools, "get_client", no_bridge)
    plan = fit(audio_path=str(wav), target="modern_trap")
    assert len(plan["eq"]["bands"]) == 7 and plan["eq"]["edits"] and "ceiling_db" in plan["limiter"]
    assert not {"applied", "checkpoint", "applied_edits"} & set(plan) and checkpoints == []

    chain = FakeChain([_EQ, _LIM])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: chain)
    applied = fit(audio_path=str(wav), target="modern_trap", apply=True)
    assert applied["ok"] is True and applied["applied"] is True
    assert applied["checkpoint"].startswith("pre-eq2-master")
    edit = applied["eq"]["edits"][0]
    assert chain.param(0, f"Band {edit['band']} level") == f"{edit['gain_db']:g} dB"
    assert chain.param(0, f"Band {edit['band']} freq") == f"{edit['freq_hz']:g} Hz"
    assert chain.param(1, "Limiter ceiling") == f"{applied['limiter']['ceiling_db']:g} dB"
    # Default apply_width=True writes 4 params per edited band (type/freq/level/width) plus Limiter ceiling (+ optional gain).
    assert any(r["param"].endswith(" width") for r in applied["applied_edits"])
    assert len(applied["applied_edits"]) >= 4 * len(applied["eq"]["edits"]) + 1

    # Explicit apply_width=False preserves legacy 3-param-per-band behavior matching the offline plan.
    legacy_chain = FakeChain([_EQ, _LIM])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: legacy_chain)
    legacy_applied = fit(audio_path=str(wav), target="modern_trap", apply=True, apply_width=False)
    assert legacy_applied["eq"] == plan["eq"] and legacy_applied["limiter"] == plan["limiter"]
    assert legacy_applied["ok"] is True and legacy_applied["applied"] is True
    assert len(legacy_applied["applied_edits"]) >= 3 * len(plan["eq"]["edits"]) + 1
    assert not any(r["param"].endswith(" width") for r in legacy_applied["applied_edits"])
    with pytest.raises(ValueError, match="master_track"):
        fit(audio_path=str(wav), target="modern_trap", apply=True, master_track=-1)

    # Section analysis and loudness reports feed the Session Console's chart and gauges.
    session_console.clear_telemetry()
    try:
        # Two seconds at 240 BPM in 4/4 are two bars.
        sections = reg.tools["mixer_analyze_sections"](audio_path=str(wav), bpm=240.0, bars_per_section=1)
        assert len(sections["sections"]) == 2
        energy = session_console.latest_telemetry()["energy"]
        assert energy["axis_unit"] == "bar"
        assert [(s["start_bar"], s["end_bar"]) for s in energy["sections"]] == [(0.0, 1.0), (1.0, 2.0)]
        assert len(energy["current"]) == 4
        assert session_console.latest_telemetry()["meters"]["lufs_integrated"] is not None

        report = reg.tools["audio_loudness_report"](path=str(wav))
        assert session_console.latest_telemetry()["meters"] == {
            "lufs_integrated": report["integrated_lufs"], "true_peak_db": report["true_peak_dbtp"],
            "correlation": report["correlation"]}
        assert session_console.latest_telemetry()["energy"]["sections"] == energy["sections"]
    finally:
        session_console.clear_telemetry()


def test_fit_eq2_master_apply_plans_from_the_live_plugin_state(tmp_path, monkeypatch, checkpoints):
    np, sf = _audio()
    from fl_studio_mcp.tools import mixer as mixer_tools
    from test_fl_windows import Registrar

    sr = 48000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    sig = (0.3 * np.sin(2 * np.pi * 110.0 * t) + 0.05 * np.sin(2 * np.pi * 5000.0 * t)).astype(np.float32)
    wav = tmp_path / "mix.wav"
    sf.write(str(wav), np.stack([sig, sig], axis=1), sr, subtype="FLOAT")
    reg = Registrar()
    mixer_tools.register(reg)
    fit = reg.tools["mixer_fit_eq2_master"]

    # A non-flat EQ 2 and a -3 dB limiter are already on the master.
    chain = FakeChain([_EQ, _LIM])
    names = FakeChain.PARAMS[_EQ]
    live = {1: (60.0, 4.5), 3: (310.0, -5.0), 7: (12000.0, 3.0)}
    for band, (freq, gain) in live.items():
        chain.shown[(0, names.index(f"Band {band} freq"))] = f"{freq / 1000:g} kHz" if freq >= 1000 else f"{freq:g} Hz"
        chain.shown[(0, names.index(f"Band {band} level"))] = f"{gain:+.1f} dB"
    chain.shown[(1, 0)] = "-3.0 dB"
    monkeypatch.setattr(mixer_tools, "get_client", lambda: chain)

    out = fit(audio_path=str(wav), target="modern_trap", apply=True, max_step_db=1.0)
    assert out["live_state"] == {
        "eq_slot": 0, "limiter_slot": 1, "bands_read": 7, "widths_read": 7, "limiter_ceiling_db": -3.0,
    }
    expected_bands = [
        {"band": b, "width_norm": 0.5, "bw_q": round(ep.eq2_width_to_q(0.5), 3),
         **({"freq_hz": live[b][0], "gain_db": live[b][1]} if b in live else {})}
        for b in range(1, 8)
    ]
    expected = ep.plan_eq2_limiter_iteration(
        wav, "modern_trap", max_step_db=1.0,
        current_bands=expected_bands,
        current_limiter_ceiling_db=-3.0)
    assert out["eq"] == expected["eq"] and out["limiter"] == expected["limiter"]
    rows = {r["band"]: r for r in out["eq"]["bands"]}
    for band, (_, gain) in live.items():
        assert abs(rows[band]["gain_db"] - gain) <= 1.0 + 1e-6  # the step limit holds from the live gain
    assert out["limiter"]["current_ceiling_db"] == -3.0

    # Values passed by the caller win; a readback that doesn't parse falls back to the defaults.
    assert mixer_tools._parse_display("1.25 kHz", "hz") == 1250.0
    assert mixer_tools._parse_display("-3,5dB", "db") == -3.5
    assert mixer_tools._parse_display("Peaking", "db") is None and mixer_tools._parse_display(None, "hz") is None
    blank = FakeChain([_EQ, _LIM])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: blank)
    out = fit(audio_path=str(wav), target="modern_trap", apply=True, apply_width=False)
    assert out["live_state"]["bands_read"] == 0 and out["live_state"]["limiter_ceiling_db"] is None
    assert out["limiter"]["current_ceiling_db"] == 0.0
    given = FakeChain([_EQ, _LIM])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: given)
    out = fit(audio_path=str(wav), target="modern_trap", apply=True, current_bands=[],
              current_limiter_ceiling_db=-2.0)
    assert "live_state" not in out and len(given.names("mixer.fxSlots")) == 1  # no readback pass
    assert out["limiter"]["current_ceiling_db"] == -2.0


def test_analyze_sections_refuses_one_png_for_both_renders(tmp_path):
    np, sf = _audio()
    from fl_studio_mcp.tools import mixer as mixer_tools
    from test_fl_windows import Registrar

    path = _song(tmp_path, np, sf)
    reg = Registrar()
    mixer_tools.register(reg)
    same = tmp_path / "out.png"
    with pytest.raises(ValueError, match="different files"):
        reg.tools["mixer_analyze_sections"](audio_path=str(path), bpm=120.0, spectrogram_png=str(same),
                                            comparison_png=str(tmp_path / "sub" / ".." / "out.png"))
    assert not same.exists()


def test_fit_and_sections_tools_report_a_missing_audio_extra(tmp_path, monkeypatch):
    import importlib.util

    from fl_studio_mcp.tools import mixer as mixer_tools
    from test_fl_windows import Registrar

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in ("scipy", "soundfile") else real(name, *a, **k))
    assert mixer_tools._audio_deps_error() == {
        "ok": False, "error": "missing optional audio dependencies (scipy, soundfile)",
        "hint": 'pip install "flmcp-studio[audio]"'}
    reg = Registrar()
    mixer_tools.register(reg)
    # The guard answers before the file is even looked at, with nothing raised.
    nope = str(tmp_path / "nope.wav")
    for result in (reg.tools["mixer_fit_eq2_master"](audio_path=nope, target="modern_trap", apply=True),
                   reg.tools["mixer_analyze_sections"](audio_path=nope, bpm=120.0)):
        assert result["ok"] is False and result["hint"] == 'pip install "flmcp-studio[audio]"'
        assert "soundfile" in result["error"]
    monkeypatch.undo()
    assert mixer_tools._audio_deps_error() is None or "missing" in mixer_tools._audio_deps_error()["error"]


def test_fit_eq2_respects_nyquist_for_low_sample_rate(tmp_path):
    from fl_studio_mcp import ears_pro

    np, sf = _audio()
    rng = np.random.default_rng(7)
    for sr in (16000, 8000):
        wav = tmp_path / f"low_{sr}.wav"
        t = np.arange(sr, dtype=np.float64) / sr
        sig = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(sr)
        sf.write(str(wav), np.column_stack([sig, sig]), sr, subtype="PCM_24")
        fit = ears_pro.fit_eq2_bands(wav, "modern_trap")
        nyq_limit = 0.95 * (sr / 2.0)
        assert all(e["freq_hz"] <= nyq_limit for e in fit["edits"]), (sr, fit["edits"])
        if sr == 8000:
            # Band 7's 6..18 kHz range sits wholly above 3.8 kHz and must emit no edit.
            assert all(e["band"] != 7 for e in fit["edits"])


def test_modules_import_without_heavy_deps():
    import subprocess
    import sys

    code = ("import sys; import fl_studio_mcp.ears_pro, fl_studio_mcp.project_memory; "
            "bad=[m for m in ('numpy','scipy','soundfile','matplotlib','PIL') if m in sys.modules]; "
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------
# Calibrated EQ2 width, live apply, multi-step convergence & _media_candidates
# ---------------------------------------------------------------------------


def test_eq2_width_calibration_landmarks_monotonicity_and_roundtrip():
    # Exact landmarks on the calibrated log-Q curve.
    assert ep.q_to_eq2_width(1.0) == pytest.approx(0.5, abs=1e-9)
    assert ep.q_to_eq2_width(4.0) == pytest.approx(0.25, abs=1e-9)
    assert ep.q_to_eq2_width(0.5) == pytest.approx(0.625, abs=1e-9)
    assert ep.q_to_eq2_width(16.0) == pytest.approx(0.0, abs=1e-9)
    assert ep.q_to_eq2_width(0.0625) == pytest.approx(1.0, abs=1e-9)

    # Strictly monotonically decreasing: higher Q = narrower = lower normalized width.
    qs = [0.1, 0.5, 0.707, 1.0, 1.5, 2.0, 4.0, 8.0]
    widths = [ep.q_to_eq2_width(q) for q in qs]
    assert all(b < a for a, b in zip(widths, widths[1:]))
    for q, w in zip(qs, widths):
        assert ep.eq2_width_to_q(w) == pytest.approx(q, rel=1e-6)

    # Clamping at extremes & validation of bad values.
    assert ep.q_to_eq2_width(100.0) == 0.0 and ep.q_to_eq2_width(0.001) == 1.0
    assert ep.eq2_width_to_q(-0.2) == pytest.approx(16.0) and ep.eq2_width_to_q(1.5) == pytest.approx(0.0625)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ep.q_to_eq2_width(bad)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ep.eq2_width_to_q(bad)


def test_fit_eq2_bands_emits_width_targets_and_accepts_width_norm_input():
    delta = _tilt_delta(1.5)
    fit = ep.fit_eq2_bands(delta, current_bands=[{"band": 3, "freq_hz": 320.0, "gain_db": 0.0, "width_norm": 0.375}])
    b3 = fit["bands"][2]
    assert b3["before"]["bw_q"] == pytest.approx(2.0, abs=1e-3)
    assert b3["before"]["width_norm"] == pytest.approx(0.375, abs=1e-4)
    for row in fit["bands"]:
        assert 0.0 <= row["target_width_norm"] <= 1.0
        assert row["delta_width_norm"] == pytest.approx(
            row["target_width_norm"] - row["before"]["width_norm"], abs=1e-4
        )
    assert fit["width_param_targets"]
    first_w = fit["width_param_targets"][0]
    assert first_w["param"] == f"Band {first_w['band']} width"
    assert first_w["display"].endswith("%")


class _LiveEQChain(FakeChain):
    """FakeChain extended to store numeric normalized values for Band N width readback."""

    def __init__(self, slots, unverified=()):
        super().__init__(slots, unverified=unverified)
        self.norm_values: dict[tuple[int, int], float] = {}

    def call(self, action, **p):
        self.calls.append((action, p))
        if action == "mixer.fxSlots":
            return {"slots": [{"slot": i, "plugin_id": i, "valid": True, "name": n, "enabled": True, "mix": 1.0}
                              for i, n in enumerate(self.slots)]}
        if action == "project.saveUndo":
            return {"ok": True}
        names = self.PARAMS[self.slots[p["slot"]]]
        if action == "plugins.findParam":
            needle = p["name_contains"].casefold()
            return {"matches": [{"idx": i, "name": n, "value": self.norm_values.get((p["slot"], i), 0.5)}
                                for i, n in enumerate(names) if needle in n.casefold()]}
        key = (p["slot"], p["param"])
        pname = names[p["param"]]
        if action == "plugins.setParamValue":
            self.shown[key] = p["target"]
            return {"ok": True}
        if action == "plugins.setParam":
            val = float(p["value"])
            self.norm_values[key] = val
            if pname.endswith("type"):
                self.shown[key] = self.SHAPES[round(val, 6)]
            elif pname.endswith("width"):
                self.shown[key] = f"{round(val * 100)}%"
            return {"ok": True}
        if action == "plugins.getParam":
            good = pname not in self.unverified
            shown = self.shown.get(key)
            val = self.norm_values.get(key, 0.5)
            if not good:
                return {"value": 0.99, "value_string": "99%", "verified": False}
            return {
                "value": val,
                "value_string": shown,
                "verified": p.get("target") == shown if "target" in p else True,
            }
        raise AssertionError(action)


@pytest.mark.parametrize("with_width", [True, False])
@pytest.mark.parametrize("fault", [None, "short", "failed", "error", "duplicate"])
def test_eq2_pages_match_targeted_reads_and_fall_back_per_slot(with_width, fault):
    from fl_studio_mcp.tools.mixer import _read_eq2_limiter_state

    read = ep.read_eq2_limiter_state_live if with_width else _read_eq2_limiter_state
    chain = _LiveEQChain([_EQ, "Fruity Reeverb 2", _EQ, _LIM])
    chain.shown.update({(2, 0): "-1.2 dB", (2, 1): "1.5 kHz", (3, 0): "-0.7 dB", (3, 1): "2 dB"})
    chain.norm_values[2, 2] = 0.4
    expected = read(chain, 4)
    chain.calls.clear()
    batches = []

    def batch(actions):
        batches.append(actions)
        rows = []
        for action, loc in actions:
            assert action == "plugins.params" and loc["index"] == 4 and loc["location"] == "mixer"
            slot = loc["slot"]
            names = chain.PARAMS[chain.slots[slot]]
            params = [dict(idx=i, name=name, value=chain.norm_values.get((slot, i), 0.5),
                           value_string=chain.shown.get((slot, i))) for i, name in enumerate(names)]
            rows.append({"ok": True, "result": {"params": params, "total": len(params)}})
        page = rows[0]["result"]["params"]
        if fault == "short":
            page.pop()
        elif fault == "failed":
            rows[0] = {"ok": False, "error": "unavailable"}
        elif fault == "error":
            page[1] = {"idx": 1, "error": "unavailable"}
        elif fault == "duplicate":
            page[1] = page[0]
        return rows

    chain.call_batch = batch
    assert read(chain, 4) == expected
    assert len(batches) == 1 and [loc["slot"] for _, loc in batches[0]] == [2, 3]
    assert {p["slot"] for name, p in chain.calls if name.startswith("plugins.")} == (
        {2} if fault else set()
    )


def test_eq2_batch_transport_failures_are_not_partial_fits():
    chain = _LiveEQChain([_EQ])

    def batch(actions):
        raise TimeoutError("bridge unavailable")

    chain.call_batch = batch
    with pytest.raises(TimeoutError, match="bridge unavailable"):
        ep.read_eq2_limiter_state_live(chain)
    assert not chain.names("plugins.findParam")


@pytest.mark.parametrize("with_width", [False, True])
@pytest.mark.parametrize("fault", ["none", "once", "level", "frequency", "ceiling", "gain", "transport", "no_batch"])
def test_eq2_fit_observes_physical_limits_on_display_failure(
    tmp_path, monkeypatch, checkpoints, with_width, fault,
):
    """Exercise the real page/targeted read handlers and the registered apply path."""
    from test_bridge_handlers import bridge
    from test_fl_windows import Registrar

    from fl_studio_mcp.tools import mixer

    np, sf = _audio()
    audio = tmp_path / "tone.wav"
    sf.write(audio, .2 * np.sin(2 * np.pi * 12500 * np.arange(44100) / 44100), 44100)
    chain = _LiveEQChain([_EQ, _LIM])
    names = [chain.PARAMS[plugin] for plugin in chain.slots]
    key = (0, names[0].index("Band 7 level"))
    chain.shown.update({key: "+6 dB", (0, key[1]+1): "12 kHz", (1, 0): "-3 dB", (1, 1): "1 dB"})
    broken = {"level": key, "once": key, "frequency": (0, key[1]+1), "ceiling": (1, 0),
              "gain": (1, 1), "no_batch": key}.get(fault)
    failures = []

    def display(pid, idx, slot, *args):
        if (slot, pid) == broken and (fault != "once" or not failures):
            failures.append(pid)
            raise RuntimeError("unit display failed")
        return chain.shown.get((slot, pid), "")

    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((p["index"], p["slot"], False), None))
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda idx, slot, ug: len(names[slot]))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, idx, slot, ug: names[slot][i])
    monkeypatch.setattr(bridge.plugins, "getParamValue", lambda *args: .5)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    send = chain.call

    def call(action, **p):
        if action in ("plugins.params", "plugins.getParam") and not checkpoints:
            return bridge._execute(action, p)
        return send(action, **p)

    def batch(actions):
        if fault == "transport":
            raise TimeoutError("unit read timed out")
        return [{"ok": True, "result": call(a, **p)} for a, p in actions]

    monkeypatch.setattr(chain, "call", call)
    monkeypatch.setattr(chain, "call_batch", None if fault == "no_batch" else batch, raising=False)
    monkeypatch.setattr(mixer, "get_client", lambda: chain)
    reg = Registrar()
    mixer.register(reg)
    fit = reg.tools["mixer_fit_eq2_master"]
    args = dict(audio_path=str(audio), apply=True, target="house_club", apply_width=with_width, max_step_db=2.5)
    if fault not in ("none", "once"):
        with pytest.raises((RuntimeError, ValueError, TimeoutError), match="unit display failed|unit read timed out"):
            fit(**args)
        assert not checkpoints and not any(a.startswith("plugins.set") or a == "project.saveUndo" for a, _ in chain.calls)
        return
    result = fit(**args)
    assert len(failures) == int(fault == "once")
    assert result["ok"] and result["live_state"]["bands_read"] == (7 if with_width else 1)
    actual = float(chain.shown[key].split()[0])
    assert actual == pytest.approx(3.5), (actual, result["eq"]["bands"][-1])


@pytest.mark.parametrize("with_width", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("failure", [
    "omitted", "blank", "garbled", "frequency", "ceiling", "gain", "pair", "no_ceiling", "no_gain", "retry",
])
def test_eq2_incomplete_units(tmp_path, monkeypatch, checkpoints, with_width, batch, failure):
    """A failed findParam getter used to hide a +6 dB level from the planner."""
    from test_bridge_handlers import bridge
    from test_fl_windows import Registrar

    from fl_studio_mcp.tools import mixer

    np, sf = _audio()
    audio = tmp_path / "tone.wav"
    sf.write(audio, .2 * np.sin(2 * np.pi * 12500 * np.arange(44100) / 44100), 44100)
    chain = _LiveEQChain([_EQ, _LIM])
    names = [chain.PARAMS[plugin] for plugin in chain.slots]
    key = (0, names[0].index("Band 7 level"))
    for band in range(1, 8):
        chain.shown[0, names[0].index(f"Band {band} level")] = "0 dB"
        chain.shown[0, names[0].index(f"Band {band} freq")] = f"{60 * 2**band} Hz"
    chain.shown.update({key: "+6 dB", (0, key[1]+1): "12 kHz", (1, 0): "-3 dB", (1, 1): "1 dB"})
    broken = {"frequency": (0, key[1]+1), "ceiling": (1, 0), "gain": (1, 1),
              "no_ceiling": (1, 0), "no_gain": (1, 1)}.get(failure, key)
    attempts = []

    def value(pid, idx, slot, *args):
        if (slot, pid) == broken and failure in ("omitted", "retry"):
            attempts.append(pid)
            if len(attempts) <= (2 if failure == "omitted" else int(batch)):
                raise RuntimeError("unit value unavailable")
        return .7 if (slot, pid) in {key, (1, 0), (1, 1)} else .5

    def display(pid, idx, slot, *args):
        if failure == "pair" and (slot, pid) == (0, key[1]+1):
            return ""
        if failure.startswith("no_") and (slot, pid) == broken:
            return None
        if (slot, pid) == broken and failure not in ("retry", "omitted"):
            return "unavailable" if failure == "garbled" else ""
        return chain.shown.get((slot, pid), "")

    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((p["index"], p["slot"], False), None))
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda idx, slot, ug: len(names[slot]))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda i, idx, slot, ug: names[slot][i])
    monkeypatch.setattr(bridge.plugins, "getParamValue", value)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", display)
    send = chain.call

    def call(action, **p):
        if action in ("plugins.params", "plugins.getParam", "plugins.findParam") and not checkpoints:
            return bridge._execute(action, p)
        return send(action, **p)

    if batch:
        chain.call_batch = lambda actions: [{"ok": True, "result": call(a, **p)} for a, p in actions]
    monkeypatch.setattr(chain, "call", call)
    monkeypatch.setattr(mixer, "get_client", lambda: chain)
    reg = Registrar()
    mixer.register(reg)
    fit = reg.tools["mixer_fit_eq2_master"]
    args = dict(audio_path=str(audio), apply=True, target="house_club", apply_width=with_width, max_step_db=2.5)
    if failure == "retry":
        assert fit(**args)["ok"] and float(chain.shown[key].split()[0]) == pytest.approx(3.5)
    else:
        with pytest.raises(ValueError, match="(?i)band 7|limiter|gain"):
            fit(**args)
        assert not checkpoints and chain.shown[key] == "+6 dB"
        assert not any(a.startswith("plugins.set") or a == "project.saveUndo" for a, _ in chain.calls)


@pytest.mark.parametrize("with_width", [False, True])
@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("fault", ["name", "valid", "blank", "moved", "legacy", "apply", "ok"])
def test_eq2_slot_discovery(tmp_path, monkeypatch, checkpoints, with_width, slot, fault):
    """Losing an occupied slot for one read must not turn a bounded step into a jump."""
    from test_bridge_handlers import bridge
    from test_fl_windows import Registrar

    from fl_studio_mcp.tools import mixer

    np, sf = _audio()
    audio = tmp_path / "tone.wav"
    sf.write(audio, .2 * np.sin(2 * np.pi * 12500 * np.arange(44100) / 44100), 44100)
    chain = _LiveEQChain([_EQ, _LIM])
    names = [chain.PARAMS[plugin] for plugin in chain.slots]
    key = (0, names[0].index("Band 7 level"))
    chain.shown.update({key: "+6 dB", (0, key[1]+1): "12 kHz", (1, 0): "-9 dB", (1, 1): "0 dB"})
    scans = []

    def valid(track, i, *args):
        if i == slot and fault == "valid" and len(scans) == 1:
            raise RuntimeError("slot occupancy failed")
        return True

    def name(track, i, *args):
        if i == slot and len(scans) == 1 + (fault == "apply"):
            if fault in ("name", "apply", "legacy"):
                raise RuntimeError("slot name failed")
            if fault == "blank":
                return " "
        return chain.slots[i]

    monkeypatch.setattr(bridge.mixer, "getSlotCount", lambda *_: 2, raising=False)
    monkeypatch.setattr(bridge.mixer, "getTrackPluginId", lambda track, i: i + 1)
    monkeypatch.setattr(bridge.mixer, "getPluginMixLevel", lambda *_: .8, raising=False)
    monkeypatch.setattr(bridge.mixer, "isTrackSlotsEnabled", lambda *_: True, raising=False)
    monkeypatch.setattr(bridge.device, "getLinkedValue", lambda *_: 1.)
    monkeypatch.setattr(bridge.plugins, "isValid", valid)
    monkeypatch.setattr(bridge.plugins, "getPluginName", name)
    send = chain.call

    def call(action, **p):
        if action == "mixer.fxSlots":
            scans.append(p)
            result = bridge._execute(action, {"track": 0} if fault == "legacy" else p)
            if fault == "moved" and len(scans) == 1:
                result["slots"][slot]["valid"] = False
                result["slots"][slot]["name"] = None
            return result
        return send(action, **p)

    monkeypatch.setattr(chain, "call", call)
    monkeypatch.setattr(mixer, "get_client", lambda: chain)
    reg = Registrar()
    mixer.register(reg)
    fit = reg.tools["mixer_fit_eq2_master"]
    args = dict(audio_path=str(audio), apply=True, target="house_club", apply_width=with_width, max_step_db=2.5)
    if fault == "ok":
        assert fit(**args)["ok"]
        assert float(chain.shown[key].split()[0]) == pytest.approx(3.5)
        assert float(chain.shown[1, 0].split()[0]) == pytest.approx(-6.5)
        return
    try:
        result = fit(**args)
    except ValueError as exc:
        assert "slot" in str(exc).lower()
    else:
        assert not result["ok"] and not result["applied"]
    assert not checkpoints and chain.shown[key] == "+6 dB" and chain.shown[1, 0] == "-9 dB"
    assert not any(a.startswith("plugins.set") or a == "project.saveUndo" for a, _ in chain.calls)


@pytest.mark.parametrize("width", [False, True])
@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("fault", ["initial", "apply", "stable"])
def test_iteration_slots(tmp_path, monkeypatch, width, slot, fault):
    np, sf = _audio()
    audio = tmp_path / "tone.wav"
    sf.write(audio, .2 * np.sin(2 * np.pi * 12500 * np.arange(44100) / 44100), 44100)
    chain = _LiveEQChain([_EQ, _LIM])
    key = (0, chain.PARAMS[_EQ].index("Band 7 level"))
    chain.shown.update({key: "+6 dB", (0, key[1]+1): "12 kHz", (1, 0): "-9 dB", (1, 1): "0 dB"})
    scans, saved, restored = [], [], []
    send = chain.call

    def call(action, **p):
        result = send(action, **p)
        if action == "mixer.fxSlots":
            scans.append(p)
            if len(scans) == {"initial": 1, "apply": 2}.get(fault):
                result["slots"][slot].update(valid=False, name=None)
        return result

    monkeypatch.setattr(chain, "call", call)
    result = ep.converge_eq2_master(
        chain, lambda: audio, "house_club", max_iterations=2, max_step_db=2.5,
        save_checkpoint_fn=saved.append, restore_checkpoint_fn=restored.append, apply_width=width,
    )
    if fault == "stable":
        assert result["ok"] and float(chain.shown[key].split()[0]) == pytest.approx(3.5)
        assert float(chain.shown[1, 0].split()[0]) == pytest.approx(-6.5)
    else:
        assert not result["ok"] and "slot" in result["error"].lower()
        assert not restored and len(scans) == 2
        assert not any(a.startswith("plugins.set") or a == "project.saveUndo" for a, _ in chain.calls)


def test_apply_eq2_plan_live_writes_gain_freq_and_calibrated_width_with_clamping():
    chain = _LiveEQChain([_EQ, _LIM])
    plan = {
        "eq": {
            "plugin": _EQ,
            "edits": [
                {
                    "band": 1, "freq_hz": 60.0, "gain_db": 1.5, "bw_q": 0.707,
                    "shape": "low_shelf", "target_width_norm": ep.q_to_eq2_width(0.707),
                },
                {
                    # Extreme target_width_norm=0.02 should clamp safely to EQ2_WIDTH_SAFE_RANGE[0] (0.15).
                    "band": 3, "freq_hz": 320.0, "gain_db": -2.0, "bw_q": 12.0,
                    "shape": "peaking", "target_width_norm": 0.02,
                },
            ],
        },
        "limiter": {"plugin": _LIM, "ceiling_db": -1.4, "intersample_overshoot_db": 0.3},
    }

    res = ep.apply_eq2_plan_live(chain, plan, track=0, apply_width=True)
    assert res["ok"] is True and res["applied"] is True and res["width_applied"] is True
    # 2 bands * (type + freq + level + width) + 1 limiter ceiling = 9 writes
    assert len(res["applied_edits"]) == 9
    assert all(r["verified"] for r in res["applied_edits"])

    w_rows = {r["band"]: r for r in res["applied_edits"] if r["param"].endswith("width")}
    assert w_rows[1]["value"] == pytest.approx(ep.q_to_eq2_width(0.707), abs=1e-3)
    assert w_rows[3]["value"] == pytest.approx(ep.EQ2_WIDTH_SAFE_RANGE[0], abs=1e-4)
    assert w_rows[3]["clamped"] is True

    # Readback helper reads frequencies, levels, widths (converted to bw_q) and limiter ceiling.
    state = ep.read_eq2_limiter_state_live(chain, track=0)
    assert state["readback"]["widths_read"] == 7
    assert state["current_limiter_ceiling_db"] == pytest.approx(-1.4)
    b3_live = next(b for b in state["current_bands"] if b["band"] == 3)
    assert b3_live["width_norm"] == pytest.approx(ep.EQ2_WIDTH_SAFE_RANGE[0], abs=1e-4)
    assert b3_live["bw_q"] == pytest.approx(ep.eq2_width_to_q(ep.EQ2_WIDTH_SAFE_RANGE[0]), abs=1e-2)

    # Unverified width readback marks ok=False clearly.
    bad_chain = _LiveEQChain([_EQ, _LIM], unverified={"Band 3 width"})
    bad = ep.apply_eq2_plan_live(bad_chain, plan, track=0, apply_width=True)
    assert bad["ok"] is False and "1 of 9" in bad["error"]


def test_converge_eq2_master_multi_step_and_rollback_on_degradation_and_true_peak(tmp_path):
    np, sf = _audio()
    from scipy import signal

    sr = 48000
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((sr * 2, 2)).astype(np.float32) * 0.12
    b_hi, a_hi = signal.butter(2, 2500.0, "high", fs=sr)
    hi_part = signal.lfilter(b_hi, a_hi, ref, axis=0).astype(np.float32)

    def write_mix(name: str, boost_db: float, scale: float = 1.0) -> Path:
        p = tmp_path / name
        mix = (ref + hi_part * (10 ** (boost_db / 20.0) - 1.0)) * scale
        sf.write(str(p), mix, sr, subtype="FLOAT")
        return p

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), ref, sr, subtype="FLOAT")

    wav_bad = write_mix("step0.wav", 6.0)
    wav_mid = write_mix("step1.wav", 2.0)
    wav_good = write_mix("step2.wav", 0.2)
    wav_worse = write_mix("step_worse.wav", 9.0)

    # 1. Happy path: step 1 & step 2 strictly improve and converge cleanly without rollback.
    chain = _LiveEQChain([_EQ, _LIM])
    saved_cps: list[str] = []
    restored_cps: list[str] = []
    caps = iter([wav_bad, wav_mid, wav_good])
    safe_rep = {"true_peak_dbtp": -1.5, "sample_peak_dbfs": -1.7, "integrated_lufs": -12.0, "flags": []}

    ok_res = ep.converge_eq2_master(
        chain,
        lambda: next(caps),
        str(ref_wav),
        max_iterations=3,
        save_checkpoint_fn=saved_cps.append,
        restore_checkpoint_fn=restored_cps.append,
        report_fn=lambda p, t: safe_rep,
    )
    assert ok_res["ok"] is True and ok_res["rolled_back"] is False
    assert ok_res["converged"] is True and ok_res["best_iteration"] == 2
    assert ok_res["final_rms_error_db"] < ok_res["baseline_rms_error_db"]
    assert len(saved_cps) == 3 and restored_cps == []

    # 2. Spectral degradation on step 2 -> rolls back to step 1's best checkpoint!
    chain2 = _LiveEQChain([_EQ, _LIM])
    saved2, restored2 = [], []
    caps2 = iter([wav_bad, wav_mid, wav_worse])

    deg_res = ep.converge_eq2_master(
        chain2,
        lambda: next(caps2),
        str(ref_wav),
        max_iterations=3,
        save_checkpoint_fn=saved2.append,
        restore_checkpoint_fn=restored2.append,
        report_fn=lambda p, t: safe_rep,
    )
    assert deg_res["ok"] is True and deg_res["rolled_back"] is True
    assert deg_res["rollback_reason"] == "spectral_error_degraded"
    assert deg_res["best_iteration"] == 1
    assert restored2 == [saved2[1]]  # rolled back to step 1, NOT baseline!

    # 3. True-peak overshoot on step 2 -> rolls back to step 1's best checkpoint!
    chain3 = _LiveEQChain([_EQ, _LIM])
    saved3, restored3 = [], []
    caps3 = iter([wav_bad, wav_mid, wav_good])
    reps3 = iter([
        {"true_peak_dbtp": -1.4, "sample_peak_dbfs": -1.6, "integrated_lufs": -12.0, "flags": []},
        {"true_peak_dbtp": -1.3, "sample_peak_dbfs": -1.5, "integrated_lufs": -11.5, "flags": []},
        {"true_peak_dbtp": +0.6, "sample_peak_dbfs": -0.2, "integrated_lufs": -11.0, "flags": []},
    ])

    tp_res = ep.converge_eq2_master(
        chain3,
        lambda: next(caps3),
        str(ref_wav),
        max_iterations=3,
        ceiling_dbtp=-1.0,
        save_checkpoint_fn=saved3.append,
        restore_checkpoint_fn=restored3.append,
        report_fn=lambda p, t: next(reps3),
    )
    assert tp_res["ok"] is True and tp_res["rolled_back"] is True
    assert tp_res["rollback_reason"] == "true_peak_overshoot"
    assert tp_res["best_iteration"] == 1
    assert restored3 == [saved3[1]]


def test_media_candidates_emitted_when_pngs_are_written(tmp_path):
    np, sf = _audio()
    wav = _song(tmp_path, np, sf)
    spec_path = tmp_path / "spec.png"
    cmp_path = tmp_path / "cmp.png"

    # In-memory renders have no on-disk media candidates.
    mem_spec = ep.render_spectrogram_png(wav, width=128, height=96)
    assert mem_spec["_media_candidates"] == []

    # analyze_sections with PNG paths returns clean _media_candidates for MCP ImageContent.
    out = ep.analyze_sections(
        wav,
        bpm=120,
        bars_per_section=4,
        spectrogram_png=spec_path,
        comparison_png=cmp_path,
    )
    cands = out["_media_candidates"]
    assert len(cands) == 2
    by_kind = {c["kind"]: c for c in cands}
    assert set(by_kind) == {"spectrogram_png", "comparison_png"}
    assert Path(by_kind["spectrogram_png"]["path"]) == spec_path and spec_path.is_file()
    assert Path(by_kind["comparison_png"]["path"]) == cmp_path and cmp_path.is_file()
    assert by_kind["spectrogram_png"]["mime_type"] == "image/png"
    assert ep.collect_media_candidates(out, out["renders"]["spectrogram"]) == cands  # deduplicated


def test_ears_pro_package_modularization_and_compat(tmp_path, monkeypatch):
    import importlib

    assert hasattr(ep, "__path__"), "fl_studio_mcp.ears_pro must be a package"
    pkg_dir = Path(ep.__file__).parent
    assert Path(ep.__file__).name == "__init__.py"
    for sub in ("_dsp", "_profiles", "_eq2_fit", "_visuals"):
        mod = importlib.import_module(f"fl_studio_mcp.ears_pro.{sub}")
        assert getattr(ep, sub) is mod
        src_path = pkg_dir / f"{sub}.py"
        assert src_path.is_file()
        assert len(src_path.read_text(encoding="utf-8").splitlines()) < 650
    assert len((pkg_dir / "__init__.py").read_text(encoding="utf-8").splitlines()) < 650

    # Required public/private facade exports & aliases.
    for attr in (
        "GENRE_PROFILES",
        "PROFILE_NAMES",
        "EQ2_LAYOUT",
        "EQ2_BANDS",
        "EQ2_PLUGIN",
        "LIMITER_PLUGIN",
        "BAND_CENTERS",
        "band_spectrum",
        "spectral_delta_db",
        "fit_eq2_bands",
        "fit_eq2_master",
        "plan_eq2_limiter_iteration",
        "apply_eq2_plan_live",
        "read_eq2_limiter_state_live",
        "converge_eq2_master",
        "analyze_sections",
        "render_spectrogram_png",
        "render_section_comparison_png",
        "render_comparison_png",
        "encode_png",
        "png_dimensions",
        "_read_audio",
        "_genre_bands",
        "_Canvas",
    ):
        assert hasattr(ep, attr), f"Missing ears_pro facade export: {attr}"

    # Dynamic package-level monkeypatching is respected inside submodules.
    seen: list[str] = []
    monkeypatch.setattr(ep, "analyze_sections", lambda path, **kw: seen.append(str(path)) or {
        "sections": [{"index": 0, "label": "s1", "start_sec": 0.0, "end_sec": 2.0, "energy_score": 50.0}],
        "seconds": 2.0,
        "envelope": {"hop_sec": 0.5, "start_sec": 0.4, "lufs": [-20.0, -18.0]},
    })
    out = ep.render_comparison_png(tmp_path / "dummy.wav", width=128, height=96)
    assert seen == [str(tmp_path / "dummy.wav")]
    assert out["width"] == 128 and out["height"] == 96


def test_ears_pro_monkeypatch_parity_for_internal_hooks(tmp_path, monkeypatch):
    """[MR3-L12] Package-level monkeypatching of _atomic_write, _finish, _bridge_call, and _initial_bands works."""
    # 1. _atomic_write monkeypatch honored by _finish (and renderers)
    writes: list[tuple[Path, int]] = []
    orig_atomic = ep._atomic_write

    def fake_atomic(path, data):
        p = Path(path)
        writes.append((p, len(data)))
        return orig_atomic(p, data)

    monkeypatch.setattr(ep, "_atomic_write", fake_atomic)
    png_bytes = ep.encode_png(64, 64, bytes([10, 20, 30]) * (64 * 64))
    out_png = tmp_path / "hooked.png"
    res_fin = ep._finish(png_bytes, out_png, False, {"tag": "ok"}, media_kind="spectrogram_png")
    assert res_fin["path"] == str(out_png)
    assert writes == [(out_png, len(png_bytes))]

    # 2. _finish monkeypatch honored by render_section_comparison_png
    finish_calls: list[dict] = []
    monkeypatch.setattr(ep, "_finish", lambda png, out_p, ret_b64, extra, **kw: finish_calls.append(kw) or {"hooked": True, **extra})
    analysis = {
        "sections": [{"index": 0, "label": "s1", "start_sec": 0.0, "end_sec": 2.0, "energy_score": 50.0}],
        "seconds": 2.0,
        "envelope": {"hop_sec": 0.5, "start_sec": 0.4, "lufs": [-20.0, -18.0]},
    }
    cmp_res = ep.render_section_comparison_png(analysis, width=128, height=96)
    assert cmp_res["hooked"] is True and finish_calls == [{"media_kind": "comparison_png"}]

    # 3. _initial_bands monkeypatch honored by fit_eq2_bands
    init_calls: list[float] = []
    orig_init = ep._initial_bands

    def fake_init(current_bands, nyquist):
        init_calls.append(nyquist)
        return orig_init(current_bands, nyquist)

    monkeypatch.setattr(ep, "_initial_bands", fake_init)
    fit_res = ep.fit_eq2_bands([0.0] * 30)
    assert fit_res["converged"] is True and init_calls == [22050.0]

    # 4. _bridge_call monkeypatch honored by _profiles (_pick_eq2_limiter_slots, read_eq2_limiter_state_live)
    #    and _eq2_fit (apply_eq2_plan_live).
    bridge_actions: list[str] = []
    chain = _LiveEQChain([_EQ, _LIM])
    orig_bridge_call = ep._bridge_call

    def spy_bridge_call(bridge, action, **params):
        bridge_actions.append(action)
        return orig_bridge_call(bridge, action, **params)

    monkeypatch.setattr(ep, "_bridge_call", spy_bridge_call)
    state = ep.read_eq2_limiter_state_live(chain, track=0)
    assert state["readback"]["eq_slot"] == 0 and "mixer.fxSlots" in bridge_actions
    bridge_actions.clear()
    apply_res = ep.apply_eq2_plan_live(
        chain,
        {
            "eq": {
                "plugin": _EQ,
                "edits": [{"band": 1, "freq_hz": 60.0, "gain_db": 1.0, "bw_q": 0.707, "shape": "low_shelf"}],
            },
            "limiter": {"plugin": _LIM, "ceiling_db": -1.2, "intersample_overshoot_db": 0.1},
        },
        track=0,
    )
    assert apply_res["ok"] is True
    assert "project.saveUndo" in bridge_actions
    assert "plugins.setParamValue" in bridge_actions
    assert "plugins.setParam" in bridge_actions
