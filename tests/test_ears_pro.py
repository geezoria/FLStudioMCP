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
    assert set(fit["edits"][0]) == {"band", "freq_hz", "gain_db", "bw_q", "shape"}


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

    # Single +Inf float sample must not turn every spectral band into -150 dB floor.
    inf_sig = sig.copy()
    inf_sig[100] = np.float32(np.inf)
    inf_wav = tmp_path / "inf.wav"
    sf.write(str(inf_wav), np.stack([inf_sig, inf_sig], axis=1), sr, subtype="FLOAT")
    spec = ep.band_spectrum(inf_wav)
    assert max(spec["relative_db"]) > -60.0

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


def test_modules_import_without_heavy_deps():
    import subprocess
    import sys

    code = ("import sys; import fl_studio_mcp.ears_pro, fl_studio_mcp.project_memory; "
            "bad=[m for m in ('numpy','scipy','soundfile','matplotlib','PIL') if m in sys.modules]; "
            "assert not bad, bad")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
