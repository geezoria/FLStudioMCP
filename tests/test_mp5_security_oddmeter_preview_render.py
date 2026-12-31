"""Wave MP5-1 tests: Security (F1/F3/F4/F5), flp_preview /8 & /16 ev 234 speed fix,
causal sidechain & stem limiter halo, offline mute surgery & compact diff visibility,
fl_render Project Folder fix, and orchestral/chain/read-only bonuses."""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    fl_render,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_transaction,
    flp_writer,
    midi_to_flp,
    patch_mine,
    path_guard,
    song_arranger,
)
from fl_studio_mcp.flp_writer import _diff as flp_diff

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

needs_numpy = pytest.mark.skipif(not HAS_NUMPY, reason="numpy not installed")


@pytest.fixture(autouse=True)
def _disable_state_persistence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero leaked files in ~/.flmcp/state across all Wave MP5-1 tests."""
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")


# ---------------------------------------------------------------------------
# Helpers: synthetic FST / SMF / WAV builders
# ---------------------------------------------------------------------------


def _make_generator_fst(
    path: Path,
    *,
    plugin: str = "Sytrus",
    name: str = "TestPatch",
    state: bytes = b"SYTRUS_STATE_0001",
    sample_path: str | None = None,
    ver: str = "24.2.99.4720",
) -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, ver.encode("ascii") + b"\x00")
        + enc(28, 3)
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(name, True))
        + enc(155, 0)
        + enc(128, 0x336699)
    )
    if sample_path is not None:
        body += enc(196, s_enc(sample_path, True))
    body += enc(213, state)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    )
    return path


def _make_mixer_fst(path: Path, *, plugin: str = "Fruity Parametric EQ 2", ver: str = "24.2.99.4720") -> Path:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    body = (
        enc(199, ver.encode("ascii") + b"\x00")
        + enc(42, 0)
        + enc(204, s_enc("FX Chain", True))
        + enc(236, struct.pack("<III", 0, 0x4C, 0))
        + enc(201, s_enc(plugin, True))
        + enc(212, bytes(52))
        + enc(203, s_enc(plugin, True))
        + enc(155, 0)
        + enc(128, 0x565148)
        + enc(41, 0)
        + enc(213, b"PEQ2_STATE_BYTES")
        + enc(98, 0)
        + b"".join(enc(98, slot) for slot in range(1, 10))
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"FLhd" + struct.pack("<IHHH", 6, 48, 0, 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    )
    return path


def _vlq(n: int) -> bytes:
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _smf(*tracks: bytes, fmt: int = 1, ppq: int = 480) -> bytes:
    hdr = b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), ppq)
    body = b"".join(b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks)
    return hdr + body


def _tname(delta: int, name: str) -> bytes:
    raw = name.encode("utf-8")
    return _vlq(delta) + b"\xFF\x03" + _vlq(len(raw)) + raw


def _tempo(delta: int, bpm: float) -> bytes:
    us = int(round(60_000_000.0 / bpm))
    return _vlq(delta) + b"\xFF\x51\x03" + us.to_bytes(3, "big")


def _meter(delta: int, num: int, den: int) -> bytes:
    dd = {1: 0, 2: 1, 4: 2, 8: 3, 16: 4, 32: 5}[den]
    return _vlq(delta) + bytes([0xFF, 0x58, 0x04, num, dd, 24, 8])


def _note(delta: int, ch: int, pitch: int, vel: int, *, on: bool = True) -> bytes:
    st = (0x90 if on else 0x80) | (ch & 0x0F)
    return _vlq(delta) + bytes([st, pitch & 0x7F, vel & 0x7F])


_EOT = b"\x00\xFF\x2F\x00"


def _make_wav_bytes(sr: int = 22050, dur_sec: float = 0.05) -> bytes:
    n_frames = max(16, int(round(sr * dur_sec)))
    data_size = n_frames * 4
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, sr, sr * 4, 4, 16)
    samples = struct.pack("<h", 8000) * (n_frames * 2)
    data = struct.pack("<4sI", b"data", data_size) + samples
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def _read_wav_rms(wav_path: Path) -> tuple[float, int, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        sw = wf.getsampwidth()
        raw = wf.readframes(n_frames)
    arr = np.frombuffer(raw, dtype="<i2" if sw == 2 else "<i4").astype(np.float64)
    scale = 32768.0 if sw == 2 else 2147483648.0
    rms = float(np.sqrt(np.mean((arr / scale) ** 2))) if arr.size else 0.0
    return rms, n_frames, sr


def _set_writable(path: Path) -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetFileAttributesW(str(path), 0x80)
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)


# ---------------------------------------------------------------------------
# 1. [SEC-F1 HIGH] patch_id & sample_path FLMCP_ALLOWED_DIRS / path_guard
# ---------------------------------------------------------------------------


def test_sec_f1_patch_id_and_sample_path_blocked_outside_allowed_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting FLMCP_ALLOWED_DIRS blocks patch_id (cached-blob & NULL-blob) and concrete sample_path."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    db = tmp_path / "patches.sqlite"

    fst_allowed = _make_generator_fst(allowed / "AllowedLead.fst", name="AllowedLead", state=b"ALLOW_STATE")
    fst_outside = _make_generator_fst(outside / "OutsideLead.fst", name="OutsideLead", state=b"OUTSIDE_STATE")
    fst_outside_null = _make_generator_fst(
        outside / "OutsideBig.fst", name="OutsideBig", state=b"BIG_STATE" * 32,
    )
    fst_outside_mix = _make_mixer_fst(outside / "OutsideChain.fst")
    fst_allowed_bad_sample = _make_generator_fst(
        allowed / "BadSample.fst",
        name="BadSample",
        state=b"BAD_SAMPLE_STATE",
        sample_path=str(outside / "secret.wav"),
    )
    fst_allowed_macro = _make_generator_fst(
        allowed / "GoodMacro.fst",
        name="GoodMacro",
        state=b"GOOD_MACRO_STATE",
        sample_path=r"%FLStudioFactoryData%\Data\Patches\Packs\Drums\Kick.wav",
    )
    fst_allowed_bad_macro = _make_generator_fst(
        allowed / "BadMacro.fst",
        name="BadMacro",
        state=b"BAD_MACRO_STATE",
        sample_path=r"%FLStudioFactoryData%\..\..\Windows\win.ini",
    )

    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    idx_res = patch_mine.index_patches(roots=[allowed, outside], db_path=db)
    assert idx_res["ok"] is True

    # Force NULL ev212/ev213 on OutsideBig.fst to test the disk-reread codepath too.
    conn = sqlite3.connect(str(db))
    try:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "UPDATE patches SET ev212 = NULL, ev213 = NULL WHERE path = ?",
            (str(fst_outside_null.resolve()),),
        )
        conn.commit()
        rows = {Path(r["path"]).name: int(r["id"]) for r in conn.execute("SELECT id, path FROM patches").fetchall()}
    finally:
        conn.close()

    # Now confine all reads/writes to <tmp>/allowed ONLY.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    monkeypatch.setattr(patch_mine, "default_db_path", lambda: db)

    # Cached-blob channel row in <tmp>/outside MUST be blocked BEFORE returning blobs!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        patch_mine.get_patch_graft(rows[fst_outside.name], db_path=db)

    # NULL-blob channel row in <tmp>/outside MUST be blocked BEFORE re-reading disk!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        patch_mine.get_patch_graft(rows[fst_outside_null.name], db_path=db)

    # Mixer chain row in <tmp>/outside MUST be blocked!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        patch_mine.get_patch_graft(rows[fst_outside_mix.name], db_path=db)

    # Patch inside <tmp>/allowed whose sample_path points to <tmp>/outside MUST be blocked!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        patch_mine.get_patch_graft(rows[fst_allowed_bad_sample.name], db_path=db)

    # Traversal inside FL macro MUST be blocked!
    with pytest.raises(ValueError, match="parent-directory traversal"):
        patch_mine.get_patch_graft(rows[fst_allowed_bad_macro.name], db_path=db)

    # Legitimate patch inside <tmp>/allowed and safe %FLStudio macro MUST succeed!
    ok_graft = patch_mine.get_patch_graft(rows[fst_allowed.name], db_path=db)
    assert ok_graft["ok"] is True and ok_graft["plugin"] == "Sytrus"
    ok_macro = patch_mine.get_patch_graft(rows[fst_allowed_macro.name], db_path=db)
    assert ok_macro["ok"] is True and ok_macro["sample_path"].startswith("%FLStudioFactoryData%")

    # Also verify flp_builder._encode_grafted_channel guards concrete sample_path on pre-extracted patch_graft!
    forged_graft = {**ok_graft, "sample_path": str(outside / "exfil.wav")}
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        flp_builder.build_flp(
            allowed / "out.flp",
            channels=[{"name": "Forged", "patch_graft": forged_graft, "mixer_track": 1}],
            dry_run=True,
        )

    # And grafting outside patch_id via flp_builder MUST be blocked!
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        flp_builder.build_flp(
            allowed / "out2.flp",
            channels=[{"name": "Stolen", "patch_id": rows[fst_outside.name], "mixer_track": 1}],
            dry_run=True,
        )


# ---------------------------------------------------------------------------
# 2. [SEC-F3 HIGH] Bounded FLP reads before flp_parser._MAX_BYTES
# ---------------------------------------------------------------------------


def test_sec_f3_oversized_flp_never_calls_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With flp_parser._MAX_BYTES=8, none of the 4 FLP entrypoints read an oversized file."""
    big_flp = tmp_path / "oversized.flp"
    big_flp.write_bytes(b"FLhd" + b"\x00" * 64)

    midi_path = tmp_path / "tiny.mid"
    midi_path.write_bytes(_smf(_tempo(0, 120.0) + _EOT, _tname(0, "Lead") + _note(0, 0, 60, 100) + _note(480, 0, 60, 0, on=False) + _EOT))

    spy_calls: list[Path] = []
    real_read_bytes = Path.read_bytes

    def spy_read_bytes(self: Path) -> bytes:
        spy_calls.append(self.resolve())
        return real_read_bytes(self)

    monkeypatch.setattr(flp_parser, "_MAX_BYTES", 8)
    monkeypatch.setattr(Path, "read_bytes", spy_read_bytes)

    # 1) flp_builder.resolve_arrange_beats_per_bar
    with pytest.raises(ValueError, match="limit"):
        flp_builder.resolve_arrange_beats_per_bar(big_flp, None)

    # 2) flp_builder.summarize_inspect_flp
    summary = flp_builder.summarize_inspect_flp(
        {"ok": True, "ppq": 96, "patterns": [], "arrangements": [], "mixer_tracks": []},
        path=big_flp,
    )
    assert summary["ok"] is True

    # 3) midi_to_flp.compile_midi_to_flp
    with pytest.raises(ValueError, match="limit|parsed"):
        midi_to_flp.compile_midi_to_flp(
            midi_path,
            tmp_path / "out_midi.flp",
            source_path=big_flp,
            dry_run=True,
        )

    # 4) song_arranger.arrange_song_from_blueprint
    with pytest.raises(ValueError, match="limit|inspect"):
        song_arranger.arrange_song_from_blueprint(big_flp, commit=False)

    assert big_flp.resolve() not in spy_calls, f"Oversized FLP was passed to Path.read_bytes(): {spy_calls}"

    # Also verify TOCTOU protection when inspect_flp is mocked to succeed on song_arranger & midi_to_flp!
    fake_info = {
        "ok": True,
        "ppq": 96,
        "tempo": 120.0,
        "fl_version": "26.1.7",
        "time_signature": {"numerator": 4, "denominator": 4},
        "channels": [],
        "patterns": [],
        "arrangements": [{"index": 0, "clips": [], "tracks": [], "markers": []}],
        "mixer_tracks": [],
    }
    monkeypatch.setattr(flp_parser, "inspect_flp", lambda _p: dict(fake_info))
    with pytest.raises(ValueError, match="limit"):
        midi_to_flp.compile_midi_to_flp(midi_path, tmp_path / "out2.flp", source_path=big_flp, dry_run=True)
    with pytest.raises(ValueError, match="limit"):
        song_arranger.arrange_song_from_blueprint(big_flp, commit=False)
    assert big_flp.resolve() not in spy_calls


# ---------------------------------------------------------------------------
# 3. [SEC-F4 MEDIUM] _build_tempo_map algorithmic complexity DoS
# ---------------------------------------------------------------------------


@pytest.mark.timing
def test_sec_f4_build_tempo_map_200_clips_x_50_curved_points_fast_and_capped() -> None:
    """200 tempo clips x 50 curved points runs in < 100 ms and respects _MAX_TEMPO_KNOTS & horizon."""
    points_50 = [
        {
            "position_beats": float(i) * 0.25,
            "value": 0.2 + 0.15 * ((i % 5) / 4.0),
            "tension": 0.35 if (i % 2) else -0.25,
            "mode": "single_curve" if (i % 7) else "wave",
            "mode_code": 0 if (i % 7) else 6,
        }
        for i in range(50)
    ]
    channels = [{"index": 0, "envelope": {"points": points_50}}]
    links = [{"source_kind": "automation_clip", "kind": "tempo", "channel_index": 0}]

    # Case A: 200 sequential clips x 50 curved points = 10,000 raw knots.
    seq_placements = [
        {
            "clip_type": "automation_clip",
            "channel": 0,
            "position_ticks": i * 1200,
            "length_ticks": 1200,
            "start_offset_beats": 0.0,
        }
        for i in range(200)
    ]
    t0 = time.perf_counter()
    tmap_seq = flp_preview._build_tempo_map(
        base_tempo=120.0,
        ticks_per_quarter=96.0,
        ticks_per_bar=384.0,
        channels=channels,
        placements=seq_placements,
        automation_links=links,
        max_tick=200 * 1200,
    )
    elapsed_seq = time.perf_counter() - t0
    budget_sec = 0.5 if os.environ.get("CI") else 0.25
    assert elapsed_seq < budget_sec, f"Sequential 200x50 tempo map took {elapsed_seq * 1000:.1f} ms (>= {budget_sec * 1000:.0f} ms)"
    assert len(tmap_seq._knot_ticks) <= flp_preview._MAX_TEMPO_KNOTS

    # Case B: 200 heavily overlapping clips x 50 curved points (worst-case for naive O(S) scan!).
    ov_placements = [
        {
            "clip_type": "automation_clip",
            "channel": 0,
            "position_ticks": i * 12,
            "length_ticks": 1200,
            "start_offset_beats": 0.0,
        }
        for i in range(200)
    ]
    t1 = time.perf_counter()
    tmap_ov = flp_preview._build_tempo_map(
        base_tempo=120.0,
        ticks_per_quarter=96.0,
        ticks_per_bar=384.0,
        channels=channels,
        placements=ov_placements,
        automation_links=links,
        max_tick=3600,
    )
    elapsed_ov = time.perf_counter() - t1
    assert elapsed_ov < budget_sec, f"Overlapping 200x50 tempo map took {elapsed_ov * 1000:.1f} ms (>= {budget_sec * 1000:.0f} ms)"
    assert len(tmap_ov._knot_ticks) <= flp_preview._MAX_TEMPO_KNOTS

    # Case C: Render horizon scoping ignores far-future clips beyond max_tick.
    far_placements = [
        {
            "clip_type": "automation_clip",
            "channel": 0,
            "position_ticks": 0,
            "length_ticks": 384,
            "start_offset_beats": 0.0,
        },
        {
            "clip_type": "automation_clip",
            "channel": 0,
            "position_ticks": 5_000_000,
            "length_ticks": 384,
            "start_offset_beats": 0.0,
        },
    ]
    tmap_horizon = flp_preview._build_tempo_map(
        base_tempo=120.0,
        ticks_per_quarter=96.0,
        ticks_per_bar=384.0,
        channels=channels,
        placements=far_placements,
        automation_links=links,
        max_tick=768,
    )
    assert tmap_horizon._knot_ticks[-1] <= 768.0


# ---------------------------------------------------------------------------
# 4. [SEC-F5 MEDIUM] .wv subprocess hardening & streaming stem cleanup/limits
# ---------------------------------------------------------------------------


@needs_numpy
def test_sec_f5_wavpack_ffmpeg_caps_and_wvunpack_runaway_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ffmpeg gets -ac 2 -fs cap, stdout=DEVNULL, bounded stderr; runaway wvunpack is killed cleanly."""
    wv_file = tmp_path / "hit.wv"
    wv_file.write_bytes(b"wvpk" + b"\x00" * 64)
    wav_bytes = _make_wav_bytes(sr=22050, dur_sec=0.04)

    # 1) ffmpeg flags + DEVNULL + non-PIPE stderr.
    seen: list[dict[str, Any]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen.append({"argv": list(argv), "kwargs": dict(kwargs)})
        Path(argv[-1]).write_bytes(wav_bytes)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None)
    monkeypatch.setattr(subprocess, "run", fake_run)
    pcm, sr = flp_preview._decode_wavpack_fallback(wv_file, 5.0)
    assert sr == 22050 and pcm.shape[0] > 0
    argv = seen[0]["argv"]
    kw = seen[0]["kwargs"]
    assert "-ac" in argv and argv[argv.index("-ac") + 1] == "2"
    assert "-fs" in argv and argv[argv.index("-fs") + 1] == str(flp_preview.MAX_SAMPLE_FILE_BYTES * 4)
    assert kw.get("stdout") == subprocess.DEVNULL
    assert kw.get("stderr") != subprocess.PIPE

    # 2) wvunpack real Popen watchdog aborts runaway output before multi-GB expansion!
    monkeypatch.setattr(subprocess, "run", flp_preview._ORIG_SUBPROCESS_RUN)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/wvunpack" if cmd == "wvunpack" else None)
    monkeypatch.setattr(flp_preview, "MAX_SAMPLE_FILE_BYTES", 1024)  # cap = 4096 bytes

    killed = {"flag": False}
    seen_popen_argv: list[str] = []

    class FakeRunawayWvUnpack:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            seen_popen_argv.extend(cmd)
            assert kwargs.get("stdout") == subprocess.DEVNULL
            assert kwargs.get("stderr") != subprocess.PIPE
            out_wav = Path(cmd[cmd.index("-o") + 1])
            out_wav.write_bytes(b"\x00" * 8192)  # exceeds 4 * 1024 = 4096 cap!
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def kill(self) -> None:
            killed["flag"] = True
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            return self._rc if self._rc is not None else -9

    monkeypatch.setattr(subprocess, "Popen", FakeRunawayWvUnpack)
    with pytest.raises(flp_preview._WavPackUnavailableError, match="safety size cap"):
        flp_preview._decode_wavpack_fallback(wv_file, 5.0)
    assert killed["flag"] is True
    assert "-w" in seen_popen_argv
    assert any(a.startswith("--until=") for a in seen_popen_argv)


@needs_numpy
def test_sec_f5_streaming_stem_cap_min_chunk_error_and_finally_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """render_flp_preview enforces sub_chunk_n >= _AUTO_BLOCK_SIZE, stem cap, and unlinks temp stems on error."""
    flp = tmp_path / "four_tracks.flp"
    flp_builder.build_flp(
        flp,
        tempo=120.0,
        channels=[
            {"name": f"Lead{i}", "kind": "generator", "plugin": "3x Osc", "mixer_track": i}
            for i in range(1, 5)
        ],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [
                {"channel": i - 1, "midi": 60 + i, "start_bar": 0.0, "length_bars": 0.5}
                for i in range(1, 5)
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )

    # 1) sub_chunk_n < _AUTO_BLOCK_SIZE raises cleanly!
    with monkeypatch.context() as mp:
        # Force default_chunk_n buffer to pass first check while working_slots * buf exceeds tiny budget.
        mp.setattr(flp_preview, "_STREAM_CHUNK_SECONDS", 0.01)
        mp.setattr(flp_preview, "_MAX_MIXER_BUFFER_BYTES", 2048)  # 2048 // 3 // 8 = 85 < 128!
        with pytest.raises(ValueError, match="simultaneous track buffers|memory limit"):
            flp_preview.render_flp_preview(
                flp, output_path=tmp_path / "too_tight.wav", sample_rate=22050, max_seconds=1.0,
            )

    # 2) Open stem writer cap emits warning and bounds stems.
    with monkeypatch.context() as mp:
        mp.setattr(flp_preview, "_MAX_OPEN_STEM_WRITERS", 2)
        res_cap = flp_preview.render_flp_preview(
            flp,
            output_path=tmp_path / "capped.wav",
            sample_rate=22050,
            max_seconds=1.0,
            include_track_stems=True,
        )
        assert res_cap["ok"] is True
        assert len(res_cap["stems"]) == 2
        assert any("Track stem writer limit" in w for w in res_cap["warnings"])

    # 3) Error before final os.replace unlinks EVERY uncommitted stem .tmp.wav file!
    out_fail = tmp_path / "fail_cleanup.wav"
    stems_dir = tmp_path / "fail_cleanup_stems"
    real_replace = os.replace

    def fail_on_master_replace(src: Any, dst: Any) -> None:
        if Path(dst).resolve() == out_fail.resolve():
            raise OSError("Injected failure on master os.replace")
        real_replace(src, dst)

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", fail_on_master_replace)
        with pytest.raises(OSError, match="Injected failure"):
            flp_preview.render_flp_preview(
                flp,
                output_path=out_fail,
                sample_rate=22050,
                max_seconds=1.0,
                include_track_stems=True,
            )
    assert not list(tmp_path.glob("*.tmp.wav"))
    if stems_dir.exists():
        assert not list(stems_dir.glob("*.tmp.wav")), f"Leaked temp stems: {list(stems_dir.iterdir())}"


# ---------------------------------------------------------------------------
# 5. [R6-1 P1 #1] flp_preview ev 234 speed on /8 & /16 + [R6-6 P2 #1 & #2]
# ---------------------------------------------------------------------------


@needs_numpy
def test_r6_1_preview_7_8_tempo_automation_matches_theoretical_11_667s(tmp_path: Path) -> None:
    """midi_to_flp 7/8 120 -> 180 BPM at bar 5 matches 11.667 s total & 7.000 s bar-5 jump (< 15 ms)."""
    ppq = 480
    bar_ticks_midi = 7 * (ppq // 2)  # 7 eighth notes = 1680 ticks (3.5 quarters)
    t0_track = (
        _meter(0, 7, 8)
        + _tempo(0, 120.0)
        + _tempo(4 * bar_ticks_midi, 180.0)
        + _EOT
    )
    # 8 full bars of 7/8 notes spanning the entire 8-bar timeline (ending exactly at bar 9)
    note_events = bytearray(_tname(0, "Piano"))
    for bar in range(8):
        note_events += _note(0, 0, 60 + bar, 100)
        note_events += _note(bar_ticks_midi, 0, 60 + bar, 0, on=False)
    note_events += _EOT

    mid = tmp_path / "seven_eight_tempo.mid"
    mid.write_bytes(_smf(t0_track, bytes(note_events), ppq=ppq))
    flp = tmp_path / "seven_eight_tempo.flp"
    comp = midi_to_flp.compile_midi_to_flp(
        mid, flp, automate_tempo=True, auto_graft_factory=False, dry_run=False,
    )
    assert comp["ok"] is True

    graph = flp_preview.inspect_flp_render_graph(flp)
    assert graph["ok"] is True
    assert graph["ppq"] == 48
    assert graph["ticks_per_quarter"] == pytest.approx(96.0)
    assert graph["has_tempo_automation"] is True

    # Theoretical: 4 bars of 7/8 @ 120 BPM = 14 * 0.5 = 7.000 s
    #              4 bars of 7/8 @ 180 BPM = 14 / 3 = 4.6667 s
    #              Total = 11.6667 s (NOT +1752 ms drift!)
    expected_total_sec = 4 * 3.5 * (60.0 / 120.0) + 4 * 3.5 * (60.0 / 180.0)
    assert abs(graph["song_duration_sec"] - expected_total_sec) < 0.015, (
        f"7/8 tempo duration drift: got {graph['song_duration_sec']:.4f}s vs expected {expected_total_sec:.4f}s"
    )

    tmap = flp_preview._build_tempo_map(
        base_tempo=graph["tempo"],
        ticks_per_quarter=graph["ticks_per_quarter"],
        ticks_per_bar=graph["ticks_per_quarter"] * graph["beats_per_bar"],
        ev234_ticks_per_beat=float(graph["ppq"]),
        channels=graph["channels"],
        placements=graph["placements"],
        automation_links=graph["automation_links"],
        max_tick=graph["song_length_ticks"],
    )
    bar5_tick = 4 * 336  # 4 bars * 7/8 * 96 tpq = 1344 ticks
    assert abs(tmap.tick_to_sec(bar5_tick) - 7.0) < 0.015
    assert abs(tmap.tempo_at_tick(bar5_tick - 10) - 120.0) < 1.0
    assert abs(tmap.tempo_at_tick(bar5_tick + 10) - 180.0) < 1.0

    # Render full preview and verify WAV duration reflects 11.667 s (+ ~0.25 s release tail).
    wav_out = tmp_path / "seven_eight_tempo.wav"
    prev = flp_preview.render_flp_preview(flp, output_path=wav_out, sample_rate=16000, max_seconds=20.0)
    assert prev["ok"] is True
    _rms, n_frames, sr = _read_wav_rms(wav_out)
    wav_dur = n_frames / float(sr)
    assert abs(wav_dur - (expected_total_sec + 0.25)) < 0.05


@needs_numpy
@pytest.mark.parametrize(("num", "den", "expected_ppq"), [(7, 8, 48), (7, 16, 24)])
def test_r6_1_preview_odd_meter_fade_in_reaches_full_target_on_bar_4(
    tmp_path: Path, num: int, den: int, expected_ppq: int,
) -> None:
    """7/8 and 7/16 4-bar FadeIn automation reaches full level on bar 4 (NOT 0.5x / 0.25x speed)."""
    base_flp = tmp_path / f"base_{num}_{den}.flp"
    flp_builder.build_flp(
        base_flp,
        tempo=120.0,
        time_sig_num=num,
        time_sig_den=den,
        channels=[{"name": "Pad", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "Sustained",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 4.0}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        auto_graft_factory=False,
        dry_run=False,
    )

    # Use prepare_add_automation_args (exact same pipeline as flp_add_automation!) with a 4-bar FadeIn.
    fade_points = [{"bar": 0.0, "value": 0.0}, {"bar": 4.0, "value": 1.0}]
    pts, preset, eff_bpb, _fl_bpb, _prev = flp_builder.prepare_add_automation_args(
        base_flp,
        points=fade_points,
        curve_preset=None,
        curve_params=None,
        bars=4.0,
        beats_per_bar=None,
    )
    assert preset is None and pts is not None
    auto_flp = tmp_path / f"fade_{num}_{den}.flp"
    flp_builder.build_flp(
        auto_flp,
        source_path=base_flp,
        beats_per_bar=eff_bpb,
        channels=[{
            "name": "FadeIn",
            "kind": "automation_clip",
            "points": pts,
            "target": {"kind": "mixer_volume", "track": 1},
        }],
        placements=[{"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 4.0}],
        auto_graft_factory=False,
        dry_run=False,
    )

    graph = flp_preview.inspect_flp_render_graph(auto_flp)
    assert graph["ppq"] == expected_ppq
    tmap = flp_preview._build_tempo_map(
        base_tempo=graph["tempo"],
        ticks_per_quarter=graph["ticks_per_quarter"],
        ticks_per_bar=graph["ticks_per_quarter"] * graph["beats_per_bar"],
        ev234_ticks_per_beat=float(graph["ppq"]),
        channels=graph["channels"],
        placements=graph["placements"],
        automation_links=graph["automation_links"],
        max_tick=graph["song_length_ticks"],
    )
    lanes = flp_preview._build_automation_lanes(graph, tmap.base_sec_per_tick, tempo_map=tmap)
    vol_lane = lanes[("mixer_volume", 1, None, None, None, None)]
    bar_sec = tmap.bar_to_sec(2.0)  # duration of 1 bar
    val_start = flp_preview._eval_lane_at_time(vol_lane, 0.8, 0.01, graph["tempo"], tempo_map=tmap)
    val_mid = flp_preview._eval_lane_at_time(vol_lane, 0.8, 2.0 * bar_sec, graph["tempo"], tempo_map=tmap)
    val_end = flp_preview._eval_lane_at_time(vol_lane, 0.8, 3.98 * bar_sec, graph["tempo"], tempo_map=tmap)
    assert val_start < 0.05
    assert 0.45 <= val_mid <= 0.55, f"Expected ~0.50 at bar 3 start on {num}/{den}, got {val_mid:.3f}"
    assert val_end > 0.96, f"Expected full target (~1.0) at end of bar 4 on {num}/{den}, got {val_end:.3f}"

    # Verify rendered preview WAV actually ramps up and reaches full level in bar 4 (NOT 0.5x/0.25x speed)!
    wav_fade = tmp_path / f"fade_{num}_{den}.wav"
    res_fade = flp_preview.render_flp_preview(auto_flp, output_path=wav_fade, sample_rate=16000, max_seconds=12.0)
    assert res_fade["ok"] is True
    with wave.open(str(wav_fade), "rb") as wf:
        sr = wf.getframerate()
        arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").reshape(-1, 2).astype(np.float64) / 32768.0
    b1_n = int(round(bar_sec * sr))
    b4_start = int(round(3.0 * bar_sec * sr))
    b4_end = min(arr.shape[0], int(round(3.95 * bar_sec * sr)))
    rms_b1 = float(np.sqrt(np.mean(arr[:b1_n] ** 2)))
    rms_b4 = float(np.sqrt(np.mean(arr[b4_start:b4_end] ** 2)))
    assert rms_b4 > rms_b1 * 3.0, f"Bar 4 ({rms_b4:.4f}) should be far louder than Bar 1 ({rms_b1:.4f}) on {num}/{den}"


@needs_numpy
def test_r6_6_causal_sidechain_envelope_and_streaming_stem_limiter_halo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[R6-6 P2 #1 & #2] Causal sidechain envelope is seamless across chunks; streaming stems get halo overlap."""
    sr = 22050
    blk = flp_preview._AUTO_BLOCK_SIZE
    n_total = blk * 16
    rng = np.random.default_rng(42)
    kick = np.zeros((n_total, 2), dtype=np.float32)
    kick[blk * 6 : blk * 10] = 0.85 * rng.uniform(0.5, 1.0, size=(blk * 4, 2)).astype(np.float32)

    full_env, full_cur = flp_preview._compute_sidechain_envelope_blocks_stateful(kick, sr, blk, init_cur=0.0)
    split = blk * 8  # right in the middle of the kick transient!
    env_a, cur_a = flp_preview._compute_sidechain_envelope_blocks_stateful(kick[:split], sr, blk, init_cur=0.0)
    env_b, cur_b = flp_preview._compute_sidechain_envelope_blocks_stateful(kick[split:], sr, blk, init_cur=cur_a)

    # Causal continuity across chunk boundary: env_a[-1] == env_b[0] == cur_a, and matches full render!
    assert env_a[0] == pytest.approx(0.0)
    assert env_a[-1] == pytest.approx(cur_a, abs=1e-12)
    assert env_b[0] == pytest.approx(cur_a, abs=1e-12)
    assert cur_b == pytest.approx(full_cur, abs=1e-12)
    assert np.allclose(env_a, full_env[: len(env_a)], atol=1e-12)
    assert np.allclose(env_b, full_env[len(env_a) - 1 :], atol=1e-12)

    # [R6-6 P2 #2] Streaming stem limiter halo consistency: single-chunk vs forced multi-chunk.
    flp = tmp_path / "hot_stem.flp"
    flp_builder.build_flp(
        flp,
        tempo=120.0,
        channels=[
            {"name": "HotLeadA", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
            {"name": "HotLeadB", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1},
        ],
        patterns=[{
            "index": 1,
            "name": "Hot",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 2.0, "velocity": 1.0},
                {"channel": 1, "midi": 64, "start_bar": 0.0, "length_bars": 2.0, "velocity": 1.0},
                {"channel": 0, "midi": 67, "start_bar": 0.0, "length_bars": 2.0, "velocity": 1.0},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        mixer_tracks={"1": {"name": "HotBus", "volume": 1.0}},
        auto_graft_factory=False,
        dry_run=False,
    )

    out_single = tmp_path / "single.wav"
    res_single = flp_preview.render_flp_preview(
        flp, output_path=out_single, sample_rate=22050, max_seconds=2.0, include_track_stems=True,
    )
    out_multi = tmp_path / "multi.wav"
    with monkeypatch.context() as mp:
        mp.setattr(flp_preview, "_STREAM_CHUNK_SECONDS", 0.5)
        res_multi = flp_preview.render_flp_preview(
            flp, output_path=out_multi, sample_rate=22050, max_seconds=2.0, include_track_stems=True,
        )
    assert res_single["ok"] and res_multi["ok"]
    stem_s = Path(res_single["stems"]["1"]["path"])
    stem_m = Path(res_multi["stems"]["1"]["path"])
    with wave.open(str(stem_s), "rb") as ws, wave.open(str(stem_m), "rb") as wm:
        assert ws.getnframes() == wm.getnframes()
        a_s = np.frombuffer(ws.readframes(ws.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        a_m = np.frombuffer(wm.readframes(wm.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
    max_diff = float(np.max(np.abs(a_s - a_m)))
    assert max_diff < 0.015, f"Streaming stem diverged from single-chunk stem by {max_diff:.4f}"


# ---------------------------------------------------------------------------
# 6. [R6-1 P1 #2] Offline mute: bool mixer surgery & compact diff visibility
# ---------------------------------------------------------------------------


@needs_numpy
def test_r6_1_offline_mute_surgery_validation_and_compact_diff(tmp_path: Path) -> None:
    """Fresh build & tx set_mixer_tracks toggle ev 236 mute cleanly; compact diff surfaces mixer changes."""
    # Reject unknown keys and non-bool mute in _parse_mixer_tracks_spec!
    with pytest.raises(ValueError, match="unexpected field"):
        flp_builder._parse_mixer_tracks_spec({"1": {"bogus_knob": 0.5}})
    with pytest.raises(ValueError, match="mute"):
        flp_builder._parse_mixer_tracks_spec({"1": {"mute": "yes"}})
    with pytest.raises(ValueError, match="mute"):
        flp_builder._parse_mixer_tracks_spec({"1": {"mute": 1}})

    # 1) Fresh build with mute=True silences Insert 1 in flp_preview!
    fresh_muted = tmp_path / "fresh_muted.flp"
    flp_builder.build_flp(
        fresh_muted,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        mixer_tracks={"1": {"name": "MutedLead", "mute": True}},
        auto_graft_factory=False,
        dry_run=False,
    )
    g_fresh = flp_preview.inspect_flp_render_graph(fresh_muted)
    assert g_fresh["mixer_tracks"][1]["muted"] is True
    assert (g_fresh["mixer_tracks"][1]["flags"] & 0x08) == 0
    assert (g_fresh["mixer_tracks"][1]["flags"] & 0x04) == 0x04  # FX enable preserved
    r_fresh = flp_preview.render_flp_preview(
        fresh_muted, output_path=tmp_path / "fresh_muted.wav", sample_rate=16000, max_seconds=1.0,
    )
    assert r_fresh["ok"] is True and r_fresh["audit"]["silent"] is True

    # 2) Start unmuted, mute via flp_transaction set_mixer_tracks, check compact tx_preview diff!
    proj = tmp_path / "surgery.flp"
    flp_builder.build_flp(
        proj,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5}],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        mixer_tracks={"1": "Lead"},
        auto_graft_factory=False,
        dry_run=False,
    )
    r_before = flp_preview.render_flp_preview(
        proj, output_path=tmp_path / "before.wav", sample_rate=16000, max_seconds=1.0,
    )
    assert r_before["ok"] is True and r_before["audit"]["silent"] is False

    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    tx_id = mgr.begin(proj, label="Mute Insert 1")["tx_id"]
    with pytest.raises(ValueError, match="mute"):
        mgr.queue(tx_id, "set_mixer_tracks", mixer_tracks={"1": {"mute": 1}})
    mgr.queue(tx_id, "set_mixer_tracks", mixer_tracks={"1": {"name": "Lead (Muted)", "mute": True, "volume_db": -6.0}})
    pv = mgr.preview(tx_id)
    assert pv["ok"] is True
    compact = pv["diff"]
    assert compact["musically_identical"] is False
    assert compact["unclassified_binary_changes"] is False
    assert compact["mixer_params_changed"] is True
    assert compact["mixer_tracks"]["changed_count"] == 1
    assert compact["mixer_tracks"]["changed"][0]["index"] == 1
    assert compact["mixer_tracks"]["changed"][0]["changes"]["muted"] == {"before": False, "after": True}

    c_res = mgr.commit(tx_id, allow_inplace_update=True)
    assert c_res["ok"] is True
    r_muted = flp_preview.render_flp_preview(
        proj, output_path=tmp_path / "after_mute.wav", sample_rate=16000, max_seconds=1.0,
    )
    assert r_muted["ok"] is True and r_muted["audit"]["silent"] is True

    # 3) Unmute via set_mixer_tracks -> audible again and summarize_diff shows mute flip!
    tx2 = mgr.begin(proj, label="Unmute Insert 1")["tx_id"]
    mgr.queue(tx2, "set_mixer_tracks", mixer_tracks={"1": {"mute": False}})
    pv2 = mgr.preview(tx2, verbose_diff=True)
    assert pv2["ok"] is True
    s2 = flp_diff.summarize_diff(pv2["diff"])
    assert s2["musically_identical"] is False
    assert s2["unclassified_binary_changes"] is False
    assert s2["mixer_tracks"]["changed_count"] == 1
    assert s2["mixer_params_changed"] is False
    assert mgr.commit(tx2, allow_inplace_update=True)["ok"] is True
    r_unmuted = flp_preview.render_flp_preview(
        proj, output_path=tmp_path / "after_unmute.wav", sample_rate=16000, max_seconds=1.0,
    )
    assert r_unmuted["ok"] is True and r_unmuted["audit"]["silent"] is False


# ---------------------------------------------------------------------------
# 7. [R6-4 P1 #2] fl_render.render() on FL Studio default Project Folders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("platform", "flag", "folder", "fname"), [
    ("win32", "/", "MySong", "MySong.flp"),
    ("win32", "/", "MySong", "mysong.flp"),
    ("darwin", "-", "MySong", "MySong.flp"),
])
def test_r6_4_fl_render_project_folder_uses_bare_R_and_project_stem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    flag: str,
    folder: str,
    fname: str,
    run_fl_with: Any,
) -> None:
    """On <Song>/<Song>.flp Project Folders, fl_render passes bare /R (or -R) and reads <stem>.<fmt>."""
    proj_dir = tmp_path / folder
    proj_dir.mkdir()
    proj = proj_dir / fname
    proj.write_bytes(b"FLhd" + b"\x00" * 32)
    wav_bytes = _make_wav_bytes(sr=22050, dur_sec=0.04)

    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe" if platform == "win32" else "OsxFL"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render.sys, "platform", platform)

    seen_args: list[list[str]] = []

    if platform == "win32":
        def fake_run(args: list[str], **opts: Any) -> subprocess.CompletedProcess[bytes]:
            seen_args.append(list(args))
            assert args[1] == flag + "R"
            staging_dir = Path(args[3][2:])
            for fmt in args[2][2:].split(","):
                (staging_dir / f"{proj.stem}.{fmt}").write_bytes(wav_bytes if fmt == "wav" else b"ID3" + b"\x00" * 200)
            return subprocess.CompletedProcess(args, 0)

        run_fl_with(fake_run)
    else:
        monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
        monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.02)

        class FakeMacProc:
            def __init__(self, args: list[str], **opts: Any) -> None:
                seen_args.append(list(args))
                assert args[1] == flag + "R"
                staging_dir = Path(args[3][2:])
                for fmt in args[2][2:].split(","):
                    (staging_dir / f"{proj.stem}.{fmt}").write_bytes(wav_bytes if fmt == "wav" else b"ID3" + b"\x00" * 200)
                self._rc = 0

            def poll(self) -> int:
                return self._rc

            def wait(self, timeout: float | None = None) -> int:
                return self._rc

        monkeypatch.setattr(fl_render.subprocess, "Popen", FakeMacProc)

    res = fl_render.render(proj, formats=["wav", "mp3"], timeout_sec=10)
    assert res["ok"] is True
    assert seen_args and seen_args[0][1] == flag + "R"
    assert (proj_dir / f"{proj.stem}.wav").is_file()
    assert (proj_dir / f"{proj.stem}.mp3").is_file()
    assert not (tmp_path / "mix").exists()
    assert not (proj_dir / "mix").exists()


@needs_numpy
@pytest.mark.real_fl
@pytest.mark.skipif(
    sys.platform != "win32" or fl_render.executable() is None or fl_render.fl_instance_count() > 0,
    reason="Real FL64.exe test requires Windows with FL64 installed and interactive FL closed",
)
def test_r6_4_and_r6_1_real_fl64_project_folder_render_and_mute(tmp_path: Path) -> None:
    """Real FL64.exe renders <tmp>/MySong/MySong.flp without leaking /mix/ and obeys ev 236 mute."""
    pf = tmp_path / "MySong"
    pf.mkdir()
    proj = pf / "MySong.flp"
    flp_builder.build_flp(
        proj,
        tempo=120.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}],
        placements=[{"pattern": 1, "track": 1, "position_ticks": 0, "length_ticks": 96}],
        dry_run=False,
    )
    # Generous: FL starts slowly while the other tests keep every core busy.
    res_unmuted = fl_render.render(proj, timeout_sec=180)
    assert res_unmuted["ok"] is True, f"FL64 render failed on Project Folder: {res_unmuted}"
    assert Path(res_unmuted["output_path"]).is_file()
    assert not (tmp_path / "mix").exists(), "FL64 leaked <parent>/mix/<stem>.wav!"
    assert not (pf / "mix").exists(), "FL64 leaked <pf>/mix/<stem>.wav!"
    rms_unmuted, _, _ = _read_wav_rms(Path(res_unmuted["output_path"]))
    assert rms_unmuted > 0.005

    # Now mute Insert 1 offline via flp_builder and verify real FL64.exe renders silent!
    muted_proj = tmp_path / "MySongMuted" / "MySongMuted.flp"
    flp_builder.build_flp(
        muted_proj,
        source_path=proj,
        mixer_tracks={"1": {"mute": True}},
        dry_run=False,
    )
    res_muted = fl_render.render(muted_proj, timeout_sec=180)
    assert res_muted["ok"] is True, f"FL64 muted render failed: {res_muted}"
    rms_muted, _, _ = _read_wav_rms(Path(res_muted["output_path"]))
    assert rms_muted < 1e-5, f"Expected real FL64.exe muted Insert 1 to render silent, got rms={rms_muted}"


# ---------------------------------------------------------------------------
# 8. [R6-1 P2 bonuses] _MAX_CHAIN_TRACK=500, orchestral regex, early read-only
# ---------------------------------------------------------------------------


def test_r6_1_bonuses_chain_track_500_orchestral_roles_and_early_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _MAX_CHAIN_TRACK=500, orchestral role edge cases, and early read-only detection."""
    # 1) _MAX_CHAIN_TRACK == 500 across flp_builder & flp_transaction.
    assert flp_builder._MAX_CHAIN_TRACK == 500
    chain_fst = _make_mixer_fst(tmp_path / "HighTrackChain.fst")
    high_flp = tmp_path / "high_track.flp"
    res_build = flp_builder.build_flp(
        high_flp,
        tempo=120.0,
        channels=[{"name": "Synth200", "kind": "sampler", "mixer_track": 200}],
        mixer_chains={200: str(chain_fst)},
        dry_run=False,
    )
    assert res_build["ok"] is True
    info_high = flp_parser.inspect_flp(high_flp)
    assert info_high["mixer_tracks"][200]["slots"][0]["plugin"] == "Fruity Parametric EQ 2"

    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    tx_id = mgr.begin(high_flp, label="Graft track 201")["tx_id"]
    mgr.queue(tx_id, "graft_mixer_chain", mixer_track=200, patch_path=str(chain_fst))
    assert mgr.preview(tx_id)["ok"] is True

    # 2) Orchestral role regex edge cases (plus regression matrix).
    expected_roles = {
        "Contrabassoon": "woodwinds",
        "Contrabassoons": "woodwinds",
        "Bassoon": "woodwinds",
        "English Horn": "woodwinds",
        "Orchestral Bass Drum": "percussion",
        "Concert Bass Drum": "percussion",
        "Timpani": "percussion",
        "Bass Trombone": "brass",
        "Orchestral Brass": "brass",
        "French Horn": "brass",
        "Double Bass": "strings",
        "Contrabass": "strings",
        "Orchestral Strings": "strings",
        "Bass Drum": "drums",
        "808 Bass": "bass",
        "Bass Guitar": "bass",
    }
    for name, want_role in expected_roles.items():
        got = midi_to_flp.infer_midi_track_role(name=name)
        assert got == want_role, f"Track {name!r}: expected role {want_role!r}, got {got!r}"

    # Verify Contrabassoon also matches bassoon (NOT cello) in _VOICE_INSTRUMENT_TOKENS!
    cb_hints: list[str] = []
    for rx, hints in midi_to_flp._VOICE_INSTRUMENT_TOKENS:
        if rx.search("Contrabassoon"):
            cb_hints.extend(hints)
    assert "bassoon" in cb_hints and "cello" not in cb_hints

    # 3) Early is_file_read_only check before compiling in build_flp & arrange_flp (_clips.py).
    ro_build = tmp_path / "ro_build.flp"
    flp_builder.build_flp(ro_build, tempo=120.0, dry_run=False)
    src_arr = tmp_path / "src_arr.flp"
    flp_builder.build_flp(
        src_arr,
        tempo=120.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    ro_arr = tmp_path / "ro_arr.flp"
    flp_builder.build_flp(ro_arr, tempo=120.0, dry_run=False)

    os.chmod(ro_build, stat.S_IREAD)
    os.chmod(ro_arr, stat.S_IREAD)
    try:
        # Spy to ensure neither build_flp nor arrange_flp compiles/parses before failing!
        compile_called = {"build": False, "arrange": False}

        def spy_fresh(*a: Any, **kw: Any) -> bytes:
            compile_called["build"] = True
            raise AssertionError("Should not compile when out_file is read-only")

        def spy_inspect(*a: Any, **kw: Any) -> dict[str, Any]:
            compile_called["arrange"] = True
            raise AssertionError("Should not parse source when dst is read-only")

        with monkeypatch.context() as mp:
            mp.setattr(flp_builder, "_build_fresh_flp_bytes", spy_fresh)
            with pytest.raises(PermissionError, match=r"attrib -R|chmod u\+w|read-only"):
                flp_builder.build_flp(ro_build, tempo=130.0, overwrite=True, dry_run=False)
        assert compile_called["build"] is False

        with monkeypatch.context() as mp:
            mp.setattr(flp_parser, "_inspect", spy_inspect)
            with pytest.raises(PermissionError, match=r"attrib -R|chmod u\+w|read-only"):
                flp_writer.arrange_flp(
                    src_arr,
                    ro_arr,
                    placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
                    overwrite=True,
                    dry_run=False,
                )
        assert compile_called["arrange"] is False
    finally:
        _set_writable(ro_build)
        _set_writable(ro_arr)


def _write_sine_wav(path: Path, *, freq: float = 440.0, dur_sec: float = 0.35, sr: int = 22050) -> Path:
    import math

    n = max(1, int(sr * dur_sec))
    pcm = bytearray()
    for i in range(n):
        val = int(round(0.6 * 32767.0 * math.sin(2.0 * math.pi * freq * i / sr)))
        pcm.extend(struct.pack("<h", max(-32768, min(32767, val))))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(pcm))
    return path


def test_r7_f1_kit_builder_and_flp_builder_enforce_path_guard_on_db_and_patch_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R7-F1: audio_build_kit & flp_builder never bypass FLMCP_ALLOWED_DIRS or probe UNC via DB rows."""
    import sqlite3

    from fl_studio_mcp import kit_builder, patch_mine, sample_library

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    # Build an outside 808 .fst and an outside kick WAV, index both while unconfined, then confine to `allowed`.
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    outside_808 = _make_generator_fst(outside / "secret_808.fst", plugin="Sytrus", name="808 Sub")
    outside_wav = outside / "secret_trap_kick.wav"
    _write_sine_wav(outside_wav, freq=55.0, dur_sec=0.35)

    pm_db = tmp_path / "pm.sqlite"
    sl_db = tmp_path / "sl.sqlite"
    patch_mine.index_patches([outside], db_path=pm_db)
    # Also inject a UNC row directly into Patch Mine DB to ensure is_file() is NEVER called on UNC.
    with sqlite3.connect(str(pm_db)) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(patches)").fetchall()]
        path_col = "path" if "path" in cols else "source_path"
        row0 = conn.execute("SELECT * FROM patches LIMIT 1").fetchone()
        assert row0 is not None
        vals = dict(zip(cols, row0))
        vals.pop("id", None)
        vals[path_col] = r"\\attacker-smb.invalid\share\808.fst"
        vals["name"] = "UNC 808"
        if "role_tags" in vals:
            vals["role_tags"] = '["808","bass"]'
        ins_cols = ", ".join(vals.keys())
        ph = ", ".join("?" for _ in vals)
        conn.execute(f"INSERT INTO patches({ins_cols}) VALUES({ph})", tuple(vals.values()))
        conn.commit()
    sample_library.index_samples([outside], db_path=sl_db)

    # Now confine to `allowed` ONLY.
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(allowed))
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(pm_db))
    monkeypatch.setenv("FLMCP_SAMPLE_DB", str(sl_db))

    probed_unc: list[str] = []
    real_is_file = Path.is_file

    def spy_is_file(self: Path) -> bool:
        if "attacker-smb.invalid" in str(self):
            probed_unc.append(str(self))
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", spy_is_file)

    warnings: list[str] = []
    assert kit_builder._search_patch_808(pm_db, warnings) is None
    assert probed_unc == [], f"UNC path was probed before path_guard: {probed_unc}"

    proj = allowed / "work.flp"
    flp_builder.build_flp(proj, tempo=140.0, dry_run=False)
    kit_out = allowed / "kit_out"
    res = kit_builder.build_kit(
        style="trap",
        project_path=proj,
        output_dir=kit_out,
        db_path=sl_db,
        patch_db_path=pm_db,
        prefer_local_samples=True,
        use_patch_mine=True,
        graft_808_patch=True,
        preview_wav=False,
        commit=False,
    )
    assert res["ok"] is True
    for slot_info in res.get("slots") or []:
        p = str(slot_info.get("path") or "")
        assert str(outside) not in p, f"Outside sample leaked into kit: {slot_info}"
        assert slot_info.get("source") != "patch_mine", f"Outside patch_mine leaked: {slot_info}"

    # Defense-in-depth: direct flp_builder patch_path & mixer_chains reject outside paths.
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS|outside"):
        flp_builder.build_flp(
            allowed / "bypass1.flp",
            channels=[{"name": "X", "patch_path": str(outside_808)}],
            dry_run=True,
        )
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS|outside"):
        flp_builder.build_flp(
            allowed / "bypass2.flp",
            mixer_chains={"1": str(outside_808)},
            dry_run=True,
        )
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS|outside"):
        flp_builder.build_flp(
            allowed / "bypass3.flp",
            mixer_chains={"1": {"patch_path": str(outside_808)}},
            dry_run=True,
        )


def test_r7_surgical_midi_sixteenth_marker_mixer_patch_id_and_short_audio_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify R7 surgical fixes: /16 bar-0 marker omits ev 33/34, mixer_chains accepts patch_id, short WAV emits 0 warnings."""
    import warnings as py_warnings

    from fl_studio_mcp import audio_analysis, patch_mine

    # 1) midi_to_flp bar-0 marker omits redundant numerator/denominator so FL64 doesn't slow down 4x on /16.
    markers = midi_to_flp._build_timeline_markers(
        [{"tick": 0, "bar": 0.0, "bpm": 120.0}],
        [{"tick": 0, "bar": 0.0, "numerator": 15, "denominator": 16}],
        tick_scale=0.5,
        initial_bpm=120.0,
        ts_num=15,
        ts_den=16,
        warnings=[],
    )
    assert len(markers) == 1
    assert "numerator" not in markers[0] and "denominator" not in markers[0]
    assert "15/16" in markers[0]["name"]

    # 2) mixer_chains accepts {"patch_id": int} and enforces path_guard.
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)
    pm_db = tmp_path / "pm_mix.sqlite"
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(pm_db))
    chain_src = tmp_path / "chain_src.flp"
    flp_builder.build_flp(
        chain_src,
        tempo=128.0,
        mixer_chains={
            "1": {
                "slots": [{"slot": 0, "plugin": "Fruity Limiter", "ev212": b"\x00" * 16, "ev213": b"\x00" * 8}],
                "ev225_raw": b"",
            },
        },
        dry_run=False,
    )
    patch_mine.index_patches([tmp_path], db_path=pm_db)
    found = patch_mine.search_patches(kind="mixer", db_path=pm_db)
    assert found["results"], found
    mid = int(found["results"][0]["id"])
    out_chain = tmp_path / "chain_out.flp"
    res = flp_builder.build_flp(out_chain, tempo=128.0, mixer_chains={"2": {"patch_id": mid}}, dry_run=False)
    assert res["ok"] is True

    # 3) Short audible 50 ms one-shot emits 0 librosa UserWarnings in analyze_audio (when [audio] extra is installed).
    import importlib.util

    if importlib.util.find_spec("librosa") is not None:
        short_wav = tmp_path / "short_50ms.wav"
        _write_sine_wav(short_wav, freq=440.0, dur_sec=0.05)
        with py_warnings.catch_warnings(record=True) as caught:
            py_warnings.simplefilter("always")
            analysis = audio_analysis.analyze_audio(str(short_wav))
        assert analysis.duration_sec > 0.0
        nfft_warns = [w for w in caught if "n_fft" in str(w.message)]
        assert nfft_warns == [], f"Unexpected n_fft warnings on short audible WAV: {[str(w.message) for w in nfft_warns]}"
