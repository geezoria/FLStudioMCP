"""FLBench categories 7–10: sample_library, reliability, v1_compiler, v1_production."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Any

from .. import __version__
from ._common import (
    BenchmarkFailure,
    BenchmarkTask,
    _check,
    _env,
    _fl_container,
    _noise_burst,
    _patched,
    _repo_root,
    _sine,
    _src_dir,
    _task,
    _write_wav16,
    strict_exit_code,
)

# --------------------------------------------------------------------------- 7. sample_library


def _sample_pack(tmp: Path) -> dict[str, Path]:
    pack = tmp / "MyTrapKit"
    return {
        "808_fs": _write_wav16(pack / "808s" / "Dark_808_F#.wav", _sine(46.25, 0.9, decay=1.2)),
        "808_g": _write_wav16(pack / "808s" / "Sub_808_G.wav", _sine(49.0, 0.85, decay=1.3)),
        "hat": _write_wav16(pack / "Hats" / "Crisp_HiHat_01.wav", _noise_burst(0.18)),
        "loop": _write_wav16(pack / "Loops" / "Trap_Loop_140bpm_Cm.wav", _sine(110.0, 2.5, decay=0.2)),
        "pack": pack,
    }


def t_lib_incremental(tmp: Path) -> dict[str, Any]:
    from .. import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    r1 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r1["ok"] and r1["new"] == 4 and r1["total_indexed"] == 4, f"first index {r1}")
    r2 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r2["new"] == 0 and r2["updated"] == 0 and r2["unchanged_skipped"] == 4, f"re-index {r2}")
    _write_wav16(files["hat"], _noise_burst(0.30))
    st = files["hat"].stat()
    os.utime(files["hat"], (st.st_atime, st.st_mtime + 5))
    r3 = sample_library.index_samples(folders=[files["pack"]], db_path=db)
    _check(r3["updated"] == 1 and r3["unchanged_skipped"] == 3 and r3["new"] == 0, f"modified re-index {r3}")
    return {"first_new": r1["new"], "skipped": r2["unchanged_skipped"], "modified_detected": r3["updated"],
            "categories": r1["categories"]}


def t_lib_key_bpm(tmp: Path) -> dict[str, Any]:
    from .. import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    sample_library.index_samples(folders=[files["pack"]], db_path=db)
    by_key = [r["filename"] for r in sample_library.search_samples(category="808", key="Gb", db_path=db)["results"]]
    _check(by_key == ["Dark_808_F#.wav"], f"Gb search {by_key}")
    half = [r["filename"] for r in sample_library.search_samples(bpm=70.0, bpm_tolerance=4.0, db_path=db)["results"]]
    double = [r["filename"] for r in sample_library.search_samples(bpm=280.0, bpm_tolerance=4.0, db_path=db)["results"]]
    exact = [r["filename"] for r in sample_library.search_samples(bpm=140.0, bpm_tolerance=2.0, db_path=db)["results"]]
    for label, got in (("half", half), ("double", double), ("exact", exact)):
        _check(got == ["Trap_Loop_140bpm_Cm.wav"], f"{label}-time search {got}")
    return {"Gb_matches": by_key, "half_time_70": half, "double_time_280": double}


def t_lib_similarity(tmp: Path) -> dict[str, Any]:
    from .. import sample_library

    files = _sample_pack(tmp)
    db = tmp / "samples.sqlite3"
    sample_library.index_samples(folders=[files["pack"]], db_path=db)
    sim = sample_library.search_samples(similar_to=str(files["808_fs"]), db_path=db)["results"]
    _check(sim and sim[0]["filename"] == "Sub_808_G.wav", f"nearest {[r['filename'] for r in sim]}")
    _check(sim[0]["similarity"] > sim[-1]["similarity"], "ranking not descending")
    _check(all(r["path"] != str(files["808_fs"].resolve()) for r in sim), "anchor returned as its own match")
    return {"ranking": [(r["filename"], round(r["similarity"], 3)) for r in sim]}


def t_lib_fade_in_pitch(tmp: Path) -> dict[str, Any]:
    from .. import sample_library

    sr = 22050
    n = int(4.0 * sr)
    fade = int(3.0 * sr)
    samples = [0.8 * min(1.0, i / fade) * math.sin(2.0 * math.pi * 110.0 * i / sr) for i in range(n)]
    path = _write_wav16(tmp / "Slow_Swell_Pad.wav", samples, sr)
    feats = sample_library._extract_features(path)
    _check(feats.get("root_note") == "A", f"root_note={feats.get('root_note')!r}")
    return {"expected": "A (110 Hz)", "root_note": feats.get("root_note"), "attack_ms": feats.get("attack_ms")}


def t_lib_ogg_in_wav(tmp: Path) -> dict[str, Any]:
    import io

    import numpy as np
    import soundfile as sf

    from .. import sample_library

    plain = _write_wav16(tmp / "plain_pcm.wav", _sine(220.0, 0.2))
    _check(sample_library._extract_embedded_ogg(plain) is None, "plain PCM WAV treated as Ogg")
    sr = 22050
    t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False, dtype=np.float32)
    data = (0.7 * np.sin(2.0 * np.pi * 65.4 * t) * np.exp(-4.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="OGG", subtype="VORBIS")
    payload = buf.getvalue()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 0x674F, 1, sr, sr * 2, 2, 16)
    junk = struct.pack("<4sI", b"LIST", 4) + b"INFO"
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    body = fmt_chunk + junk + data_chunk
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(body), b"WAVE") + body
    wrapped = tmp / "22in_Kick_C.wav"
    wrapped.write_bytes(riff)
    extracted = sample_library._extract_embedded_ogg(wrapped)
    _check(extracted is not None and extracted.startswith(b"OggS"), "embedded Ogg not found")
    _check(extracted[: len(payload)] == payload, "extracted payload differs")
    fake = tmp / "fake_tag.wav"
    fake.write_bytes(riff.replace(struct.pack("<H", 0x674F), struct.pack("<H", 0x0001), 1))
    _check(sample_library._extract_embedded_ogg(fake) is None, "PCM-tagged WAV treated as Ogg")
    return {"plain_rejected": True, "ogg_bytes": len(extracted), "fmt_tag": "0x674F"}


# --------------------------------------------------------------------------- 8. reliability


def t_rel_journal(tmp: Path) -> dict[str, Any]:
    from ..action_journal import ActionJournal

    j = ActionJournal(max_entries=20)
    j.mark_read_only("mixer_peaks")
    _check(j.record("mixer_peaks", {}) is None and j.record("fl_history", {}) is None, "read-only call journaled")
    e_inv = j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"volume_db": -3.0, "previous_db": 0.0})
    e_noop = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": True}, result={"ok": True, "dry_run": True})
    e_cp = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": False}, result={"ok": True, "checkpoint": "pre-intent-1"})
    e_fx = j.record("mixer_load_effect", {"track": 2, "plugin": "Fruity Limiter"}, result={"ok": True, "loaded": [{"slot": 3}]})
    e_undo = j.record("pattern_rename", {"index": 1, "name": "Verse"}, result={"ok": True})
    e_man = j.record("project_save", {}, result={"ok": True})
    e_fail = j.record("mixer_route", {"src_track": 1, "dst_track": 99}, ok=False, error="out of range")
    e_pre = j.record("plugin_next_preset", {"index": 0, "slot": -1, "location": "channel"}, result={"ok": True})
    _check(e_inv.strategy == "inverse" and e_inv.inverse == ("mixer.setVolumeDb", {"track": 1, "db": 0.0}), "volume inverse")
    _check(e_noop.strategy == "noop", "dry run not noop")
    _check(e_cp.strategy == "checkpoint" and e_cp.checkpoint == "pre-intent-1", "checkpoint")
    _check(e_fx.strategy == "inverse" and e_fx.inverse == ("mixer.setSlot", {"track": 2, "slot": 3, "enabled": False}), "fx inverse")
    _check(e_undo.strategy == "fl_undo", "fl_undo")
    _check(e_man.strategy == "manual", "manual")
    _check(e_fail.strategy == "noop" and not e_fail.ok, "failed write")
    _check(e_pre.strategy == "inverse" and e_pre.inverse[0] == "plugins.prevPreset", "preset inverse")
    hist = j.history(limit=20, include_failed=False)
    _check(hist["returned"] == 7 and hist["rollbackable_count"] == 5, f"history {hist['returned']}/{hist['rollbackable_count']}")
    strategies = sorted({e.strategy for e in (e_inv, e_noop, e_cp, e_fx, e_undo, e_man, e_fail, e_pre)})
    return {"strategies": strategies, "journaled": hist["returned"], "rollbackable": hist["rollbackable_count"]}


_MAC_REG_XML = """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg>
  <Key Name="Key1">
    <Key Name="HKEY_CURRENT_USER">
      <Key Name="Software">
        <Key Name="Image-Line">
          <Key Name="Shared">
            <Key Name="Paths">
              <Value Name="Shared data" Type="2">/Users/tester/Documents/Image-Line/</Value>
            </Key>
          </Key>
          <Key Name="FL Studio 26">
            <Key Name="General">
              <Value Name="Run counter" Type="2">2</Value>
            </Key>
            <Key Name="Devices">
              <Key Name="Audio output">
                <Value Name="Device name" Type="2">4Default audio device</Value>
                <Value Name="Sample rate" Type="2">44100</Value>
              </Key>
            </Key>
          </Key>
        </Key>
      </Key>
    </Key>
  </Key>
</XMLReg>
"""


def t_rel_mac_reg(tmp: Path) -> dict[str, Any]:
    import stat

    from .. import mac_reg

    reg = tmp / "reg.xml"
    reg.write_text(_MAC_REG_XML, encoding="utf-8")
    os.chmod(reg, 0o644)
    mode_before = stat.S_IMODE(reg.stat().st_mode)
    with _env(FLMCP_MAC_REG_XML=str(reg)):
        _check(mac_reg.fl_midi_inputs_mac() == [], "fresh reg.xml lists ports")
        changed = mac_reg.enable_fl_controller_mac(port="fLMCP")
        changed2 = mac_reg.enable_fl_controller_mac(port="IAC Bus 1")
        rows = mac_reg.fl_midi_inputs_mac()
    _check(changed == ["FL Studio 26/Devices/MIDI input/fLMCP"], f"changed {changed}")
    _check(changed2 == ["FL Studio 26/Devices/MIDI input/IAC Bus 1"], f"changed {changed2}")
    backup = tmp / "reg.xml.flmcp.bak"
    _check(backup.is_file() and backup.read_text(encoding="utf-8") == _MAC_REG_XML, "backup missing or overwritten")
    text = reg.read_text(encoding="utf-8")
    _check(text.startswith('<?xml version="1.0" encoding="UTF-8"?>'), "XML declaration lost")
    _check("/Users/tester/Documents/Image-Line/" in text and "4Default audio device" in text, "unrelated keys lost")
    _check(stat.S_IMODE(reg.stat().st_mode) == mode_before, "file permissions changed")
    row = next(r for r in rows if r["port"] == "fLMCP")
    _check(row["Type"] == "-3" and row["ScriptFolder"] == "fLMCP Bridge" and row["Enabled"] == "1", f"row {row}")
    missing = tmp / "nope.xml"
    broken = tmp / "broken.xml"
    broken.write_text("<XMLReg><unclosed", encoding="utf-8")
    _check(mac_reg.enable_fl_controller_mac(reg_path=missing) == [] and mac_reg.enable_fl_controller_mac(reg_path=broken) == [],
           "missing/corrupt reg.xml not handled")
    return {"ports": sorted(r["port"] for r in rows), "backup": True, "declaration_kept": True, "mode": oct(mode_before)}


def t_rel_resolve_preset(tmp: Path) -> dict[str, Any]:
    from .. import plugin_database

    user_p, factory_p, factory_m = tmp / "user", tmp / "factory", tmp / "factory_mix"
    for p in (
        user_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Cathedral.fst",
        factory_p / "Effects/Fruity Reeverb 2/Small Studio.fst",
        factory_p / "General purpose mastering.fst",
        factory_m / "General purpose mastering.fst",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"fst")
    p_roots = [("user", user_p), ("factory", factory_p)]
    _check(plugin_database.resolve_preset("cathedral", plugin="Fruity Reeverb 2", preset_roots=p_roots).source == "user",
           "user preset did not win")
    try:
        plugin_database.resolve_preset("General purpose mastering", kind="mixer", preset_roots=p_roots, mixer_roots=[])
        raise BenchmarkFailure("mixer preset resolved from effect roots")
    except ValueError:
        pass
    mix = plugin_database.resolve_preset("General purpose mastering", kind="mixer", preset_roots=p_roots,
                                         mixer_roots=[("factory", factory_m)])
    _check(Path(mix.path).resolve().parent == factory_m.resolve(), f"mixer preset from {mix.path}")

    udd, install = tmp / "udd", tmp / "fl"
    user_db = udd / "FL Studio" / "Presets" / "Plugin database" / "Effects" / "Dynamics"
    fac_db = install / "Data" / "Patches" / "Plugin database" / "Effects" / "Dynamics"
    for d in (user_db, fac_db):
        d.mkdir(parents=True, exist_ok=True)
    (user_db / "Fruity Limiter.fst").write_bytes(b"")
    (fac_db / "Fruity Limiter.fst").write_bytes(b"")
    (fac_db / "Fruity Compressor.fst").write_bytes(b"")
    with _env(FLMCP_USER_DATA_DIR=str(udd), FLMCP_FL_INSTALL_DIR=str(install)):
        names = [e.name for e in plugin_database.list_plugins()]
        limiter = next(e for e in plugin_database.list_plugins() if e.name == "Fruity Limiter")
    _check(names == ["Fruity Compressor", "Fruity Limiter"], f"plugins {names}")
    _check(limiter.path.resolve().is_relative_to(udd.resolve()), "factory entry overrode the user entry")
    return {"user_over_factory": True, "mixer_roots_isolated": True, "factory_plugins": names}


def t_rel_versions(tmp: Path) -> dict[str, Any]:
    import re

    root = _repo_root()
    version = __version__
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        from importlib.metadata import version as dist_version

        installed = dist_version("flmcp-studio")
        _check(installed == version, f"installed {installed} != {version}")
        return {"version": version, "source": "installed metadata"}
    found: dict[str, str | None] = {}
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject.read_text(encoding="utf-8"))
    found["pyproject.toml"] = m.group(1) if m else None
    bridge = (root / "fl_bridge" / "device_FLStudioMCP.py").read_text(encoding="utf-8")
    m = re.search(r'(?m)^BRIDGE_VERSION\s*=\s*"([^"]+)"', bridge)
    found["BRIDGE_VERSION"] = m.group(1) if m else None
    server = json.loads((root / "server.json").read_text(encoding="utf-8"))
    found["server.json"] = server.get("version")
    for i, pkg in enumerate(server.get("packages") or []):
        found[f"server.json packages[{i}]"] = pkg.get("version")
    manifest = json.loads((root / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    found["mcpb/manifest.json"] = manifest.get("version")
    mcpb_py = (root / "mcpb" / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', mcpb_py)
    found["mcpb/pyproject.toml"] = m.group(1) if m else None
    m = re.search(r'flmcp-studio==([0-9][^"\s]*)', mcpb_py)
    found["mcpb pin"] = m.group(1) if m else None
    bad = {k: v for k, v in found.items() if v != version}
    _check(not bad, f"version mismatch vs {version}: {bad}")
    return {"version": version, "checked": sorted(found)}


def t_rel_lazy_imports(tmp: Path) -> dict[str, Any]:
    import subprocess
    import sys

    heavy = ["numpy", "scipy", "librosa", "sounddevice", "soundfile", "torch", "demucs"]
    code = (
        "import json, sys\n"
        "import fl_studio_mcp.server, fl_studio_mcp.flbench\n"
        "from fl_studio_mcp.server import build_app\n"
        "build_app()\n"
        f"print(json.dumps(sorted(m for m in {heavy!r} if m in sys.modules)))\n"
    )
    src_dir = str(_src_dir())
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["FLMCP_TOOLSETS"] = "all"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp), env=env, timeout=120)
    _check(proc.returncode == 0, f"subprocess failed: {proc.stderr[-400:]}")
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    _check(not loaded, f"heavy modules imported at startup: {loaded}")
    return {"checked": heavy, "loaded": loaded}


# --------------------------------------------------------------------------- 9. v1_compiler


_GEN_STATE = bytes(range(64)) * 3
_FX_STATE = b"\x07" * 40 + b"\x01\x02"


def _write_patch_presets(root: Path) -> tuple[Path, Path]:
    """A Sytrus generator `.fst` and a 2-slot mixer-chain `.fst`, both synthetic."""
    from .. import flp_writer

    enc = flp_writer._encode_event

    def s(text: str) -> bytes:
        return flp_writer._encode_string(text, True)

    def version(text: str) -> bytes:
        return enc(199, (text + "\0").encode("ascii"))

    ev212 = bytes(52)
    gen_dir = root / "Generators" / "Sytrus"
    gen_dir.mkdir(parents=True, exist_ok=True)
    gen = gen_dir / "Deep Bass.fst"
    body = version("12.3.0.72") + enc(28, 3) + enc(201, s("Sytrus")) + enc(212, ev212)
    body += enc(203, s("Deep Bass")) + enc(155, 0) + enc(128, 0x2C9E3B) + enc(213, _GEN_STATE)
    gen.write_bytes(_fl_container(body, fmt=48))

    def slot(plugin: str, state: bytes, index: int, display: str | None = None) -> bytes:
        out = enc(201, s(plugin)) + enc(212, ev212)
        if display:
            out += enc(203, s(display))
        return out + enc(155, 0) + enc(128, 0x565148) + enc(41, 0) + enc(213, state) + enc(98, index)

    def pid(base: int, track: int, slot_index: int, offset: int) -> int:
        return ((base + (track << 6) + slot_index) << 16) | offset

    ev225 = b"".join(struct.pack("<III", 0, p, v) for p, v in (
        (pid(0x2000, 0, 0, 0x1F00), 1), (pid(0x2000, 0, 2, 0x1F01), 9000), (pid(0x2000, 0, 0, 0x1FC0), 10000),
    ))
    body = version("21.1.0.3682") + enc(42, 0) + enc(236, bytes(12))
    body += slot("Fruity Parametric EQ 2", _GEN_STATE, 0) + enc(98, 1)
    body += slot("Fruity Reeverb 2", _FX_STATE, 2, display="Big Room")
    body += b"".join(enc(98, i) for i in range(3, 10)) + enc(225, ev225)
    mixer = root / "Vocal Chain.fst"
    mixer.write_bytes(_fl_container(body, fmt=64))
    return gen, mixer


def t_v1_patch_mine(tmp: Path) -> dict[str, Any]:
    from .. import flp_builder, flp_parser, patch_mine

    lib = tmp / "presets"
    _write_patch_presets(lib)
    db = Path(os.environ["FLMCP_PATCH_MINE_DB"])
    _check(patch_mine.default_db_path() == db, f"Patch Mine DB escaped the sandbox: {patch_mine.default_db_path()}")
    _check(patch_mine.search_patches("bass")["results"] == [], "search before indexing returned hits")

    idx = patch_mine.index_patches([lib], include_factory=False, include_user=False, include_flps=False)
    _check(idx["scanned"] == 2 and idx["indexed"] == 2 and idx["errors"] == 0, f"index {idx}")
    _check(idx["patches"] == {"channel": 1, "mixer": 1}, f"patch counts {idx['patches']}")
    _check(db.is_file(), "index DB was not written to FLMCP_PATCH_MINE_DB")
    again = patch_mine.index_patches([lib], include_factory=False, include_user=False, include_flps=False)
    _check(again["unchanged"] == 2 and again["indexed"] == 0, f"re-index not incremental: {again}")

    bass = patch_mine.search_patches(role="bass")["results"]
    _check([r["name"] for r in bass] == ["Deep Bass"], f"role=bass {bass}")
    _check(bass[0]["source_kind"] == "fst_generator", f"source_kind {bass[0]['source_kind']}")
    _check([r["name"] for r in patch_mine.search_patches("deep")["results"]] == ["Deep Bass"], "query 'deep'")
    chains = patch_mine.search_patches(kind="mixer")["results"]
    _check([r["name"] for r in chains] == ["Vocal Chain"], f"kind=mixer {chains}")
    reverb = patch_mine.search_patches(plugin="reeverb")["results"]
    _check(len(reverb) == 1 and reverb[0]["plugins"] == ["Fruity Parametric EQ 2", "Fruity Reeverb 2"],
           f"plugin=reeverb {reverb}")
    try:
        patch_mine.search_patches(kind="banana")
        raise BenchmarkFailure("unknown kind was accepted")
    except ValueError:
        pass

    graft = patch_mine.get_patch_graft(bass[0]["id"])
    _check(graft["plugin"] == "Sytrus" and graft["ev213"] == _GEN_STATE, "channel graft lost the plugin state")
    chain = patch_mine.get_patch_graft(chains[0]["id"])
    _check([sl["slot"] for sl in chain["slots"]] == [0, 2], f"chain slots {chain['slots']}")

    out = tmp / "grafted.flp"
    flp_builder.build_flp(
        out, tempo=140.0, title="Mined",
        channels=[{"name": "Mined Bass", "patch_graft": graft, "mixer_track": 1}],
        mixer_chains={"1": chain}, dry_run=False,
    )
    info = flp_parser.inspect_flp(out)
    _check(info["ok"] and info["warnings"] == [], f"grafted project: {info.get('warnings')}")
    back = patch_mine.extract_channel_graft(out, channel_index=0)
    _check(back["plugin"] == "Sytrus" and back["ev213"] == _GEN_STATE, "channel state did not round-trip")
    mixers = {m["mixer_track"]: m for m in patch_mine.harvest_file(out)["mixers"]}
    _check(1 in mixers, f"mixer track 1 has no grafted chain: {sorted(mixers)}")
    slots = [(sl["slot"], sl["plugin"]) for sl in mixers[1]["slots"]]
    _check(slots == [(0, "Fruity Parametric EQ 2"), (2, "Fruity Reeverb 2")], f"grafted slots {slots}")
    return {"indexed": idx["patches"], "grafted_slots": len(slots), "db": db.name}


def t_v1_flp_tx(tmp: Path) -> dict[str, Any]:
    from .. import flp_builder, flp_parser
    from ..flp_transaction import FlpTransactionManager, store_dir

    proj = tmp / "Song.flp"
    flp_builder.build_flp(
        proj, tempo=120.0, title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Drums",
                   "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj, label="FLBench")["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=140)
    mgr.queue(tx, "add_channels", channels=[{"name": "Bass", "kind": "sampler", "mixer_track": 2}])
    mgr.queue(tx, "add_patterns", patterns=[{"index": 2, "name": "Bassline", "notes": [
        {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5}]}])
    mgr.queue(tx, "add_placements", placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}])

    pv = mgr.preview(tx)
    _check(pv["ok"] and pv["base_changed_on_disk"] is False, f"preview {pv.get('error')}")
    _check(proj.read_bytes() == original, "preview mutated the project")
    _check(not (tmp / ".flmcp").exists(), "preview wrote a version store")
    _check(pv["diff"]["metadata"]["tempo"]["after"] == 140.0, "preview diff lost the tempo")
    _check(len(pv["diff"]["channels"]["added"]) == 1 and len(pv["diff"]["patterns"]["added"]) == 1,
           "preview diff lost the channel/pattern")

    res = mgr.commit(tx, check_changed_fn=lambda: False, reopen_fn=lambda _p: True)
    _check(res["ok"] and res["version_id"] == "v0002" and res["parent_version_id"] == "v0001", f"commit {res}")
    _check(Path(res["archive_path"]).read_bytes() == proj.read_bytes(), "archive differs from the committed file")
    parsed = flp_parser.inspect_flp(proj)
    _check(parsed["tempo"] == 140.0 and len(parsed["channels"]) == 2, "commit did not apply")
    _check(tmp.resolve() in store_dir(proj).resolve().parents, "version store escaped the project folder")

    listed = mgr.list_versions(proj)
    _check([v["id"] for v in listed["versions"]] == ["v0001", "v0002"] and listed["head"] == "v0002",
           f"versions {listed}")
    d = mgr.diff_versions(proj, "v0001", "head")
    _check(d["ok"] and d["metadata"]["tempo"] == {"before": 120.0, "after": 140.0}, f"diff {d.get('metadata')}")

    rb = mgr.rollback(proj, "v0001", check_changed_fn=lambda: False)
    _check(rb["ok"] and rb["version_id"] == "v0001" and rb["previous_version_id"] == "v0002", f"rollback {rb}")
    _check(proj.read_bytes() == original, "rollback did not restore the exact original bytes")
    return {"versions": len(listed["versions"]), "restored_bytes": len(original)}


def t_v1_fsc(tmp: Path) -> dict[str, Any]:
    from .. import fsc_scores

    notes = [
        {"midi": 60, "position_ticks": 0, "length_ticks": 96, "velocity": 0.5, "slide": True, "color": 3},
        {"midi": 64, "time_bars": 0.25, "duration_bars": 0.5, "velocity": 1.0, "porta": True},
        {"midi": 67, "position_ticks": 192, "length_ticks": 48, "muted": True, "velocity": 0.0, "color": 15},
    ]
    out = tmp / "riff.fsc"
    res = fsc_scores.write_fsc(out, notes)
    _check(res["ok"] and res["note_count"] == 3, f"write_fsc {res}")
    data = out.read_bytes()
    _check(data[:4] == b"FLhd" and data[14:18] == b"FLdt", "bad container magic")
    _check(struct.unpack_from("<IHHH", data, 4) == (6, 16, 1, 96), f"header {struct.unpack_from('<IHHH', data, 4)}")
    _check(struct.unpack_from("<I", data, 18)[0] == len(data) - 22, "FLdt length mismatch")

    parsed = fsc_scores.read_fsc(out)
    _check(parsed["ok"] and parsed["ppq"] == 96 and parsed["record_bytes"] == 24, f"read_fsc {parsed.get('error')}")
    _check(parsed["events"] == [199, 65, 224], f"events {parsed['events']}")
    n = {x["midi"]: x for x in parsed["notes"]}
    _check(len(n) == 3, f"note count {len(parsed['notes'])}")
    _check((n[60]["position_ticks"], n[60]["length_ticks"]) == (0, 96), "C5 ticks")
    _check(n[60]["slide"] and not n[60]["porta"] and n[60]["color"] == 3, "C5 slide/color")
    _check(abs(n[60]["velocity"] - 0.5) < 0.01, "C5 velocity")
    _check((n[64]["position_ticks"], n[64]["length_ticks"]) == (96, 192) and n[64]["porta"], "E5 ticks/porta")
    _check(n[67]["muted"] and n[67]["color"] == 15 and n[67]["velocity"] == 0.0, "G5 mute/color/velocity")
    _check(fsc_scores.build_fsc_bytes(parsed["notes"]) == data, "decoded notes did not re-encode byte for byte")

    hi = tmp / "hi_ppq.fsc"
    fsc_scores.write_fsc(hi, [{"midi": 62, "time_bars": 1, "duration_bars": 1}], ppq=192, beats_per_bar=3.0)
    waltz = fsc_scores.read_fsc(hi, beats_per_bar=3.0)
    _check(waltz["ppq"] == 192, f"ppq {waltz['ppq']}")
    _check((waltz["notes"][0]["position_ticks"], waltz["notes"][0]["length_ticks"]) == (576, 576),
           f"3/4 bar at PPQ 192: {waltz['notes'][0]}")
    return {"notes": 3, "bytes": len(data), "ppq_checked": [96, 192]}


def t_v1_automation(tmp: Path) -> dict[str, Any]:
    from .. import flp_automation, flp_parser, flp_writer

    modes = ("single_curve", "hold", "smooth")
    points = [{"position_beats": 0, "value": 0.0}]
    for i, mode in enumerate(modes, start=1):
        points.append({"bar": float(i), "value": round(0.3 * i, 2), "tension": 0.25 * (i - 2), "mode": mode})
    raw = flp_automation.encode_automation_envelope(points)
    dec = flp_automation.decode_automation_envelope(raw)
    _check(dec["point_count"] == 4 and dec["length_beats"] == 12.0, f"decoded {dec['point_count']} points")
    _check([p["mode"] for p in dec["points"][1:]] == list(modes), f"modes {[p['mode'] for p in dec['points']]}")
    _check([p["mode_code"] for p in dec["points"][1:]] == [flp_automation.CURVE_MODES[m] for m in modes],
           "mode codes")
    again = flp_automation.encode_automation_envelope(dec["points"], raw_header=dec["raw_header"],
                                                      raw_tail=dec["raw_tail"])
    _check(again == raw, "decoded envelope did not re-encode byte for byte")

    block = flp_automation.build_automation_channel_events(7, "Cutoff Sweep", points, color="#48B858")
    keys = [k for k, _ in flp_parser._events(memoryview(block))]
    _check(keys[0] == 64 and keys[-1] == 51 and keys.count(234) == 1, f"channel block keys {keys}")
    body = flp_writer._encode_event(199, b"24.2.99.4720\0") + block
    project = _fl_container(body, channel_count=1)
    inspected = flp_parser._inspect(project)
    _check(inspected["ok"] and inspected["channels"][0]["name"] == "Cutoff Sweep", "automation channel not parsed")
    found = flp_automation.iter_automation_envelopes(project)
    _check(found == [{"channel": 7, "name": "Cutoff Sweep", "raw": raw}], f"iter_automation_envelopes {found}")
    _check(flp_automation.automation_length_ticks(points) == 12 * 96, "length ticks")
    return {"points": 4, "modes": list(modes), "ev234_bytes": len(raw)}


def t_v1_loopback(tmp: Path) -> dict[str, Any]:
    import ctypes

    from .. import win_process_loopback as wpl

    _check(ctypes.sizeof(wpl.WAVEFORMATEX) == 18, f"WAVEFORMATEX is {ctypes.sizeof(wpl.WAVEFORMATEX)} bytes")
    fmt = wpl.make_float_waveformat(48000)
    fields = struct.unpack("<HHIIHHH", ctypes.string_at(ctypes.addressof(fmt), 18))
    _check(fields == (3, 2, 48000, 384000, 8, 32, 0), f"float WAVEFORMATEX {fields}")
    _check(ctypes.sizeof(wpl.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS) == 8, "loopback params size")
    _check(ctypes.sizeof(wpl.AUDIOCLIENT_ACTIVATION_PARAMS) == 12, "activation params size")
    _check(wpl.AUDIOCLIENT_ACTIVATION_PARAMS.ProcessLoopbackParams.offset == 4, "activation params layout")
    ptr = ctypes.sizeof(ctypes.c_void_p)
    _check(ctypes.sizeof(wpl.PROPVARIANT) == 8 + 2 * ptr, f"PROPVARIANT is {ctypes.sizeof(wpl.PROPVARIANT)} bytes")
    _check(wpl.PROPVARIANT.vt.offset == 0 and wpl.PROPVARIANT.blob.offset == 8, "PROPVARIANT layout")

    pv, params = wpl.make_activation_params(4321)
    _check(pv.vt == wpl.VT_BLOB == 0x41 and pv.blob.cbSize == 12, "VT_BLOB propvariant")
    blob = struct.unpack("<III", ctypes.string_at(pv.blob.pBlobData, 12))
    _check(blob == (1, 4321, 0), f"activation blob {blob}")
    _check(params.ProcessLoopbackParams.TargetProcessId == 4321, "params not kept alive with the blob")
    rejected = 0
    for bad in (0, -1, True, "123", 2 ** 32):
        try:
            wpl.make_activation_params(bad)  # type: ignore[arg-type]
        except ValueError:
            rejected += 1
    _check(rejected == 5, f"only {rejected}/5 bad pids rejected")
    _check(wpl.PROCESS_LOOPBACK_STREAM_FLAGS == 0x88020000, f"stream flags {wpl.PROCESS_LOOPBACK_STREAM_FLAGS:#x}")
    return {"propvariant_bytes": ctypes.sizeof(wpl.PROPVARIANT), "pointer_bytes": ptr}


# --------------------------------------------------------------------------- 10. v1_production


def t_v1_oneshots(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import audio_synth

    sr = 22050
    res = audio_synth.synthesize_808(tmp / "808.wav", root_note="A1", duration_sec=1.0, sample_rate=sr)
    _check(res["bit_depth"] == 24 and sf.info(str(tmp / "808.wav")).subtype == "PCM_24", "808 is not 24-bit")
    data, rate = sf.read(str(tmp / "808.wav"), always_2d=True, dtype="float64")
    body = data[int(0.15 * rate):].mean(axis=1)
    lo = 20.0
    spec = np.abs(np.fft.rfft(body * np.hanning(len(body)), 1 << 19))
    freqs = np.fft.rfftfreq(1 << 19, 1.0 / rate)
    band = (freqs >= lo) & (freqs <= 200.0)
    measured = float(freqs[band][int(np.argmax(spec[band]))])
    _check(abs(measured - 55.0) <= 1.5, f"808 fundamental {measured:.2f} Hz, expected 55 Hz ±1.5")

    made = {"808": res}
    made["kick"] = audio_synth.synthesize_kick(tmp / "kick.wav", style="trap", sample_rate=sr)
    made["snare"] = audio_synth.synthesize_snare(tmp / "snare.wav", style="house", sample_rate=sr)
    made["hihat"] = audio_synth.synthesize_hihat(tmp / "hat.wav", sample_rate=sr)
    made["riser"] = audio_synth.synthesize_riser(tmp / "riser.wav", duration_bars=1.0, bpm=150.0, sample_rate=sr)
    _check(abs(made["riser"]["duration_sec"] - 1.6) < 0.01, f"riser length {made['riser']['duration_sec']}")
    peaks = {}
    for kind, info in made.items():
        audio, _ = sf.read(info["path"], always_2d=True, dtype="float64")
        _check(np.all(np.isfinite(audio)), f"{kind} has non-finite samples")
        peak = float(np.max(np.abs(audio)))
        _check(peak < 1.0, f"{kind} clips ({peak:.4f})")
        _check(-1.2 <= info["peak_dbfs"] <= -0.5, f"{kind} peak {info['peak_dbfs']} dBFS")
        peaks[kind] = info["peak_dbfs"]
    try:
        audio_synth.synthesize_kick(tmp / "x.wav", sample_rate=float("nan"))
        raise BenchmarkFailure("NaN sample_rate was accepted")
    except ValueError:
        pass
    return {"fundamental_hz": round(measured, 2), "peaks_dbfs": peaks}


def t_v1_drum_swing(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import audio_synth, drum_transcribe

    sr, bpm = 44100, 120.0
    shots = {}
    for kind, fn in (("kick", audio_synth.synthesize_kick), ("snare", audio_synth.synthesize_snare),
                     ("hihat", audio_synth.synthesize_hihat)):
        fn(tmp / f"{kind}.wav", sample_rate=sr)
        shots[kind] = sf.read(str(tmp / f"{kind}.wav"), always_2d=True, dtype="float64")[0]
    step16 = 60.0 / bpm / 4.0
    total = int(sr * (step16 * 32 + 0.5))
    mix = np.zeros((total, 2))
    plan = {"kick": ([0, 8, 16, 24], 0.9), "snare": ([4, 12, 20, 28], 0.7), "hihat": (list(range(32)), 0.35)}
    for kind, (steps, gain) in plan.items():
        for step in steps:
            swing = 1.0 / 3.0 if step % 2 == 1 else 0.0  # triplet swing: odd 16ths +1/3 step
            i0 = int(round((step + swing) * step16 * sr))
            seg = shots[kind][: total - i0]
            mix[i0 : i0 + len(seg)] += gain * seg
    mix /= np.max(np.abs(mix)) * 1.12
    loop = tmp / "swung_loop.wav"
    sf.write(str(loop), mix, sr, subtype="PCM_24")

    res = drum_transcribe.transcribe_drum_stem(loop, bpm=bpm, bars=2)
    counts = res["hit_counts"]
    _check(counts.get("kick", 0) >= 3, f"kick hits {counts}")
    _check(counts.get("snare", 0) >= 3, f"snare hits {counts}")
    _check(counts.get("hihat", 0) + counts.get("open_hat", 0) >= 12, f"hat hits {counts}")
    swing = res["estimated_groove_swing"]
    _check(60.0 <= swing <= 72.0, f"swing {swing}% not in 60..72")
    return {"hit_counts": counts, "swing_percent": swing}


def _write_three_sections(path: Path, sr: int = 22050, seconds: float = 2.0) -> None:
    import numpy as np
    import soundfile as sf

    rng = np.random.default_rng(3)
    parts = []
    for amp, tone in ((0.02, 220.0), (0.15, 55.0), (0.04, 440.0)):
        t = np.arange(int(seconds * sr)) / sr
        x = rng.standard_normal((len(t), 2)) * amp
        parts.append(x + (np.sin(2 * np.pi * tone * t) * amp * 2)[:, None])
    sf.write(str(path), np.concatenate(parts), sr)


def t_v1_ears_pro(tmp: Path) -> dict[str, Any]:
    from .. import ears_pro

    song = tmp / "song.wav"
    _write_three_sections(song)
    fake = {"true_peak_dbtp": -0.2, "sample_peak_dbfs": -0.9, "integrated_lufs": -12.0, "flags": []}
    plan = ears_pro.plan_eq2_limiter_iteration(song, [0.0] * 30, ceiling_dbtp=-1.0, report_fn=lambda p, t: fake)
    eq, lim = plan["eq"], plan["limiter"]
    _check(len(eq["bands"]) == 7, f"EQ 2 plan has {len(eq['bands'])} bands, expected 7")
    _check(eq["owned_tag"] == "fLMCP EQ2" and lim["owned_tag"] == "fLMCP Limiter", "owned tags")
    _check(eq["rms_error_after_db"] <= eq["rms_error_before_db"], "EQ fit made the error worse")
    _check(abs(lim["ceiling_db"] - (-1.0 - 0.7 - 0.1)) < 0.01, f"limiter ceiling {lim['ceiling_db']}")
    _check(lim["predicted_true_peak_max_dbtp"] <= -1.0, f"TP guard {lim['predicted_true_peak_max_dbtp']}")

    out = ears_pro.analyze_sections(song, markers=[{"time": 0, "name": "intro"}, {"time": 2, "name": "drop"},
                                                   {"time": 4, "name": "outro"}])
    secs = out["sections"]
    _check([s["label"] for s in secs] == ["intro", "drop", "outro"], f"labels {[s['label'] for s in secs]}")
    _check(secs[1]["integrated_lufs"] > secs[0]["integrated_lufs"] + 6.0, "drop is not louder than the intro")

    png = ears_pro.render_spectrogram_png(song, tmp / "spec" / "song.png", width=320, height=128, markers=[2, 4])
    data = Path(png["path"]).read_bytes()
    _check(ears_pro.png_dimensions(data) == (320, 128) == (png["width"], png["height"]), "PNG dimensions")
    return {"bands": len(eq["bands"]), "ceiling_db": lim["ceiling_db"], "sections": len(secs), "png_bytes": len(data)}


def t_v1_project_memory(tmp: Path) -> dict[str, Any]:
    from .. import project_memory as pmem

    flp = tmp / "beat.flp"
    mem = pmem.load_memory(flp)
    _check(mem["channel_roles"] == {} and mem["project_name"] == "beat", "fresh memory is not empty")
    pmem.update_roles(mem, {0: "kick", "1": {"role": "808", "mixer_track": 3}})
    pmem.update_roles(mem, pmem.infer_channel_roles([{"index": 2, "name": "Hats"}]), source="auto")
    pmem.update_roles(mem, {5: "bass"}, kind="mixer")
    pmem.record_decision(mem, "mix", "Cut 300 Hz on the 808", details={"db": -2})
    path = pmem.save_memory(mem)
    _check(path == tmp / "beat.flmcp.json", f"sidecar path {path}")

    loaded = pmem.load_memory(flp)
    _check(loaded["channel_roles"]["0"]["role"] == "kick" and loaded["channel_roles"]["0"]["locked"],
           "user role not locked")
    _check(loaded["channel_roles"]["1"]["mixer_track"] == 3, "mixer_track lost")
    _check(loaded["decisions"][0]["summary"] == "Cut 300 Hz on the 808", "decision lost")
    low = pmem.resolve_role_targets(loaded, "low_end")
    _check({(t["source"], t["role"]) for t in low} == {
        ("channel_roles", "kick"), ("channel_roles", "808"), ("mixer_roles", "bass")}, f"low_end {low}")
    _check({t["role"] for t in pmem.resolve_role_targets(loaded, "drums")} == {"kick", "hats"}, "drums family")
    try:
        pmem.resolve_role_targets(loaded, "kazoo")
        raise BenchmarkFailure("unknown role accepted")
    except ValueError:
        pass

    path.write_text("{not json", encoding="utf-8")
    recovered = pmem.load_memory(flp)
    _check(recovered["channel_roles"] == {}, "corrupt sidecar was not replaced by defaults")
    quarantined = list(tmp.glob("beat.flmcp.json.corrupt-*"))
    _check(len(quarantined) == 1 and quarantined[0].read_text(encoding="utf-8") == "{not json",
           "corrupt sidecar was not quarantined")
    return {"roles": len(loaded["channel_roles"]), "low_end_targets": len(low), "quarantined": quarantined[0].name}


def t_v1_journal_console(tmp: Path) -> dict[str, Any]:
    import re
    from types import SimpleNamespace

    from .. import action_journal, session_console
    from ..action_journal import ActionJournal

    _check(strict_exit_code({"failed": 0, "total": 0}) == 1, "strict mode passed an empty run")
    calls: list[tuple[str, dict[str, Any]]] = []
    restored: list[str] = []
    client = SimpleNamespace(call=lambda action, **params: calls.append((action, params)) or {"ok": True})
    path = tmp / "journal" / "journal.json"
    with _patched(action_journal, "get_client", lambda: client), \
            _patched(action_journal.mix_session, "restore",
                     lambda name, dry_run=False: restored.append(name) or {"ok": True}):
        j = ActionJournal(persist_path=path)
        j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"previous_db": 0.0})
        e_chain = j.record("mixer_apply_chain", {"track": 1, "chain": "x", "dry_run": False},
                           result={"ok": True, "checkpoint": "cp-7"})
        _check(json.loads(path.read_text(encoding="utf-8"))["next_id"] == 3, "journal not persisted")

        j2 = ActionJournal(persist_path=path)  # a server restart
        _check(j2.history()["total_recorded"] == 2, "restart lost journal entries")
        blocked = j2.rollback(entry_id=e_chain.id, dry_run=False)
        _check(not blocked["ok"] and e_chain.id in blocked["skipped"] and restored == [],
               "prior-session entry rolled back without allow_prior_session")
        _check(any(r.get("reason") == action_journal.PRIOR_SESSION_REASON for r in blocked["results"]),
               "missing prior-session reason")
        done = j2.rollback(entry_id=e_chain.id, dry_run=False, allow_prior_session=True)
        _check(done["ok"] and restored == ["cp-7"], f"opt-in rollback {done}")

        older = j2.record("pattern_move", {"direction": -1}, result={"ok": True})
        e_undo = j2.record("channel_set_name", {"index": 0, "name": "Lead"}, result={"ok": True})
        j2.record("pattern_move", {"direction": 1}, result={"ok": True})
        guarded = j2.rollback(steps=3, dry_run=False, skip_blocked=False)
        _check(not guarded["ok"] and guarded["skipped"] == [e_undo.id], f"global undo guard {guarded}")
        _check(guarded.get("stopped_at") == e_undo.id and guarded.get("not_attempted") == [older.id],
               f"rollback did not stop at the blocked entry: {guarded}")
        _check(calls == [("patterns.move", {"direction": -1})], f"bridge calls {calls}")
        skipped = next(r for r in guarded["results"] if r["id"] == e_undo.id)
        _check(skipped["reason"] == "global_undo_requires_opt_in", f"skip reason {skipped['reason']}")
        opted = j2.rollback(steps=1, dry_run=False, allow_global_undo=True)
        _check(opted["ok"] and calls[-1] == ("project.undo", {}), "allow_global_undo did not undo")

    evil = "</script><img src=x onerror=alert(1)><!--"
    html = session_console.build_console_html({"project": {"name": evil, "bpm": 140},
                                               "journal": [{"tool": evil, "summary": "x"}]})
    _check("Content-Security-Policy" in html and "default-src 'none'" in html, "console CSP missing")
    _check("<img" not in html and "<!--" not in html and html.count("</script>") == 2, "console XSS escape")
    _check("innerHTML" not in html, "console uses innerHTML")
    m = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
    _check(m is not None and json.loads(m.group(1))["project"]["name"] == evil, "initial state did not round-trip")
    _check(session_console.script_safe_json("</script>") == '"\\u003c/script\\u003e"', "script_safe_json")
    try:
        session_console.build_console_html({"meters": {"lufs_integrated": math.nan}})
        raise BenchmarkFailure("NaN meter accepted")
    except ValueError:
        pass
    return {"journal_calls": len(calls), "restored": restored, "html_bytes": len(html)}


TASKS: tuple[BenchmarkTask, ...] = (
    _task("sample_library.incremental", "sample_library", "Incremental index skips unchanged, detects modified", t_lib_incremental),
    _task("sample_library.key_bpm", "sample_library", "F# ≡ Gb and half/double-time BPM search", t_lib_key_bpm),
    _task("sample_library.similarity", "sample_library", "similar_to cosine ranking", t_lib_similarity),
    _task("sample_library.fade_in_pitch", "sample_library", "Peak-centred pitch on a long fade-in", t_lib_fade_in_pitch),
    _task("sample_library.ogg_in_wav", "sample_library", "Ogg-in-WAV RIFF walker", t_lib_ogg_in_wav),
    _task("reliability.action_journal", "reliability", "ActionJournal rollback strategies", t_rel_journal),
    _task("reliability.mac_reg_xml", "reliability", "macOS reg.xml controller assignment is safe", t_rel_mac_reg),
    _task("reliability.resolve_preset", "reliability", "Preset/mixer roots stay separate; factory DBs merge", t_rel_resolve_preset),
    _task("reliability.release_versions", "reliability", "Release version metadata is consistent", t_rel_versions),
    _task("reliability.lazy_imports", "reliability", "No heavy imports at server startup", t_rel_lazy_imports),
    _task("v1_compiler.patch_mine_index_search", "v1_compiler", "Patch Mine indexes .fst presets, searches, grafts into an .flp", t_v1_patch_mine),
    _task("v1_compiler.flp_tx_lifecycle", "v1_compiler", "FLP transaction: begin → queue → preview → commit → diff → rollback", t_v1_flp_tx),
    _task("v1_compiler.fsc_roundtrip", "v1_compiler", ".fsc score round-trips notes, flags and PPQ byte for byte", t_v1_fsc),
    _task("v1_compiler.ev234_automation", "v1_compiler", "Event 234 automation envelope encodes, decodes and embeds", t_v1_automation),
    _task("v1_compiler.win_loopback_contract", "v1_compiler", "Process-loopback ctypes layouts and activation blob", t_v1_loopback),
    _task("v1_production.oneshot_synth", "v1_production", "Synthesized 808/kick/snare/hat/riser: tuned, 24-bit, no clipping", t_v1_oneshots),
    _task("v1_production.drum_transcribe_swing", "v1_production", "Drum transcription finds hits and triplet swing", t_v1_drum_swing),
    _task("v1_production.ears_pro_eq2_png", "v1_production", "Ears Pro: 7-band EQ 2 + limiter plan, sections, spectrogram PNG", t_v1_ears_pro),
    _task("v1_production.project_memory_sidecar", "v1_production", "Project memory sidecar: locked roles, families, corrupt quarantine", t_v1_project_memory),
    _task("v1_production.persistent_journal_and_console", "v1_production", "Persistent journal guards + CSP-locked Session Console", t_v1_journal_console),
)
