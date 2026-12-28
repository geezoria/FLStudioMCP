from copy import deepcopy
import json
import warnings
import pytest

from fl_studio_mcp import mix_session as ms


def test_checkpoint_reserved_device_names_without_deprecation(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", DeprecationWarning)
        for name in ("con", "CON.txt", "prn.more.txt", "AUX .txt", "NuL", "com0", "CoM9.wav", "lpt0", "LPT9", "COM¹"):
            with pytest.raises(ValueError):
                ms._path(name)
        for name in ("Concert", "COM10", "Session.CON", "lpt7_session"):
            assert ms._path(name) == tmp_path / (name + ".json")
    assert not [warning for warning in seen if issubclass(warning.category, DeprecationWarning)]

class Mixer:
    def __init__(self):
        self.track = {"index": 1, "name": "Bass", "volume": .8, "volume_db": 0, "pan": .1,
                      "is_muted": False, "is_solo": False, "is_armed": False, "color": "#123456",
                      "stereo_separation": .25, "slots_enabled": True, "routes": {"0": .8},
                      "eq": {"0": {"gain": .5, "frequency": .2, "bandwidth": .25}},
                      "slots": {"2": {"name": "EQ", "enabled": True, "mix": .6}}}
        self.param = .4
        self.writes = []
        self.pages = []
        self.title = "Project"
        self.channels = [{"index": 0, "name": "Kick", "fx_track": 0},
                         {"index": 1, "name": "Snare", "fx_track": 1}]

    def call(self, action, **p):
        if action == "project.metadata":
            return {"mixer_tracks": 3, "title": self.title}
        if action == "channels.all":
            return {"channels": deepcopy(self.channels)}
        assert action == "plugins.params"
        self.pages.append(p["offset"])
        return {"total": 132, "params": [{"name": f"P{i}", "idx": i, "value": self.param if i == 131 else .5}
                for i in range(p["offset"], min(132, p["offset"]+p["limit"]))]}

    def call_batch(self, actions):
        out = []
        for a, p in actions:
            if a == "plugins.name":
                value = {"name": self.track["slots"][str(p["slot"])]["name"]}
            elif a == "plugins.params":
                value = self.call(a, **p)
            elif a == "mixer.checkpointTrack":
                value = deepcopy(self.track) if p["track"] else {
                    **self.track, "index": 0, "name": "Master", "slots": {}, "routes": None}
            else:
                value = {}
                self.writes.append((a, p))
                if a == "mixer.setSlot":
                    self.track["slots"][str(p["slot"])].update(
                        {k: v for k, v in p.items() if k in ("mix", "enabled")})
                elif a == "plugins.setParam":
                    assert p["param"] == 131
                    self.param = p["value"]
                elif a == "mixer.setEQBand":
                    self.track["eq"][str(p["band"])]["frequency"] = p["frequency"]
                elif a == "mixer.route":
                    self.track["routes"].pop(str(p["dst_track"]))
                elif a == "mixer.setSendLevel":
                    self.track["routes"][str(p["dst_track"])] = p["level"]
                elif a == "mixer.setPan":
                    self.track["pan"] = p["pan"]
                elif a == "channels.routeToMixer":
                    self.channels[p["index"]]["fx_track"] = p["mixer_track"]
                else:
                    raise AssertionError(a)
            out.append({"ok": True, "result": value})
        return out


@pytest.fixture
def mixer(tmp_path, monkeypatch):
    client = Mixer()
    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(ms, "get_client", lambda: client)
    return client


@pytest.mark.parametrize("mismatch", [None, "expected_name", "expected_label", "expected_count", "param", "slot"])
def test_exact_restore_scopes_precision_to_guarded_parameter(mixer, mismatch):
    ms.save("Initial")
    mixer.param += 2**-21
    mixer.track["pan"] += 2**-21
    assert not ms.restore("Initial")["changes"] and not mixer.writes
    identity = dict(index=1, slot=2, param=131, expected_name="EQ", expected_count=132, expected_label="P131")
    if mismatch:
        identity[mismatch] = {"expected_count": 131, "param": 130, "slot": 3}.get(mismatch, "Other")
    result = ms.restore("Initial", exact_control=identity)
    if mismatch:
        assert not result["ok"] and not mixer.writes
    else:
        assert result["ok"] and mixer.param == .4
        assert [action for action, _ in mixer.writes] == ["plugins.setParam"]
    assert mixer.track["pan"] == .1 + 2**-21


@pytest.mark.parametrize("bad", [-1, 1.01, True])
@pytest.mark.parametrize("operation", ["capture", "restore"])
def test_invalid_checkpoint_plugin_value(mixer, operation, bad):
    if operation == "capture":
        mixer.param = bad
        with pytest.raises(ValueError, match="parameter 131"):
            ms.save("Unsafe")
        assert not ms._path("Unsafe").exists()
    else:
        ms.save("Unsafe")
        data = ms._load("Unsafe")
        data["tracks"]["1"]["slots"]["2"]["params"]["131"]["value"] = bad
        ms._path("Unsafe").write_text(json.dumps(data), encoding="utf8")
        mixer.track["pan"] = -.3
        with pytest.raises(ValueError, match="parameter 131"):
            ms.restore("Unsafe")
        assert not mixer.writes


def test_disk_capture_diff_dry_run_and_verified_restore(mixer):
    orig = ms.save("Original", notes="before EQ")
    assert orig["track_count"] == 2 and mixer.pages == [0, 128]
    mixer.track["eq"]["0"]["frequency"] = .5
    mixer.track["slots"]["2"]["mix"] = 1
    mixer.track["routes"] = {"0": .3, "2": .2}
    mixer.track["pan"] = -.5
    mixer.param = .6
    ms.save("Edited")
    assert ms.list_saved()["checkpoints"][-1] == orig
    fields = {r["field"] for r in ms.diff("Original", "Edited")["changes"]}
    assert fields == {"eq.0.frequency", "slots.2.mix", "slots.2.params.131.P131",
                      "routes.0", "routes.2", "pan"}
    preview = ms.restore("Original", True)
    assert preview["changes"] and mixer.writes == []
    actual = ms.restore("Original")
    assert actual["ok"] and actual["remaining"] == []
    assert ms.diff("Original")["changes"] == [] and mixer.param == .4


def test_missing_or_replaced_plugin_never_receives_old_parameters(mixer):
    ms.save("Before")
    mixer.track["slots"]["2"]["name"] = "Compressor"
    out = ms.restore("Before")
    assert not out["ok"] and out["remaining"][0]["field"] == "slots.2.name"
    assert mixer.writes == []


@pytest.mark.parametrize("source", ["old_bridge", "saved_file"])
@pytest.mark.parametrize("field", ["mix", "enabled"])
def test_invalid_checkpoint_slot_rejected_before_writing(mixer, source, field):
    if source == "old_bridge":
        mixer.track["slots"]["2"][field] = -1
        with pytest.raises(ValueError, match="FX"):
            ms.save("Scratch", include_plugin_params=False)
        assert not ms._path("Scratch").exists()
    else:
        ms.save("Scratch", include_plugin_params=False)
        data = ms._load("Scratch")
        data["tracks"]["1"]["slots"]["2"][field] = -1
        ms._path("Scratch").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="FX"):
            ms.restore("Scratch")
    assert not mixer.writes


def test_excluding_params_immutable_names_and_project_guard(mixer):
    ms.save("Safe", False)
    assert mixer.pages == []
    with pytest.raises(FileExistsError):
        ms.save("Safe")
    mixer.title = "Another project"
    assert not ms.restore("Safe")["ok"] and mixer.writes == []
    with pytest.raises(ValueError):
        ms.save("../escape")


def test_partial_read_never_publishes_checkpoint(mixer, monkeypatch):
    monkeypatch.setattr(mixer, "call_batch", lambda _: [{"ok": False, "error": "offline"}])
    with pytest.raises(ValueError):
        ms.save("Failed")
    assert ms.list_saved() == {"checkpoints": []}



def test_added_effect_is_bypassed_and_reports_manual_removal(mixer):
    ms.save("Before")
    mixer.track["slots"]["4"] = {"name": "Reverb", "enabled": True, "mix": .8}
    out = ms.restore("Before")
    assert not out["ok"] and not mixer.track["slots"]["4"]["enabled"]
    assert [r["field"] for r in out["remaining"]] == ["slots.4.name"]


def test_list_saved_skips_corrupt_or_unrelated_json(mixer, tmp_path):
    saved = ms.save("Valid")
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")
    (tmp_path / "foreign.json").write_text('{"schema": 99}', encoding="utf-8")
    assert ms.list_saved() == {"checkpoints": [saved]}


@pytest.mark.parametrize("removed", [False, True])
def test_organizer_restore_skips_swapped_or_missing_channels(mixer, removed):
    ms.save("Before", channel_indices=[0, 1])
    assert ms._load("Before")["channel_routes"] == {
        "0": {"name": "Kick", "target_fx_track": 0},
        "1": {"name": "Snare", "target_fx_track": 1},
    }
    mixer.channels = [{"index": 0, "name": "Snare", "fx_track": 1}]
    if not removed:
        mixer.channels.append({"index": 1, "name": "Kick", "fx_track": 0})
    before = deepcopy(mixer.channels)
    for dry_run in (True, False):
        result = ms.restore("Before", dry_run=dry_run)
        assert not result["ok"]
        assert [row["channel"] for row in result["remaining"]] == [0, 1]
        assert all(row["error"] == "Channel identity mismatch" for row in result["remaining"])
    assert not mixer.writes and mixer.channels == before


def test_legacy_checkpoint_with_index_only_routes_still_restores(mixer, monkeypatch):
    ms.save("Legacy")
    saved = ms._load("Legacy")
    saved["channel_routes"] = {"0": 1, "1": 0}
    monkeypatch.setattr(ms, "_load", lambda _: saved)
    restored = ms.restore("Legacy")
    assert restored["ok"] and restored["remaining"] == []
    assert [channel["fx_track"] for channel in mixer.channels] == [1, 0]


def test_scoped_checkpoint_reads_only_requested_tracks_and_restores(mixer):
    seen_tracks = []
    orig_batch = mixer.call_batch

    def spy_batch(actions):
        for a, p in actions:
            if a == "mixer.checkpointTrack":
                seen_tracks.append(p["track"])
        return orig_batch(actions)

    mixer.call_batch = spy_batch
    hdr = ms.save("Track1Only", include_plugin_params=False, track_indices=[1, 1])
    assert hdr["track_count"] == 1
    assert hdr["scoped_tracks"] == [1]
    assert seen_tracks == [1]
    assert mixer.pages == []

    mixer.track["pan"] = -0.75
    seen_tracks.clear()
    diff = ms.diff("Track1Only")
    assert seen_tracks == [1]
    assert diff["changes"] == [{"track": 1, "field": "pan", "before": 0.1, "after": -0.75}]

    restored = ms.restore("Track1Only")
    assert restored["ok"] and restored["remaining"] == []
    assert mixer.track["pan"] == 0.1

    with pytest.raises(ValueError, match="out of range"):
        ms.save("BadScope", track_indices=[99])
    with pytest.raises(ValueError, match="must not be empty"):
        ms.save("EmptyScope", track_indices=[])


def test_delete_and_prune_checkpoints(mixer):
    ms.save("manual-keep", include_plugin_params=False)
    for i in range(4):
        ms.save(f"pre-intent-{i}", include_plugin_params=False)
    pruned = ms.prune(keep=2, prefix="pre-")
    assert pruned["ok"] and pruned["deleted_count"] == 2 and pruned["kept"] == 2
    remaining = {row["name"] for row in ms.list_saved()["checkpoints"]}
    assert "manual-keep" in remaining and len(remaining) == 3

    deleted = ms.delete("manual-keep")
    assert deleted == {"ok": True, "deleted": "manual-keep"}
    with pytest.raises(FileNotFoundError):
        ms.delete("manual-keep")
    with pytest.raises(ValueError):
        ms.prune(keep=-1)


@pytest.mark.parametrize("broken", ["missing", "error", "name", "total", "gap", "nonfinite", "short"])
def test_failed_plugin_read_does_not_publish_checkpoint(mixer, broken):
    original = mixer.call_batch

    def corrupt(actions):
        rows = original(actions)
        if actions[0][0] == "plugins.name" and actions[1][1]["offset"]:
            page = rows[1]["result"]
            if broken == "missing":
                rows.pop()
            elif broken == "error":
                rows[1] = {"ok": False, "error": "plugin unavailable"}
            elif broken == "name":
                rows[0]["result"]["name"] = "Reverb"
            elif broken == "total":
                page["total"] += 1
            elif broken == "gap":
                page["params"][0]["idx"] += 1
            elif broken == "nonfinite":
                page["params"][0]["value"] = float("nan")
            else:
                page["params"].pop()
        return rows

    mixer.call_batch = corrupt
    with pytest.raises(RuntimeError if broken == "error" else ValueError):
        ms.save("incomplete")
    assert not ms._path("incomplete").exists()
    assert not mixer.writes


def test_checkpoint_batches_at_most_four_pages_in_slot_order(mixer):
    mixer.track["slots"] = {str(i): {"name": f"FX {i}"} for i in range(6)}
    original = mixer.call_batch
    reads = []

    def spy(actions):
        rows = original(actions)
        if actions[0][0] == "plugins.name":
            reads.append([(p["slot"], p["offset"]) for a, p in actions if a == "plugins.params"])
            for (_, params), row in zip(actions[1::2], rows[1::2]):
                for item in row["result"]["params"]:
                    item["name"] = f"{params['slot']}-{item['idx']}"
        return rows

    mixer.call_batch = spy
    slots = ms.capture()["tracks"]["1"]["slots"]
    assert [len(r) for r in reads] == [4, 4, 2, 2]
    for slot, fx in slots.items():
        assert fx["params"]["131"] == {"name": f"{slot}-131", "value": .4}
    assert not mixer.writes
