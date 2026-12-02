from copy import deepcopy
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
            if a == "mixer.checkpointTrack":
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
