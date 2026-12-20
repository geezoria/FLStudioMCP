"""Backwards-compatibility tests for the modularized `fl_studio_mcp.flp_transaction`
and `fl_studio_mcp.tools.project` packages."""

from __future__ import annotations

import importlib
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fl_studio_mcp import flp_builder, flp_transaction
from fl_studio_mcp.tools import project as project_tools

EXPECTED_TX_SUBMODULES = ("_persistence", "_ops", "_compiler", "_manager")
EXPECTED_PROJECT_SUBMODULES = ("_helpers", "_live", "_flp_ops", "_sync", "_tx_versions", "_memory_dna")

EXPECTED_PROJECT_TOOLS = (
    "project_inspect_flp",
    "project_audit_flp",
    "project_diff_flp",
    "project_flp_arrange",
    "project_flp_build",
    "project_snapshot",
    "project_metadata",
    "project_new",
    "project_open",
    "project_save",
    "project_save_as",
    "project_undo",
    "project_redo",
    "project_undo_history",
    "project_save_undo",
    "project_render",
    "project_version",
    "project_load_status",
    "project_changed_flag",
    "project_tx_begin",
    "project_tx_queue",
    "project_tx_preview",
    "project_tx_commit",
    "project_tx_abort",
    "project_versions",
    "project_version_diff",
    "project_version_rollback",
    "project_memory_get",
    "project_memory_update",
    "project_flp_add_automation",
    "project_midi_to_flp",
    "project_arrange_song",
    "project_style_dna",
    "project_sync_status",
    "project_sync_handoff",
    "project_flp_preview",
    "project_flp_sketch_beat",
    "project_export_delivery_pack",
)


class _RecordingRegistrar:
    """Minimal registrar that records exact registration order, functions, and metadata."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.tools: dict[str, Any] = {}
        self.meta: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def read(self, title: str, **kwargs: Any):
        def _dec(fn: Any) -> Any:
            self.order.append(fn.__name__)
            self.tools[fn.__name__] = fn
            self.meta[fn.__name__] = ("read", title, kwargs)
            return fn

        return _dec

    def write(self, title: str, **kwargs: Any):
        def _dec(fn: Any) -> Any:
            self.order.append(fn.__name__)
            self.tools[fn.__name__] = fn
            self.meta[fn.__name__] = ("write", title, kwargs)
            return fn

        return _dec


def _register_project(*, journal: Any = None) -> _RecordingRegistrar:
    reg = _RecordingRegistrar()
    project_tools.register(reg, journal=journal)
    return reg


def _make_tiny_flp(path: Path, tempo: float = 124.0) -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        title="Compat",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[
            {
                "index": 1,
                "name": "Pat 1",
                "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        dry_run=False,
    )
    return path


def test_flp_transaction_is_package_with_submodules_under_650_loc():
    assert hasattr(flp_transaction, "__path__"), "fl_studio_mcp.flp_transaction must be a package"
    assert Path(flp_transaction.__file__).name == "__init__.py"
    pkg_dir = Path(flp_transaction.__file__).parent
    for sub in EXPECTED_TX_SUBMODULES:
        mod = importlib.import_module(f"fl_studio_mcp.flp_transaction.{sub}")
        assert getattr(flp_transaction, sub) is mod
        assert (pkg_dir / f"{sub}.py").is_file()
    for py_file in sorted(pkg_dir.glob("*.py")):
        loc = len(py_file.read_text(encoding="utf-8").splitlines())
        assert loc < 650, f"{py_file.name} has {loc} LOC (must be < 650)"


def test_tools_project_is_package_with_submodules_under_600_loc():
    assert hasattr(project_tools, "__path__"), "fl_studio_mcp.tools.project must be a package"
    assert Path(project_tools.__file__).name == "__init__.py"
    pkg_dir = Path(project_tools.__file__).parent
    for sub in EXPECTED_PROJECT_SUBMODULES:
        mod = importlib.import_module(f"fl_studio_mcp.tools.project.{sub}")
        assert getattr(project_tools, sub) is mod
        assert (pkg_dir / f"{sub}.py").is_file()
    for py_file in sorted(pkg_dir.glob("*.py")):
        loc = len(py_file.read_text(encoding="utf-8").splitlines())
        assert loc < 600, f"{py_file.name} has {loc} LOC (must be < 600)"


def test_project_registers_exact_38_tools_in_canonical_order():
    reg = _register_project()
    assert len(reg.order) == 38
    assert tuple(reg.order) == EXPECTED_PROJECT_TOOLS
    assert tuple(project_tools._TOOL_ORDER) == EXPECTED_PROJECT_TOOLS


def test_packages_export_all_legacy_symbols():
    tx_required = (
        "FlpTransactionManager",
        "default_manager",
        "SUPPORTED_OPS",
        "SURGICAL_OPS",
        "VALID_OPS",
        "PENDING_TX_TTL_SEC",
        "MAX_PENDING_TRANSACTIONS",
        "MAX_OPS_PER_TRANSACTION",
        "STORE_DIRNAME",
        "MANIFEST_NAME",
        "MANIFEST_SCHEMA",
        "UNSAVED_HINT",
        "AMBIGUOUS_HINT",
        "parse_fl_window_title",
        "recent_flp_paths",
        "resolve_live_project_path",
        "store_dir",
        "_encode_json_safe",
        "_decode_json_safe",
        "_check_rehydrated_asset_path",
        "_check_op_asset_paths",
        "_atomic_write_bytes",
        "_atomic_write_json",
        "_sha256_bytes",
        "_sha256_file",
        "_recent_mru_entries",
        "_routing_backend",
        "_validate_op",
        "_compile_kwargs",
        "_apply_post_build_ops",
        "_check_pattern_conflicts",
        "flp_builder",
        "flp_parser",
        "flp_writer",
        "path_guard",
        "paths",
        "state_store",
    )
    for attr in tx_required:
        assert hasattr(flp_transaction, attr), f"Missing export on flp_transaction: {attr}"

    project_required = (
        "_TX_MANAGER",
        "get_tx_manager",
        "_TOOL_ORDER",
        "_CLI_RENDER_LOCK",
        "_RENDER_LOCK_POLL_SEC",
        "REOPEN_CONFIRM_SEC",
        "_guard_optional_path",
        "_guard_path_list",
        "_guard_fl_macro_or_path",
        "_guard_channel_specs",
        "_guard_mixer_chains",
        "_guard_tx_paths",
        "_bridge_unavailable",
        "_fl_closed",
        "_changed_flag_check",
        "_resolve_project_path",
        "_reopen_fn",
        "_confirm",
        "_not_confirmed",
        "_tx_is_open",
        "_tx_summary",
        "_record_planned_energy",
        "_journal_entries",
        "_plan_background_render",
        "_live_snapshot_for_memory",
        "_same_file",
        "_auto_populate_memory",
        "_add_automation_clip",
        "get_client",
        "flp_transaction",
        "flp_builder",
        "flp_parser",
        "flp_preview",
        "flp_writer",
        "flp_automation",
        "midi_to_flp",
        "fl_render",
        "fl_windows",
        "action_journal",
        "mcp_ux",
        "job_manager",
        "project_memory",
        "project_sync",
        "song_arranger",
        "session_console",
        "path_guard",
        "state_store",
        "register",
    )
    for attr in project_required:
        assert hasattr(project_tools, attr), f"Missing export on tools.project: {attr}"


def test_dynamic_tx_manager_assignment_propagates_to_tx_versions_and_flp_ops(monkeypatch, tmp_path):
    """Direct assignment to `project._TX_MANAGER` (as done by `server.py` and `flbench`)
    must immediately propagate into `get_tx_manager()`, `_tx_versions.py`, and `_flp_ops.py`."""
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    calls: list[tuple[str, Any]] = []

    class FakeTxManager:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._txs: dict[str, Any] = {
                "tx-dyn": SimpleNamespace(tx_id="tx-dyn", path=flp, label="dyn", ops=[]),
            }

        def begin(self, path: Any, **kw: Any) -> dict[str, Any]:
            calls.append(("begin", str(path)))
            return {"ok": True, "tx_id": "tx-dyn"}

        def queue(self, tx_id: str, op: str, **payload: Any) -> dict[str, Any]:
            calls.append(("queue", (tx_id, op)))
            return {"ok": True, "tx_id": tx_id, "op": op, "queued": 1}

        def preview(self, tx_id: str) -> dict[str, Any]:
            calls.append(("preview", tx_id))
            return {"ok": True, "tx_id": tx_id}

        def commit(self, tx_id: str, **kw: Any) -> dict[str, Any]:
            calls.append(("commit", tx_id))
            return {"ok": True, "tx_id": tx_id, "version_id": "v0002"}

        def abort(self, tx_id: str) -> dict[str, Any]:
            calls.append(("abort", tx_id))
            return {"ok": True, "tx_id": tx_id, "discarded_ops": 0}

        def list_versions(self, path: Any) -> dict[str, Any]:
            calls.append(("list_versions", str(path)))
            return {"ok": True, "head": "v0002", "versions": []}

        def diff_versions(self, path: Any, a: str, b: str) -> dict[str, Any]:
            calls.append(("diff_versions", (str(path), a, b)))
            return {"ok": True, "version_a": a, "version_b": b}

        def rollback(self, path: Any, version_id: str, **kw: Any) -> dict[str, Any]:
            calls.append(("rollback", (str(path), version_id)))
            return {"ok": True, "version_id": version_id}

    fake_mgr = FakeTxManager()
    orig_mgr = project_tools._TX_MANAGER
    reg = _register_project()
    try:
        # Simulate direct attribute assignment as server.py / flbench perform.
        project_tools._TX_MANAGER = fake_mgr
        assert project_tools.get_tx_manager() is fake_mgr
        assert project_tools._tx_is_open("tx-dyn") is True

        monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: None)
        monkeypatch.setattr(
            project_tools,
            "song_arranger",
            SimpleNamespace(
                arrange_song_from_blueprint=lambda *a, **k: {
                    "ok": True,
                    "tx_id": "tx-dyn",
                    "committed": False,
                }
            ),
        )

        # Exercise _tx_versions.py tools
        assert reg.tools["project_tx_begin"](project_path=str(flp))["tx_id"] == "tx-dyn"
        assert reg.tools["project_tx_queue"](tx_id="tx-dyn", op="set_tempo", payload={"tempo": 130})["ok"] is True
        assert reg.tools["project_tx_preview"](tx_id="tx-dyn")["ok"] is True
        assert reg.tools["project_tx_commit"](tx_id="tx-dyn")["version_id"] == "v0002"
        assert reg.tools["project_tx_abort"](tx_id="tx-dyn")["ok"] is True
        assert reg.tools["project_versions"](project_path=str(flp))["head"] == "v0002"
        assert reg.tools["project_version_diff"](project_path=str(flp), version_a="v0001", version_b="v0002")["ok"] is True
        assert reg.tools["project_version_rollback"](project_path=str(flp), version_id="v0001")["ok"] is True

        # Exercise _flp_ops.py commit path (`project_arrange_song(..., commit=True)`)
        arr = reg.tools["project_arrange_song"](project_path=str(flp), commit=True)
        assert arr["ok"] is True and arr["committed"] is True

        assert [name for name, _ in calls] == [
            "begin",
            "queue",
            "preview",
            "commit",
            "abort",
            "list_versions",
            "diff_versions",
            "rollback",
            "commit",
        ]
    finally:
        project_tools._TX_MANAGER = orig_mgr
    assert project_tools.get_tx_manager() is orig_mgr


def test_monkeypatch_project_facades_respected_across_submodules(monkeypatch, tmp_path):
    seen: list[tuple[str, Any]] = []
    flp = tmp_path / "demo.flp"
    flp.write_bytes(b"FLhd")
    mid = tmp_path / "demo.mid"
    mid.write_bytes(b"MThd")

    monkeypatch.setattr(
        project_tools,
        "flp_builder",
        SimpleNamespace(build_flp=lambda out, **kw: seen.append(("flp_builder", out)) or {"ok": True}),
    )
    monkeypatch.setattr(
        project_tools,
        "midi_to_flp",
        SimpleNamespace(
            compile_midi_to_flp=lambda m, out, **kw: seen.append(("midi_to_flp", (m, out))) or {"ok": True}
        ),
    )
    monkeypatch.setattr(
        project_tools,
        "fl_render",
        SimpleNamespace(
            render=lambda p, *a, **kw: seen.append(("fl_render", p)) or {"ok": True},
            fl_instance_count=lambda: 0,
        ),
    )

    class _FakeJournal:
        def history(self, limit: int = 500) -> dict[str, Any]:
            seen.append(("action_journal", limit))
            return {"entries": [{"tool": "mixer_mute", "args": {"track": 1}, "ok": True}]}

    monkeypatch.setattr(
        project_tools,
        "action_journal",
        SimpleNamespace(
            get_journal=lambda: _FakeJournal(),
            JOURNAL_PATH_ENV="FLMCP_JOURNAL_PATH",
            default_journal_path=lambda: tmp_path / "none.json",
        ),
    )
    monkeypatch.setattr(
        project_tools,
        "get_client",
        lambda: SimpleNamespace(call=lambda action, **kw: seen.append(("client", action)) or {"ok": True}),
    )

    reg = _register_project()
    assert reg.tools["project_flp_build"](output_path=str(tmp_path / "out.flp")) == {"ok": True}
    assert reg.tools["project_midi_to_flp"](midi_path=str(mid), output_path=str(tmp_path / "m.flp")) == {"ok": True}
    assert reg.tools["project_render"](flp_path=str(flp)) == {"ok": True}
    assert reg.tools["project_version"]() == {"ok": True}
    entries = project_tools._journal_entries(limit=10)
    assert len(entries) == 1 and entries[0]["tool"] == "mixer_mute"
    assert [tag for tag, _ in seen] == ["flp_builder", "midi_to_flp", "fl_render", "client", "action_journal"]


def test_monkeypatch_flp_transaction_state_store_flp_builder_and_path_guard(monkeypatch, tmp_path):
    flp = _make_tiny_flp(tmp_path / "tx.flp")
    saved_payloads: list[dict[str, Any]] = []
    build_calls: list[dict[str, Any]] = []

    fake_state_store = SimpleNamespace(
        is_persistence_enabled=lambda: True,
        load_state_status=lambda ns, **kw: ("missing", None),
        save_state=lambda ns, payload, **kw: saved_payloads.append({"ns": ns, "payload": payload}),
    )
    monkeypatch.setattr(flp_transaction, "state_store", fake_state_store)

    mgr = flp_transaction.FlpTransactionManager(state_dir=tmp_path / "state", persist_pending=True)
    tx_id = mgr.begin(flp, label="compat")["tx_id"]
    mgr.queue(tx_id, "set_tempo", tempo=135.0)
    assert len(saved_payloads) >= 2
    assert saved_payloads[-1]["ns"] == "transactions"
    assert saved_payloads[-1]["payload"]["transactions"][0]["tx_id"] == tx_id

    # Monkeypatching flp_transaction.flp_builder must intercept compilation inside _compiler.py.
    real_build = flp_builder.build_flp

    def spy_build(out_path: Path, **kw: Any) -> dict[str, Any]:
        build_calls.append({"out": str(out_path), "tempo": kw.get("tempo")})
        return real_build(out_path, **kw)

    monkeypatch.setattr(
        flp_transaction,
        "flp_builder",
        SimpleNamespace(
            build_flp=spy_build,
            verified_summary=flp_builder.verified_summary,
            automation_target_supported=flp_builder.automation_target_supported,
        ),
    )
    prev = mgr.preview(tx_id)
    assert prev["ok"] is True
    assert build_calls and build_calls[0]["tempo"] == 135.0

    # Monkeypatching flp_transaction.path_guard must govern rehydration inside _manager.py.
    persisted_row = saved_payloads[-1]["payload"]["transactions"][0]
    persisted_row["created_at"] = time.time()

    def block_guard(*args: Any, **kwargs: Any) -> Path:
        raise ValueError("Path outside allowed directories")

    monkeypatch.setattr(flp_transaction, "path_guard", SimpleNamespace(guard_path=block_guard))
    outcome, rehydrated = mgr._rehydrate_pending_tx(persisted_row, now=time.time())
    assert outcome == "defer" and rehydrated is None


def test_packages_keep_heavy_audio_imports_lazy():
    code = textwrap.dedent(
        """
        import sys
        import fl_studio_mcp.flp_transaction
        import fl_studio_mcp.tools.project
        heavy = [
            m for m in (
                'numpy', 'librosa', 'sounddevice', 'soundfile', 'scipy',
                'torch', 'demucs', 'dearpygui', 'basic_pitch', 'onnxruntime',
                'sklearn', 'pretty_midi', 'mir_eval', 'mido',
            )
            if m in sys.modules
        ]
        assert not heavy, f'heavy deps imported: {heavy!r}'
        print('OK')
        """
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert res.stdout.strip() == "OK"


def test_monkeypatch_get_tx_manager_propagates_across_project_submodules(monkeypatch, tmp_path):
    """MR1-M1: Monkeypatching `project.get_tx_manager` propagates to `_helpers`, `_flp_ops`, and `_tx_versions`."""
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    calls: list[str] = []

    class PatchedMgr:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._txs: dict[str, Any] = {
                "tx-mp": SimpleNamespace(tx_id="tx-mp", path=flp, label="mp", ops=[]),
            }

        def begin(self, path: Any, **kw: Any) -> dict[str, Any]:
            calls.append("begin")
            return {"ok": True, "tx_id": "tx-mp"}

        def queue(self, tx_id: str, op: str, **payload: Any) -> dict[str, Any]:
            calls.append("queue")
            return {"ok": True, "tx_id": tx_id, "op": op, "queued": 1}

        def preview(self, tx_id: str) -> dict[str, Any]:
            calls.append("preview")
            return {"ok": True, "tx_id": tx_id}

        def commit(self, tx_id: str, **kw: Any) -> dict[str, Any]:
            calls.append("commit")
            return {"ok": True, "tx_id": tx_id, "version_id": "v0002"}

        def abort(self, tx_id: str) -> dict[str, Any]:
            calls.append("abort")
            return {"ok": True, "tx_id": tx_id, "discarded_ops": 0}

        def list_versions(self, path: Any) -> dict[str, Any]:
            calls.append("list_versions")
            return {"ok": True, "head": "v0002", "versions": []}

        def diff_versions(self, path: Any, a: str, b: str) -> dict[str, Any]:
            calls.append("diff_versions")
            return {"ok": True, "version_a": a, "version_b": b}

        def rollback(self, path: Any, version_id: str, **kw: Any) -> dict[str, Any]:
            calls.append("rollback")
            return {"ok": True, "version_id": version_id}

        def summary(self, tx_id: str) -> dict[str, Any]:
            calls.append("summary")
            return {"tx_id": tx_id, "project_path": str(flp), "op_count": 0, "ops": {}}

    patched_mgr = PatchedMgr()
    monkeypatch.setattr(project_tools, "get_tx_manager", lambda: patched_mgr)
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: None)
    monkeypatch.setattr(
        project_tools,
        "song_arranger",
        SimpleNamespace(arrange_song_from_blueprint=lambda *a, **k: {"ok": True, "tx_id": "tx-mp", "committed": False}),
    )

    reg = _register_project()
    assert project_tools._tx_is_open("tx-mp") is True
    assert project_tools._tx_summary("tx-mp")["tx_id"] == "tx-mp"
    project_tools._guard_tx_paths("tx-mp", mode="read")

    assert reg.tools["project_tx_begin"](project_path=str(flp))["tx_id"] == "tx-mp"
    assert reg.tools["project_tx_queue"](tx_id="tx-mp", op="set_tempo", payload={"tempo": 128})["ok"] is True
    assert reg.tools["project_tx_preview"](tx_id="tx-mp")["ok"] is True
    assert reg.tools["project_tx_commit"](tx_id="tx-mp")["version_id"] == "v0002"
    assert reg.tools["project_tx_abort"](tx_id="tx-mp")["ok"] is True
    assert reg.tools["project_versions"](project_path=str(flp))["head"] == "v0002"
    assert reg.tools["project_version_diff"](project_path=str(flp), version_a="v0001", version_b="v0002")["ok"] is True
    assert reg.tools["project_version_rollback"](project_path=str(flp), version_id="v0001")["ok"] is True
    assert reg.tools["project_arrange_song"](project_path=str(flp), commit=True)["committed"] is True

    assert calls == [
        "summary",
        "begin",
        "queue",
        "preview",
        "commit",
        "abort",
        "list_versions",
        "diff_versions",
        "rollback",
        "commit",
    ]


def test_monkeypatch_flp_transaction_dynamic_dispatch_targets(monkeypatch, tmp_path):
    """MR1-M2: Monkeypatching time, _is_tx_expired, _rehydrate_ops, _summarize_ops,
    compile_transaction, preview_transaction, _fl_has_unsaved_changes, and _run_reopen
    on `flp_transaction` dynamically dispatches across `_persistence`, `_ops`, and `_manager`."""
    flp = _make_tiny_flp(tmp_path / "dyn_tx.flp")
    hits: list[str] = []

    # 1) _Transaction.created_at uses _pkg().time.time().
    fake_time = SimpleNamespace(time=lambda: 123456.75, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr(flp_transaction, "time", fake_time)
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    tx_id = mgr.begin(flp, label="ts-test")["tx_id"]
    assert mgr._txs[tx_id].created_at == 123456.75
    mgr.queue(tx_id, "set_tempo", tempo=132.0)

    # 2) summary() dispatches _summarize_ops through _pkg().
    orig_summarize = flp_transaction._summarize_ops

    def spy_summarize(ops: list[dict[str, Any]]) -> tuple[dict[str, int], list[str]]:
        hits.append("_summarize_ops")
        return orig_summarize(ops)

    monkeypatch.setattr(flp_transaction, "_summarize_ops", spy_summarize)
    assert mgr.summary(tx_id)["op_count"] == 1

    # 3) _compile() and preview() dispatch compile_transaction and preview_transaction through _pkg().
    orig_compile = flp_transaction.compile_transaction
    orig_preview = flp_transaction.preview_transaction

    def spy_compile(tx: Any, workdir: Path) -> Any:
        hits.append("compile_transaction")
        return orig_compile(tx, workdir)

    def spy_preview(tx: Any, *, compile_fn: Any = None) -> dict[str, Any]:
        hits.append("preview_transaction")
        return orig_preview(tx, compile_fn=compile_fn or orig_compile)

    monkeypatch.setattr(flp_transaction, "compile_transaction", spy_compile)
    monkeypatch.setattr(flp_transaction, "preview_transaction", spy_preview)
    assert mgr.preview(tx_id)["ok"] is True

    # 4) commit() dispatches _fl_has_unsaved_changes and _run_reopen through _pkg().
    def spy_unsaved(fn: Any) -> tuple[bool, str | None]:
        hits.append("_fl_has_unsaved_changes")
        return False, None

    def spy_reopen(fn: Any, path: Path) -> tuple[bool | None, str, bool]:
        hits.append("_run_reopen")
        return True, "patched reopen", True

    monkeypatch.setattr(flp_transaction, "_fl_has_unsaved_changes", spy_unsaved)
    monkeypatch.setattr(flp_transaction, "_run_reopen", spy_reopen)
    com = mgr.commit(tx_id)
    assert com["ok"] is True and com["reloaded"] is True and com["reload_note"] == "patched reopen"

    # 5) _rehydrate_pending_tx dispatches _is_tx_expired and _rehydrate_ops through _pkg().
    row = {
        "tx_id": "tx-rehyd",
        "path": str(flp),
        "base_sha256": flp_transaction._sha256_file(flp),
        "created_at": 123456.75,
        "beats_per_bar": 4.0,
        "ops": [{"op": "set_tempo", "payload": {"tempo": 140.0}}],
    }

    def spy_expired(created_at: float, *, now: float | None = None) -> bool:
        hits.append("_is_tx_expired")
        return False

    orig_rehydrate = flp_transaction._rehydrate_ops

    def spy_rehydrate_ops(raw_ops: Any, *, beats_per_bar: float, base_version: Any) -> Any:
        hits.append("_rehydrate_ops")
        return orig_rehydrate(raw_ops, beats_per_bar=beats_per_bar, base_version=base_version)

    monkeypatch.setattr(flp_transaction, "_is_tx_expired", spy_expired)
    monkeypatch.setattr(flp_transaction, "_rehydrate_ops", spy_rehydrate_ops)
    outcome, rehydrated = mgr._rehydrate_pending_tx(row, now=123460.0)
    assert outcome == "ok" and rehydrated is not None

    for expected in (
        "_summarize_ops",
        "preview_transaction",
        "compile_transaction",
        "_fl_has_unsaved_changes",
        "_run_reopen",
        "_is_tx_expired",
        "_rehydrate_ops",
    ):
        assert expected in hits, f"Expected dynamic dispatch through flp_transaction for {expected}; got {hits!r}"


def test_resolve_project_path_sync_fallback_keeps_helpers_under_600_loc(monkeypatch, tmp_path):
    """MP2-1: `_resolve_project_path(None)` falls back to `project_sync.list_tracked()` while `_helpers.py` stays < 600 LOC."""
    from fl_studio_mcp import project_sync

    helpers_file = Path(project_tools.__file__).parent / "_helpers.py"
    assert len(helpers_file.read_text(encoding="utf-8").splitlines()) < 600

    flp = _make_tiny_flp(tmp_path / "TrackedFallback.flp")
    project_sync.reset_sync_tracker()
    try:
        project_sync.record_disk_commit(flp, summary="fallback")
        monkeypatch.setattr(
            project_tools.flp_transaction,
            "resolve_live_project_path",
            lambda *, window_title: {"ok": False, "error": "unsaved_project"},
        )
        monkeypatch.setattr(
            project_tools.fl_windows,
            "fl_main_window_title",
            lambda: "TrackedFallback.flp - FL Studio 2026",
            raising=False,
        )
        resolved_path, err = project_tools._resolve_project_path(None)
        assert err is None and resolved_path is not None and Path(resolved_path).resolve() == flp.resolve()
    finally:
        project_sync.reset_sync_tracker()
