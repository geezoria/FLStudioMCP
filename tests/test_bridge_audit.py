"""Deep AST sandbox, protocol parity, handler contract & FL 2024/2025 gating audit
for `fl_bridge/device_FLStudioMCP.py`.

Every invariant in `AGENTS.md` is verified statically against Python 3.12's AST
(FL Studio 2025/2026 bundles Python 3.12.1) and dynamically against minimal
FL-2024-style fake modules without requiring `fl-studio-api-stubs`.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import py_compile
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fl_studio_mcp import __version__
from fl_studio_mcp.protocol import PROTOCOL as SERVER_PROTOCOL

BRIDGE_PATH = Path(__file__).resolve().parents[1] / "fl_bridge" / "device_FLStudioMCP.py"

FORBIDDEN_MODULES: frozenset[str] = frozenset({
    "threading",
    "_thread",
    "multiprocessing",
    "socket",
    "_socket",
    "subprocess",
    "asyncio",
    "urllib",
    "http",
    "ssl",
    "ctypes",
    "shutil",
    "concurrent",
})

FORBIDDEN_OS_CALLS: frozenset[str] = frozenset({
    "remove",
    "unlink",
    "replace",
    "rename",
    "stat",
    "lstat",
    "mkdir",
    "makedirs",
    "rmdir",
    "listdir",
    "scandir",
    "walk",
    "system",
    "popen",
    "fork",
})

FORBIDDEN_TIME_CALLS: frozenset[str] = frozenset({
    "sleep",
})

FORBIDDEN_PATH_METHODS: frozenset[str] = frozenset({
    "unlink",
    "mkdir",
    "rmdir",
    "stat",
    "lstat",
    "iterdir",
    "glob",
    "rglob",
    "rename",
    "replace",
})

VALID_HANDLER_GROUPS: frozenset[str] = frozenset({
    "meta",
    "transport",
    "patterns",
    "channels",
    "mixer",
    "plugins",
    "playlist",
    "arrangement",
    "automation",
    "project",
    "ui",
    "pianoroll",
})

HANDLER_KEY_RE = re.compile(r"^[a-z]+\.[a-zA-Z][a-zA-Z0-9]*$")

# Post-FL-2024 (FL 2025 / FL 2026, API 37-45+) scripting APIs that must be
# backward-compatibility gated via hasattr(...), getattr(...), or try/except AttributeError.
FL_2026_GATED_APIS: frozenset[tuple[str, str]] = frozenset({
    ("patterns", "setPatternLength"),
    ("patterns", "clearPattern"),
    ("patterns", "movePattern"),
    ("patterns", "duplicatePatternData"),
    ("patterns", "incrementPatternLength"),
    ("mixer", "getSlotCount"),
    ("mixer", "getTrackCount"),
    ("mixer", "getPluginMixLevel"),
    ("mixer", "setPluginMixLevel"),
    ("mixer", "getPluginMuteState"),
    ("mixer", "setPluginMuteState"),
    ("mixer", "setCurrentTempo"),
    ("channels", "getSwing"),
    ("channels", "setSwing"),
    ("channels", "setChannelSwing"),
    ("channels", "getChannelSwing"),
    ("channels", "fillEachNSteps"),
    ("channels", "getCurrentStepParam"),
    ("channels", "setStepParameterByIndex"),
    ("channels", "rerollLoopStarterLoop"),
    ("channels", "rerollLoopStarterSteps"),
    ("channels", "rerollLoopStarterSample"),
    ("playlist", "selectTool"),
    ("ui", "showPicker"),
    ("general", "setNumerator"),
    ("general", "setDenominator"),
    ("general", "getNumerator"),
    ("general", "getDenominator"),
    ("general", "getProjectTitle"),
    ("general", "getProjectAuthor"),
    ("general", "getProjectGenre"),
    ("general", "setRecPPQ"),
    ("arrangement", "selectionSet"),
    ("arrangement", "selectionClear"),
    ("arrangement", "selectionIsActive"),
    ("plugins", "getPadInfo"),
})


def _parse_bridge() -> tuple[str, ast.Module]:
    source = BRIDGE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(BRIDGE_PATH), feature_version=(3, 12))
    return source, tree


def _load_bridge_module(name: str = "flmcp_bridge_audit_mod") -> Any:
    spec = importlib.util.spec_from_file_location(name, BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# AST Audit Analyzers
# ---------------------------------------------------------------------------


def find_forbidden_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """Return `(lineno, module_name)` for any forbidden import anywhere in `tree`."""
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_MODULES:
                    violations.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".", 1)[0]
                if root in FORBIDDEN_MODULES:
                    violations.append((node.lineno, node.module))
        elif isinstance(node, ast.Call):
            fn_name = None
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                fn_name = "__import__"
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                fn_name = "import_module"
            if fn_name and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                root = node.args[0].value.split(".", 1)[0]
                if root in FORBIDDEN_MODULES:
                    violations.append((node.lineno, f"{fn_name}({node.args[0].value!r})"))
    return violations


def find_forbidden_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Return `(lineno, call_desc)` for forbidden OS, blocking, Path-FS, or print() calls."""
    os_aliases: set[str] = {"os"}
    time_aliases: set[str] = {"time"}
    path_aliases: set[str] = {"Path"}
    direct_forbidden: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "os":
                    os_aliases.add(bound)
                elif alias.name == "time":
                    time_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "os":
                for alias in node.names:
                    if alias.name in FORBIDDEN_OS_CALLS:
                        direct_forbidden[alias.asname or alias.name] = f"os.{alias.name}"
            elif node.module == "time":
                for alias in node.names:
                    if alias.name in FORBIDDEN_TIME_CALLS:
                        direct_forbidden[alias.asname or alias.name] = f"time.{alias.name}"
            elif node.module == "pathlib":
                for alias in node.names:
                    if alias.name in {"Path", "PosixPath", "WindowsPath"}:
                        path_aliases.add(alias.asname or alias.name)

    path_vars: set[str] = {"SCRIPT_DIR", "COMMAND_FILE", "RESPONSE_FILE", "HEARTBEAT_FILE", "LOG_FILE", "PR_REQUEST", "PR_STATE"}

    def _is_path_expr(expr: ast.AST) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in path_vars
        if isinstance(expr, ast.Call):
            if isinstance(expr.func, ast.Name) and expr.func.id in path_aliases:
                return True
            if isinstance(expr.func, ast.Attribute):
                if expr.func.attr in path_aliases:
                    return True
                if _is_path_expr(expr.func.value):
                    return True
        if isinstance(expr, ast.Attribute):
            return _is_path_expr(expr.value)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            return _is_path_expr(expr.left) or _is_path_expr(expr.right)
        return False

    assigns = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)]
    changed = True
    while changed:
        changed = False
        for node in assigns:
            if _is_path_expr(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in path_vars:
                        path_vars.add(tgt.id)
                        changed = True

    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "print":
                violations.append((node.lineno, "print(...)"))
            elif func.id in direct_forbidden:
                violations.append((node.lineno, f"{direct_forbidden[func.id]}(...)"))
        elif isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name):
                if func.value.id in os_aliases and func.attr in FORBIDDEN_OS_CALLS:
                    violations.append((node.lineno, f"os.{func.attr}(...)"))
                elif func.value.id in time_aliases and func.attr in FORBIDDEN_TIME_CALLS:
                    violations.append((node.lineno, f"time.{func.attr}(...)"))
                elif func.value.id in path_vars and func.attr in FORBIDDEN_PATH_METHODS:
                    violations.append((node.lineno, f"{func.value.id}.{func.attr}(...)"))
            elif func.attr in FORBIDDEN_PATH_METHODS and _is_path_expr(func.value):
                violations.append((node.lineno, f"Path(...).{func.attr}(...)"))
    return violations


def find_bare_excepts(tree: ast.AST) -> list[int]:
    """Return line numbers of every bare `except:` handler in `tree`."""
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and node.type is None
    ]


def _extract_handlers_dict(tree: ast.Module) -> ast.Dict:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_HANDLERS":
                    assert isinstance(node.value, ast.Dict), "_HANDLERS must be a dict literal"
                    return node.value
    raise AssertionError("_HANDLERS assignment not found at module level")


def _stmts_always_exit(stmts: list[ast.stmt]) -> bool:
    """Conservative check: True if executing `stmts` always ends in `return` or `raise`."""
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.If):
            if stmt.orelse and _stmts_always_exit(stmt.body) and _stmts_always_exit(stmt.orelse):
                return True
        elif isinstance(stmt, ast.Try):
            if stmt.finalbody and _stmts_always_exit(stmt.finalbody):
                return True
            try_exits = _stmts_always_exit(stmt.body) or (bool(stmt.orelse) and _stmts_always_exit(stmt.orelse))
            if try_exits and all(_stmts_always_exit(h.body) for h in stmt.handlers):
                return True
    return False


def find_silent_swallowing_handlers(tree: ast.Module, handler_fn_names: set[str]) -> list[tuple[str, str]]:
    """Verify every registered handler always returns/raises and has no bare or top-level silent except."""
    problems: list[tuple[str, str]] = []
    fn_by_name = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in sorted(handler_fn_names):
        fn = fn_by_name.get(name)
        if fn is None:
            problems.append((name, "handler function definition missing at module level"))
            continue
        bare = find_bare_excepts(fn)
        if bare:
            problems.append((name, f"contains bare except: at line(s) {bare}"))
        if not _stmts_always_exit(fn.body):
            problems.append((name, "control flow can fall off end without returning a structured response or raising"))
        # Check if the entire handler body is a single try/except whose except just passes.
        if len(fn.body) == 1 and isinstance(fn.body[0], ast.Try):
            for exc_h in fn.body[0].handlers:
                if not _stmts_always_exit(exc_h.body):
                    problems.append((name, f"top-level except at line {exc_h.lineno} swallows error without return/raise"))
    return problems


def _is_hasattr_check(expr: ast.AST, mod_name: str, attr_name: str) -> bool:
    """True when `expr` contains `hasattr(<mod_name>, <attr_name>)` (or checks attr inside all/any tuple)."""
    for node in ast.walk(expr):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "hasattr" and len(node.args) == 2:
            arg0, arg1 = node.args
            if isinstance(arg0, ast.Name) and arg0.id == mod_name:
                if isinstance(arg1, ast.Constant) and arg1.value == attr_name:
                    return True
                # Support `all(hasattr(mixer, fn) for fn in ("getEqGain", "getEqFrequency"))`
                if isinstance(arg1, ast.Name):
                    for inner in ast.walk(expr):
                        if isinstance(inner, ast.Constant) and inner.value == attr_name:
                            return True
    return False


def _catches_attribute_error(handler: ast.ExceptHandler) -> bool:
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name):
        return handler.type.id in {"AttributeError", "Exception", "BaseException"}
    if isinstance(handler.type, ast.Tuple):
        return any(
            isinstance(elt, ast.Name) and elt.id in {"AttributeError", "Exception", "BaseException"}
            for elt in handler.type.elts
        )
    return False


# Paired FL 2026 APIs introduced in the same FL build where guarding the writer
# (`hasattr(channels, "setSwing")`) establishes the API 42 pair (`getSwing`/`setSwing`).
_PAIRED_FL_2026_APIS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("channels", "setSwing"): (("channels", "getSwing"),),
    ("channels", "getSwing"): (("channels", "setSwing"),),
}


def _expand_paired_guards(pairs: set[tuple[str, str]]) -> set[tuple[str, str]]:
    expanded = set(pairs)
    for pair in list(pairs):
        expanded.update(_PAIRED_FL_2026_APIS.get(pair, ()))
    return expanded


def _extract_negated_hasattr_guards(test: ast.AST) -> set[tuple[str, str]]:
    """Extract `(mod, attr)` pairs guaranteed to exist when `test` evaluates False.

    Handles both `if not hasattr(m, 'a'): return` and `if not hasattr(m, 'a') or ...: return`.
    """
    found: set[tuple[str, str]] = set()
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        for pair in FL_2026_GATED_APIS:
            if _is_hasattr_check(test.operand, pair[0], pair[1]):
                found.add(pair)
    elif isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        for branch in test.values:
            found.update(_extract_negated_hasattr_guards(branch))
    return _expand_paired_guards(found)


def _extract_positive_hasattr_guards(test: ast.AST) -> set[tuple[str, str]]:
    """Extract `(mod, attr)` pairs guaranteed to exist when `test` evaluates True.

    Handles both `if hasattr(m, 'a'): ...` and `if hasattr(m, 'a') and ...: ...`.
    """
    found: set[tuple[str, str]] = set()
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for branch in test.values:
            found.update(_extract_positive_hasattr_guards(branch))
    elif not (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)):
        for pair in FL_2026_GATED_APIS:
            if _is_hasattr_check(test, pair[0], pair[1]):
                found.add(pair)
    return _expand_paired_guards(found)


def find_unguarded_fl2026_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Return `(lineno, 'mod.attr')` for any direct FL 2026-only API call lacking a guard."""
    violations: list[tuple[int, str]] = []

    def _walk_block(
        stmts: list[ast.stmt],
        guarded: set[tuple[str, str]],
        in_attr_try: bool,
    ) -> None:
        active_guards = set(guarded)
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                pos_guards = active_guards | _extract_positive_hasattr_guards(stmt.test)
                neg_guards = active_guards | _extract_negated_hasattr_guards(stmt.test)
                _walk_expr(stmt.test, active_guards, in_attr_try)
                _walk_block(stmt.body, pos_guards, in_attr_try)
                _walk_block(stmt.orelse, neg_guards, in_attr_try)
                # Early-return guard: `if not hasattr(mod, "attr") [or ...]: return ...`
                if _stmts_always_exit(stmt.body):
                    active_guards.update(neg_guards)
                if stmt.orelse and _stmts_always_exit(stmt.orelse):
                    active_guards.update(pos_guards)
            elif isinstance(stmt, ast.Try):
                catches = any(_catches_attribute_error(h) for h in stmt.handlers)
                _walk_block(stmt.body, active_guards, in_attr_try or catches)
                for h in stmt.handlers:
                    _walk_block(h.body, active_guards, in_attr_try)
                _walk_block(stmt.orelse, active_guards, in_attr_try)
                _walk_block(stmt.finalbody, active_guards, in_attr_try)
            elif isinstance(stmt, (ast.For, ast.While)):
                _walk_expr(stmt.iter if isinstance(stmt, ast.For) else stmt.test, active_guards, in_attr_try)
                _walk_block(stmt.body, active_guards, in_attr_try)
                _walk_block(stmt.orelse, active_guards, in_attr_try)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    _walk_expr(item.context_expr, active_guards, in_attr_try)
                _walk_block(stmt.body, active_guards, in_attr_try)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_block(stmt.body, active_guards, in_attr_try)
            else:
                _walk_expr(stmt, active_guards, in_attr_try)

    def _walk_expr(node: ast.AST, guarded: set[tuple[str, str]], in_attr_try: bool) -> None:
        if isinstance(node, ast.IfExp):
            pos = set(guarded)
            for mod_name, attr_name in FL_2026_GATED_APIS:
                if _is_hasattr_check(node.test, mod_name, attr_name):
                    pos.add((mod_name, attr_name))
            _walk_expr(node.test, guarded, in_attr_try)
            _walk_expr(node.body, pos, in_attr_try)
            _walk_expr(node.orelse, guarded, in_attr_try)
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            running = set(guarded)
            for val in node.values:
                _walk_expr(val, running, in_attr_try)
                for mod_name, attr_name in FL_2026_GATED_APIS:
                    if _is_hasattr_check(val, mod_name, attr_name):
                        running.add((mod_name, attr_name))
            return
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            pair = (node.value.id, node.attr)
            if pair in FL_2026_GATED_APIS and pair not in guarded and not in_attr_try:
                violations.append((node.lineno, f"{pair[0]}.{pair[1]}"))
        for child in ast.iter_child_nodes(node):
            _walk_expr(child, guarded, in_attr_try)

    if isinstance(tree, ast.Module):
        _walk_block(tree.body, set(), False)
    return violations


# ---------------------------------------------------------------------------
# Bridge Audit Tests
# ---------------------------------------------------------------------------


def test_bridge_parses_python_312_and_compiles() -> None:
    _source, tree = _parse_bridge()
    assert isinstance(tree, ast.Module)
    # Also verify py_compile succeeds cleanly.
    py_compile.compile(str(BRIDGE_PATH), doraise=True)


def test_bridge_has_no_forbidden_imports() -> None:
    _source, tree = _parse_bridge()
    violations = find_forbidden_imports(tree)
    assert violations == [], f"Forbidden sandbox imports in bridge: {violations}"


def test_bridge_has_no_forbidden_os_blocking_or_print_calls() -> None:
    _source, tree = _parse_bridge()
    violations = find_forbidden_calls(tree)
    assert violations == [], f"Forbidden OS/blocking/print calls in bridge: {violations}"


def test_bridge_protocol_and_version_parity() -> None:
    _source, tree = _parse_bridge()
    literals: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in {"PROTOCOL", "BRIDGE_VERSION"}:
                    literals[tgt.id] = node.value.value
    assert literals.get("PROTOCOL") == SERVER_PROTOCOL
    assert literals.get("BRIDGE_VERSION") == __version__

    mod = _load_bridge_module("flmcp_bridge_audit_parity")
    assert mod.PROTOCOL == SERVER_PROTOCOL
    assert mod.BRIDGE_VERSION == __version__


def test_bridge_handlers_registry_signatures_and_exception_safety() -> None:
    _source, tree = _parse_bridge()
    assert find_bare_excepts(tree) == [], "Bridge must not contain any bare except: clauses"

    handlers_dict = _extract_handlers_dict(tree)
    seen_keys: set[str] = set()
    ast_handler_fns: set[str] = set()
    for k_node, v_node in zip(handlers_dict.keys, handlers_dict.values):
        assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str), f"Non-string handler key: {k_node}"
        key = k_node.value
        assert key not in seen_keys, f"Duplicate handler key in _HANDLERS: {key!r}"
        seen_keys.add(key)
        assert HANDLER_KEY_RE.fullmatch(key), f"Invalid handler key format: {key!r}"
        group = key.split(".", 1)[0]
        assert group in VALID_HANDLER_GROUPS, f"Unknown handler group {group!r} in {key!r}"
        assert isinstance(v_node, ast.Name), f"Handler value for {key!r} must be a function reference"
        ast_handler_fns.add(v_node.id)

    # Every top-level h_* function must be registered (no orphaned dead handlers).
    top_h_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("h_")}
    assert top_h_defs == ast_handler_fns, f"Orphaned/unregistered h_* handlers: {top_h_defs ^ ast_handler_fns}"

    # Verify exception-safety and return paths statically.
    swallowing = find_silent_swallowing_handlers(tree, ast_handler_fns)
    assert swallowing == [], f"Handler exception/return audit failures: {swallowing}"

    # Verify runtime callability and exact 1-positional-arg signature `(params)`.
    mod = _load_bridge_module("flmcp_bridge_audit_handlers")
    assert len(mod._HANDLERS) == len(seen_keys) and len(mod._HANDLERS) >= 150
    for key, fn in mod._HANDLERS.items():
        assert callable(fn), f"Handler {key!r} is not callable"
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        assert len(params) == 1, f"Handler {key!r} ({fn.__name__}) must take exactly 1 arg, got {sig}"
        assert params[0].kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ), f"Handler {key!r} ({fn.__name__}) arg must be positional: {sig}"


def test_bridge_fl2026_apis_are_statically_gated() -> None:
    _source, tree = _parse_bridge()
    unguarded = find_unguarded_fl2026_calls(tree)
    assert unguarded == [], f"Unguarded FL 2026-only API calls found: {unguarded}"

    # Also verify 2-arg patterns.clonePattern(src, dest) (API 43+) is gated by `_api_version()`.
    clone_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "h_patterns_clone"
    )
    clone_src = ast.unparse(clone_fn)
    assert "_api_version()" in clone_src and "< 43" in clone_src


def test_bridge_fl2024_runtime_graceful_degradation(monkeypatch: pytest.MonkeyPatch) -> None:
    """When running on an FL 2024 build (API 35, lacking FL 2026 attrs), gated handlers
    must return structured `ok=False` + `hint` (or safe fallback) and never raise AttributeError."""
    mod = _load_bridge_module("flmcp_bridge_audit_fl2024")

    # Minimal FL 2024 fakes omitting all FL 2025/2026 functions.
    fake_general = SimpleNamespace(getVersion=lambda: 35, getRecPPQ=lambda: 96)
    fake_patterns = SimpleNamespace(
        patternMax=lambda: 999,
        patternNumber=lambda: 1,
        patternCount=lambda: 1,
        getPatternName=lambda idx: f"Pattern {idx}",
        getPatternLength=lambda idx: 16,
        isPatternDefault=lambda idx: False,
        clonePattern=lambda src: None,
        setPatternName=lambda idx, name: None,
    )
    fake_channels = SimpleNamespace(channelCount=lambda _g=True: 4)
    fake_mixer = SimpleNamespace(trackCount=lambda: 127)
    fake_playlist = SimpleNamespace(trackCount=lambda: 100)
    fake_ui = SimpleNamespace()
    fake_arrangement = SimpleNamespace(selectionStart=lambda: 0, selectionEnd=lambda: 0)
    fake_plugins = SimpleNamespace(isValid=lambda *_a: 1)
    fake_midi = SimpleNamespace()

    for attr, fake in (
        ("general", fake_general),
        ("patterns", fake_patterns),
        ("channels", fake_channels),
        ("mixer", fake_mixer),
        ("playlist", fake_playlist),
        ("ui", fake_ui),
        ("arrangement", fake_arrangement),
        ("plugins", fake_plugins),
        ("midi", fake_midi),
    ):
        monkeypatch.setattr(mod, attr, fake)

    unsupported_cases: list[tuple[str, dict[str, Any]]] = [
        ("patterns.setLength", {"index": 1, "steps": 16}),
        ("patterns.clear", {"index": 1}),
        ("patterns.move", {"direction": 1}),
        ("patterns.duplicateData", {"index": 1}),
        ("patterns.clone", {"index": 1, "dest_index": 3}),
        ("channels.getSwing", {}),
        ("channels.setSwing", {"amount": 0.4}),
        ("channels.fillEachNSteps", {"index": 0, "interval": 4}),
        ("channels.getStepParams", {"index": 0, "step": 0}),
        ("channels.setStepParam", {"index": 0, "step": 0, "param": "velocity", "value": 100}),
        ("channels.rerollLoopStarter", {"index": 0, "target": "loop"}),
        ("playlist.selectTool", {"tool": "pencil"}),
        ("ui.showPicker", {"mode": "plugin"}),
        ("arrangement.setSelection", {"start_bar": 1, "end_bar": 5}),
        ("arrangement.clearSelection", {}),
        ("plugins.fpcPads", {"index": 0}),
    ]
    for action, params in unsupported_cases:
        res = mod._execute(action, params)
        assert isinstance(res, dict), f"{action} returned non-dict: {res!r}"
        assert res.get("ok") is False, f"{action} should report ok=False on FL 2024: {res}"
        assert res.get("error") and res.get("hint"), f"{action} missing error/hint: {res}"

    # Fallback-capable FL 2026 APIs degrade to FL 2024 defaults cleanly.
    assert mod._execute("mixer.slotCount", {"track": 1}) == {"count": 10}
    assert mod._execute("mixer.count", {}) == {"count": 127}


# ---------------------------------------------------------------------------
# Meta-tests: prove the AST auditors genuinely catch synthetic violations
# ---------------------------------------------------------------------------


def test_ast_auditors_catch_synthetic_violations() -> None:
    bad_imports = ast.parse(
        "import threading\n"
        "from urllib.request import urlopen\n"
        "def f():\n"
        "    import subprocess\n"
        "    __import__('socket')\n",
        feature_version=(3, 12),
    )
    found_imp = find_forbidden_imports(bad_imports)
    assert len(found_imp) == 4

    bad_calls = ast.parse(
        "import os as _o, time as _t\n"
        "from os import unlink as rm\n"
        "from pathlib import Path\n"
        "p = Path('x')\n"
        "q = p / 'sub'\n"
        "s = 'a,b'.replace(',', '.')\n"
        "_o.remove('a')\n"
        "rm('b')\n"
        "_t.sleep(0.1)\n"
        "p.unlink()\n"
        "(Path('a') / 'b').unlink()\n"
        "(p / 'c' / 'd').mkdir()\n"
        "q.stat()\n"
        "print('oops')\n",
        feature_version=(3, 12),
    )
    found_calls = find_forbidden_calls(bad_calls)
    # str.replace must NOT be flagged, while the 8 bad calls (including Path / join receivers) MUST be flagged.
    assert len(found_calls) == 8, found_calls

    bad_except = ast.parse(
        "def h_bad(p):\n"
        "    try:\n"
        "        return {'ok': True}\n"
        "    except:\n"
        "        pass\n",
        feature_version=(3, 12),
    )
    assert len(find_bare_excepts(bad_except)) == 1
    assert len(find_silent_swallowing_handlers(bad_except, {"h_bad"})) >= 1

    unguarded_2026 = ast.parse(
        "def h_bad(p):\n"
        "    patterns.setPatternLength(1, 16)\n"
        "    channels.setSwing(0.5)\n"
        "def h_good_hasattr(p):\n"
        "    if not hasattr(patterns, 'setPatternLength'):\n"
        "        return {'ok': False}\n"
        "    patterns.setPatternLength(1, 16)\n"
        "def h_good_try(p):\n"
        "    try:\n"
        "        channels.setSwing(0.5)\n"
        "    except AttributeError:\n"
        "        return {'ok': False}\n",
        feature_version=(3, 12),
    )
    flagged = find_unguarded_fl2026_calls(unguarded_2026)
    assert [name for _, name in flagged] == ["patterns.setPatternLength", "channels.setSwing"]
