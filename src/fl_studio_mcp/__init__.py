"""fLMCP — MCP server that lets AI assistants control FL Studio."""
import sys as _sys

__version__ = "2.0.0"


def _keep_platform_off_wmi() -> None:
    """Have `platform` skip its WMI query on the Python versions where that query can break the process.

    `import soundfile` asks `platform.machine()`, which asks WMI from a helper thread. On Python 3.12.0
    to 3.13.3 a thread that outlives the 0.1 s limit reads freed memory and closes some unrelated
    handle of the process. Seen on a busy PC: it was the handle through which Windows loads DLLs, and
    SciPy then failed to import with "The handle is invalid" until the server restarted. `platform`
    has its own way to answer without WMI, which this makes it use.
    """
    if _sys.platform != "win32" or not (3, 12) <= _sys.version_info[:3] < (3, 13, 4):
        return
    if "platform" not in _sys.modules:
        _sys.modules.setdefault("_wmi", None)  # type: ignore[arg-type]  # `import _wmi` now raises ImportError
        return

    def _wmi_query(*_keys: object) -> None:
        raise OSError("not supported")

    _sys.modules["platform"]._wmi_query = _wmi_query  # type: ignore[attr-defined]


_keep_platform_off_wmi()
