"""Register enabled tools with explicit MCP behavior hints and catalog metadata."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ..protocol import RPCError

_Tool = TypeVar("_Tool", bound=Callable[..., Any])
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolSpec:
    """Full registration descriptor for one tool (whether currently active or deferred)."""

    name: str
    group: str
    fn: Callable[..., Any]
    wrapped: Callable[..., Any]
    title: str
    description: str
    annotations: ToolAnnotations
    meta: dict[str, Any] | None = None

    @property
    def summary(self) -> str:
        first = (self.description.splitlines() or [""])[0].strip()
        return first


def explain_errors(fn: _Tool) -> _Tool:
    """Let the model read why a tool failed.

    MCP 2 sends the text of a ToolError to the client but replaces any other
    exception with "Error executing tool X". Bridge errors, timeouts and
    argument checks are all things the model can act on, so pass them on.
    """
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except ToolError:
                raise
            except Exception as exc:
                log.debug("%s failed", fn.__name__, exc_info=True)
                text = str(exc) if isinstance(exc, RPCError) else f"{type(exc).__name__}: {exc}"
                raise ToolError(text) from exc
        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except Exception as exc:
            log.debug("%s failed", fn.__name__, exc_info=True)
            text = str(exc) if isinstance(exc, RPCError) else f"{type(exc).__name__}: {exc}"
            raise ToolError(text) from exc
    return wrapper  # type: ignore[return-value]


class ToolRegistrar:
    def __init__(
        self,
        server: MCPServer,
        include: Callable[[str], bool],
        *,
        group: str = "",
        on_spec: Callable[[ToolSpec, bool], None] | None = None,
    ) -> None:
        self.server = server
        self.include = include
        self.group = group
        self.on_spec = on_spec

    def read(
        self, title: str, *, meta: dict[str, Any] | None = None,
    ) -> Callable[[_Tool], _Tool]:
        return self._tool(title, read_only=True, idempotent=True, destructive=False, meta=meta)

    def write(
        self,
        title: str,
        *,
        idempotent: bool = False,
        destructive: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Callable[[_Tool], _Tool]:
        return self._tool(
            title, read_only=False, idempotent=idempotent, destructive=destructive, meta=meta,
        )

    def _tool(
        self,
        title: str,
        *,
        read_only: bool,
        idempotent: bool,
        destructive: bool,
        meta: dict[str, Any] | None = None,
    ) -> Callable[[_Tool], _Tool]:
        def register(fn: _Tool) -> _Tool:
            wrapped = explain_errors(fn)
            description = inspect.cleandoc(fn.__doc__ or "")
            annotations = ToolAnnotations(
                read_only_hint=read_only,
                idempotent_hint=idempotent,
                destructive_hint=destructive,
                open_world_hint=False,
            )
            enabled = self.include(fn.__name__)
            spec = ToolSpec(
                name=fn.__name__,
                group=self.group,
                fn=fn,
                wrapped=wrapped,
                title=title,
                description=description,
                annotations=annotations,
                meta=meta,
            )
            if self.on_spec is not None:
                self.on_spec(spec, enabled)
            if enabled:
                self.server.add_tool(
                    wrapped,
                    title=title,
                    description=description,
                    annotations=annotations,
                    meta=meta,
                )
            return fn
        return register
