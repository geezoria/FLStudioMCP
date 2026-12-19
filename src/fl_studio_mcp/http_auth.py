"""Production Bearer-token authentication and transport security for Streamable HTTP MCP 2.x.

Provides fail-closed bearer authentication for remote/Tailscale multi-machine
FL Studio MCP deployments using ``mcp.server.auth`` primitives:

- ``StaticBearerTokenVerifier`` — constant-time ``hmac.compare_digest`` token
  verification implementing ``mcp.server.auth.provider.TokenVerifier``.
- ``build_transport_security`` — strict DNS-rebinding ``Host`` / ``Origin``
  allowlist builder returning ``TransportSecuritySettings``.
- ``resolve_http_auth`` — resolves token from explicit CLI/API arg,
  ``FLMCP_HTTP_TOKEN``, or fail-closed ephemeral generation when
  ``allow_remote=True`` unless ``allow_insecure_no_auth=True``.

Pure stdlib + ``mcp`` only at import time. Never prints to stdout.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
from collections.abc import Iterable
from typing import Any

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl

log = logging.getLogger(__name__)

HTTP_TOKEN_ENV = "FLMCP_HTTP_TOKEN"
ALLOWED_HOSTS_ENV = "FLMCP_ALLOWED_HOSTS"
DEFAULT_MIN_TOKEN_LENGTH = 12
DEFAULT_CLIENT_ID = "flmcp-client"
DEFAULT_SCOPES: tuple[str, ...] = ("flmcp",)
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _normalize_host(host: str) -> str:
    if not isinstance(host, str) or not host.strip():
        raise ValueError("HTTP host must be a non-empty string")
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ValueError("HTTP host must be a non-empty string")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned):
        raise ValueError(f"HTTP host contains invalid whitespace or control characters: {host!r}")
    if cleaned.casefold() == "localhost":
        return "localhost"
    return cleaned


def _format_host_for_url(clean_host: str) -> str:
    """Bracket IPv6 literals for RFC 3986 URLs and Host headers."""
    if ":" in clean_host and not (clean_host.startswith("[") and clean_host.endswith("]")):
        return f"[{clean_host}]"
    return clean_host


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"HTTP port must be an integer 0..65535, got {port!r}")
    return port


def _validate_token_string(tok: Any, *, min_length: int) -> str:
    if not isinstance(tok, str):
        raise ValueError(f"Bearer token must be a string, got {type(tok).__name__}")
    cleaned = tok.strip()
    if not cleaned or cleaned != tok:
        raise ValueError("Bearer token must not be empty or contain leading/trailing whitespace")
    if any(ord(c) < 0x21 or ord(c) > 0x7E for c in cleaned):
        raise ValueError("Bearer token must contain only printable non-whitespace ASCII characters")
    if len(cleaned) < min_length:
        raise ValueError(
            f"Bearer token is too short ({len(cleaned)} chars; minimum {min_length} chars required)"
        )
    return cleaned


class StaticBearerTokenVerifier(TokenVerifier):
    """Constant-time bearer token verifier for single- or multi-client studio deployments."""

    def __init__(
        self,
        tokens: Iterable[str],
        *,
        min_length: int = DEFAULT_MIN_TOKEN_LENGTH,
        client_id: str = DEFAULT_CLIENT_ID,
        scopes: Iterable[str] = DEFAULT_SCOPES,
        resource: str | None = None,
    ) -> None:
        if isinstance(tokens, (str, bytes)):
            raise ValueError("tokens must be an iterable of token strings, not a single string")
        if isinstance(min_length, bool) or not isinstance(min_length, int) or min_length < 1:
            raise ValueError(f"min_length must be a positive integer, got {min_length!r}")
        validated: list[str] = []
        seen: set[str] = set()
        for raw in tokens:
            tok = _validate_token_string(raw, min_length=min_length)
            if tok not in seen:
                seen.add(tok)
                validated.append(tok)
        if not validated:
            raise ValueError("StaticBearerTokenVerifier requires at least one valid non-empty token")
        if not isinstance(client_id, str) or not client_id.strip():
            raise ValueError("client_id must be a non-empty string")
        norm_scopes = [str(s).strip() for s in scopes if str(s).strip()]
        if not norm_scopes:
            norm_scopes = list(DEFAULT_SCOPES)

        self._tokens: tuple[str, ...] = tuple(validated)
        self._client_id: str = client_id.strip()
        self._scopes: tuple[str, ...] = tuple(norm_scopes)
        self._resource: str | None = str(resource) if resource is not None else None

    @property
    def token_count(self) -> int:
        return len(self._tokens)

    @property
    def resource(self) -> str | None:
        return self._resource

    async def verify_token(self, token: str) -> AccessToken | None:
        """Verify ``token`` in constant time across all configured tokens."""
        if not isinstance(token, str) or not token:
            return None
        matched: str | None = None
        for expected in self._tokens:
            if hmac.compare_digest(token, expected):
                matched = expected
        if matched is None:
            return None
        return AccessToken(
            token=matched,
            client_id=self._client_id,
            scopes=list(self._scopes),
            resource=self._resource,
        )


def _has_explicit_port(host_entry: str) -> bool:
    if host_entry.startswith("["):
        return "]:" in host_entry
    return ":" in host_entry


def build_transport_security(
    host: str,
    port: int,
    *,
    extra_allowed_hosts: list[str] | None = None,
) -> TransportSecuritySettings:
    """Build strict DNS-rebinding ``TransportSecuritySettings`` for Streamable HTTP."""
    clean_host = _normalize_host(host)
    clean_port = _validate_port(port)
    fmt_host = _format_host_for_url(clean_host)

    allowed_hosts: list[str] = []
    seen_hosts: set[str] = set()

    def _add_host(entry: str) -> None:
        cleaned = entry.strip()
        if not cleaned:
            return
        key = cleaned.casefold()
        if key not in seen_hosts:
            seen_hosts.add(key)
            allowed_hosts.append(cleaned)

    def _add_base(base: str) -> None:
        if clean_port == 0:
            _add_host(f"{base}:*")
        else:
            _add_host(f"{base}:{clean_port}")
            if clean_port in (80, 443):
                _add_host(base)

    for loopback in ("127.0.0.1", "localhost", "[::1]"):
        _add_base(loopback)
    if fmt_host.casefold() not in {"127.0.0.1", "localhost", "[::1]"}:
        _add_base(fmt_host)

    extras: list[str] = []
    if extra_allowed_hosts:
        extras.extend(str(item) for item in extra_allowed_hosts)
    env_extras = os.environ.get(ALLOWED_HOSTS_ENV, "").strip()
    if env_extras:
        extras.extend(part.strip() for part in env_extras.split(",") if part.strip())

    for raw_extra in extras:
        cleaned_extra = raw_extra.strip()
        if not cleaned_extra or any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned_extra):
            continue
        if _has_explicit_port(cleaned_extra):
            _add_host(cleaned_extra)
        else:
            _add_base(_format_host_for_url(_normalize_host(cleaned_extra)))

    allowed_origins: list[str] = []
    seen_origins: set[str] = set()
    for h in allowed_hosts:
        for scheme in ("http", "https"):
            origin = f"{scheme}://{h}"
            key = origin.casefold()
            if key not in seen_origins:
                seen_origins.add(key)
                allowed_origins.append(origin)

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


def resolve_http_auth(
    *,
    host: str,
    port: int,
    token: str | None = None,
    allow_remote: bool = False,
    allow_insecure_no_auth: bool = False,
    extra_allowed_hosts: list[str] | None = None,
) -> dict[str, Any]:
    """Resolve Streamable HTTP bearer-token authentication & transport security.

    Resolution order:
    1. Explicit ``token`` argument.
    2. ``FLMCP_HTTP_TOKEN`` environment variable.
    3. If ``allow_remote=True`` (or non-loopback host) and ``allow_insecure_no_auth``
       is False: auto-generates a strong cryptographic ephemeral bearer token so
       remote binding is **never** silently unauthenticated (fail-closed).
    4. On pure loopback without a token: authentication stays optional while DNS
       rebinding protection remains active.
    """
    clean_host = _normalize_host(host)
    clean_port = _validate_port(port)
    is_loopback = clean_host.casefold() in LOOPBACK_HOSTS
    fmt_host = _format_host_for_url(clean_host)

    resolved_token: str | None = None
    token_source = "none"
    auto_generated = False

    if token is not None:
        if not isinstance(token, str) or not token.strip():
            raise ValueError("Explicit HTTP bearer token must be a non-empty string")
        resolved_token = _validate_token_string(token, min_length=DEFAULT_MIN_TOKEN_LENGTH)
        token_source = "argument"
    else:
        env_raw = os.environ.get(HTTP_TOKEN_ENV)
        if env_raw is not None and env_raw.strip():
            resolved_token = _validate_token_string(env_raw.strip(), min_length=DEFAULT_MIN_TOKEN_LENGTH)
            token_source = "env"
        elif (allow_remote or not is_loopback) and not allow_insecure_no_auth:
            resolved_token = secrets.token_urlsafe(32)
            token_source = "generated"
            auto_generated = True

    transport_security = build_transport_security(
        clean_host,
        clean_port,
        extra_allowed_hosts=extra_allowed_hosts,
    )

    host_authority = f"{fmt_host}:{clean_port}" if clean_port > 0 else fmt_host
    issuer_url = f"http://{host_authority}"
    resource_server_url = f"{issuer_url}/mcp"

    verifier: StaticBearerTokenVerifier | None = None
    auth_settings: AuthSettings | None = None
    if resolved_token is not None:
        verifier = StaticBearerTokenVerifier(
            [resolved_token],
            client_id=DEFAULT_CLIENT_ID,
            scopes=DEFAULT_SCOPES,
            resource=resource_server_url,
        )
        auth_settings = AuthSettings(
            issuer_url=AnyHttpUrl(issuer_url),
            resource_server_url=AnyHttpUrl(resource_server_url),
            required_scopes=list(DEFAULT_SCOPES),
            validate_token_resource=True,
        )

    return {
        "auth_enabled": verifier is not None,
        "token": resolved_token,
        "token_source": token_source,
        "auto_generated": auto_generated,
        "token_verifier": verifier,
        "auth_settings": auth_settings,
        "transport_security": transport_security,
        "resource_server_url": resource_server_url,
        "is_loopback": is_loopback,
    }


__all__ = [
    "ALLOWED_HOSTS_ENV",
    "DEFAULT_CLIENT_ID",
    "DEFAULT_MIN_TOKEN_LENGTH",
    "DEFAULT_SCOPES",
    "HTTP_TOKEN_ENV",
    "LOOPBACK_HOSTS",
    "StaticBearerTokenVerifier",
    "build_transport_security",
    "resolve_http_auth",
]
