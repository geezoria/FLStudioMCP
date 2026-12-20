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

import hashlib
import hmac
import ipaddress
import logging
import os
import re
import secrets
import tempfile
from collections.abc import Iterable
from pathlib import Path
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


_FORBIDDEN_HOST_CHARS: frozenset[str] = frozenset("/@?#*\\;'\"")
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _check_raw_host_chars(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    for ch in value:
        code = ord(ch)
        if code <= 0x1F or code == 0x7F or ch.isspace() or ch in _FORBIDDEN_HOST_CHARS:
            raise ValueError(f"{field} contains forbidden characters: {value!r}")
    return value


def _normalize_host(host: str) -> str:
    raw = _check_raw_host_chars(host, field="HTTP host")
    if raw.startswith("[") or raw.endswith("]"):
        if not (raw.startswith("[") and raw.endswith("]")):
            raise ValueError(f"Malformed bracketed IPv6 host: {host!r}")
        inner = raw[1:-1]
        if not inner:
            raise ValueError("HTTP host must be a non-empty string")
        try:
            addr = ipaddress.IPv6Address(inner)
        except ValueError as exc:
            raise ValueError(f"Invalid bracketed IPv6 address: {host!r}") from exc
        return str(addr).lower()

    try:
        addr_ip = ipaddress.ip_address(raw)
    except ValueError:
        pass
    else:
        return str(addr_ip).lower()

    if ":" in raw or "[" in raw or "]" in raw:
        raise ValueError(f"Invalid HTTP host (unexpected ':' or bracket): {host!r}")

    lower = raw.lower()
    if len(lower) > 253:
        raise ValueError(f"HTTP hostname exceeds 253 characters: {host!r}")
    labels = lower.split(".")
    if any(not _DNS_LABEL_RE.fullmatch(label) for label in labels):
        raise ValueError(f"Invalid DNS hostname: {host!r}")
    if all(label.isdigit() for label in labels):
        raise ValueError(f"Invalid numeric IPv4/hostname: {host!r}")
    return lower


def format_host_for_url(clean_host: str) -> str:
    """Bracket IPv6 literals and lowercase DNS/IPv6 hex for RFC 3986 URLs and Host headers."""
    lower = clean_host.lower()
    if ":" in lower and not (lower.startswith("[") and lower.endswith("]")):
        return f"[{lower}]"
    return lower


_format_host_for_url = format_host_for_url


def _validate_port(port: int) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(
            f"HTTP port must be an explicit integer 1..65535 (resolve ephemeral port 0 first), got {port!r}"
        )
    return port


def _parse_port_str(port_str: str, *, raw_entry: str) -> int:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        raise ValueError(f"Invalid port in host entry: {raw_entry!r}")
    return _validate_port(int(port_str))


def token_fingerprint(token: str) -> str:
    """Return a non-secret 12-hex-char SHA-256 prefix fingerprint for safe structured logging."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def write_ephemeral_token_file(token: str, *, directory: Path | None = None) -> Path:
    """Write an ephemeral bearer token to a private ``0600`` file and return its path."""
    base_dir = Path(directory) if directory is not None else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(16):
        candidate = base_dir / f"flmcp-http-token-{os.getpid()}-{secrets.token_hex(8)}.tok"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            fd = os.open(str(candidate), flags, 0o600)
        except FileExistsError:
            continue
        try:
            if os.name != "nt":
                os.chmod(candidate, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(token + "\n")
        except Exception:
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return candidate
    raise RuntimeError("Could not allocate unique ephemeral token file")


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
        # `compare_digest` raises TypeError on non-ASCII str operands, so compare bytes.
        supplied = token.encode("utf-8", "surrogatepass")
        matched: str | None = None
        for expected in self._tokens:
            if hmac.compare_digest(supplied, expected.encode("utf-8", "surrogatepass")):
                matched = expected
        if matched is None:
            return None
        return AccessToken(
            token=matched,
            client_id=self._client_id,
            scopes=list(self._scopes),
            resource=self._resource,
        )


def _parse_extra_host_entry(raw_entry: str) -> tuple[str, int | None]:
    """Parse and strictly validate an ``extra_allowed_hosts`` entry into ``(formatted_host, port_or_None)``.

    Parses IPv6 literals via ``ipaddress`` BEFORE checking for ``:port``, and
    lowercases DNS hostnames and IPv6 hex digits.
    """
    entry = _check_raw_host_chars(raw_entry, field="extra_allowed_hosts entry")
    if entry.startswith("["):
        close_idx = entry.find("]")
        if close_idx <= 1:
            raise ValueError(f"Malformed bracketed IPv6 entry: {raw_entry!r}")
        inner = entry[1:close_idx]
        try:
            addr = ipaddress.IPv6Address(inner)
        except ValueError as exc:
            raise ValueError(f"Invalid IPv6 address in extra_allowed_hosts: {raw_entry!r}") from exc
        fmt = f"[{str(addr).lower()}]"
        rest = entry[close_idx + 1 :]
        if not rest:
            return fmt, None
        if rest.startswith(":"):
            return fmt, _parse_port_str(rest[1:], raw_entry=raw_entry)
        raise ValueError(f"Unexpected trailing characters after IPv6 address: {raw_entry!r}")

    # Parse bare IPv4 / IPv6 BEFORE inspecting ':' for host:port!
    try:
        addr_ip = ipaddress.ip_address(entry)
    except ValueError:
        pass
    else:
        return format_host_for_url(str(addr_ip).lower()), None

    if ":" in entry:
        if entry.count(":") != 1:
            raise ValueError(f"Invalid host/port or malformed IPv6 entry: {raw_entry!r}")
        host_part, port_str = entry.split(":", 1)
        clean_h = _normalize_host(host_part)
        port_num = _parse_port_str(port_str, raw_entry=raw_entry)
        return format_host_for_url(clean_h), port_num

    clean_h = _normalize_host(entry)
    return format_host_for_url(clean_h), None


def build_transport_security(
    host: str,
    port: int,
    *,
    extra_allowed_hosts: list[str] | None = None,
) -> TransportSecuritySettings:
    """Build strict DNS-rebinding ``TransportSecuritySettings`` for Streamable HTTP."""
    clean_host = _normalize_host(host)
    clean_port = _validate_port(port)
    fmt_host = format_host_for_url(clean_host)

    allowed_hosts: list[str] = []
    seen_hosts: set[str] = set()

    def _add_host(entry: str) -> None:
        lower = entry.lower()
        if lower and lower not in seen_hosts:
            seen_hosts.add(lower)
            allowed_hosts.append(lower)

    def _add_host_with_port(base: str, target_port: int) -> None:
        norm_base = base.lower()
        _add_host(f"{norm_base}:{target_port}")
        if target_port in (80, 443):
            _add_host(norm_base)

    for loopback in ("127.0.0.1", "localhost", "[::1]"):
        _add_host_with_port(loopback, clean_port)
    if fmt_host not in {"127.0.0.1", "localhost", "[::1]"}:
        _add_host_with_port(fmt_host, clean_port)

    extras: list[str] = []
    if extra_allowed_hosts is not None:
        for item in extra_allowed_hosts:
            if not isinstance(item, str):
                raise ValueError(f"extra_allowed_hosts entries must be strings, got {type(item).__name__}")
            extras.append(item)
    env_raw = os.environ.get(ALLOWED_HOSTS_ENV)
    if env_raw is not None:
        if any(ord(ch) <= 0x1F or ord(ch) == 0x7F for ch in env_raw):
            raise ValueError(f"{ALLOWED_HOSTS_ENV} contains forbidden control characters")
        for part in env_raw.split(","):
            trimmed = part.strip(" ")
            if trimmed:
                extras.append(trimmed)

    for raw_extra in extras:
        extra_host, extra_port = _parse_extra_host_entry(raw_extra)
        _add_host_with_port(extra_host, extra_port if extra_port is not None else clean_port)

    allowed_origins: list[str] = []
    seen_origins: set[str] = set()
    for h in allowed_hosts:
        for scheme in ("http", "https"):
            origin = f"{scheme}://{h}"
            if origin not in seen_origins:
                seen_origins.add(origin)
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
        if env_raw is not None:
            if not env_raw.strip():
                raise ValueError(
                    f"{HTTP_TOKEN_ENV} is set to an empty or whitespace value; "
                    f"provide a valid token (minimum {DEFAULT_MIN_TOKEN_LENGTH} chars) "
                    f"or unset {HTTP_TOKEN_ENV}"
                )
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

    host_authority = f"{fmt_host}:{clean_port}"
    issuer_url = f"http://{host_authority}"
    resource_server_url = f"{issuer_url}/mcp"

    verifier: StaticBearerTokenVerifier | None = None
    auth_settings: AuthSettings | None = None
    token_sha256_prefix: str | None = None
    if resolved_token is not None:
        token_sha256_prefix = token_fingerprint(resolved_token)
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
        "token_sha256_prefix": token_sha256_prefix,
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
    "format_host_for_url",
    "resolve_http_auth",
    "token_fingerprint",
    "write_ephemeral_token_file",
]
