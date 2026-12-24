"""Tests for the filesystem security sandbox (`path_guard.py`)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path, PureWindowsPath

import pytest

from fl_studio_mcp import path_guard


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    monkeypatch.delenv(path_guard.ALLOW_SETUP_WRITE_ENV, raising=False)


# ---------------------------------------------------------------------------
# allowed_roots()
# ---------------------------------------------------------------------------


def test_allowed_roots_unset_and_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    assert path_guard.allowed_roots() == []
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, "")
    assert path_guard.allowed_roots() == []
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, f"  {os.pathsep}  {os.pathsep}")
    assert path_guard.allowed_roots() == []


def test_allowed_roots_parses_multiple_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    d1 = tmp_path / "projects"
    d2 = tmp_path / "renders"
    d1.mkdir()
    d2.mkdir()
    raw = os.pathsep.join([str(d1), str(d2), str(d1 / "."), ""])
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, raw)
    roots = path_guard.allowed_roots()
    assert roots == [d1.resolve(), d2.resolve()]


def test_allowed_roots_rejects_control_chars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, "bad\npath")
    with pytest.raises(ValueError, match="control characters"):
        path_guard.allowed_roots()


# ---------------------------------------------------------------------------
# Input validation & allow_missing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("song\x00.flp", "NUL"),
        ("song\n.flp", "control"),
        ("song\r.flp", "control"),
        ("song\t.flp", "control"),
        ("song\x1f.flp", "control"),
        (None, "string or Path"),
        (123, "string or Path"),
    ],
)
def test_guard_path_rejects_malformed_inputs(bad: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        path_guard.guard_path(bad)  # type: ignore[arg-type]


def test_guard_path_validates_mode_and_allow_missing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Invalid guard mode"):
        path_guard.guard_path(tmp_path / "a.flp", mode="execute")  # type: ignore[arg-type]

    missing = tmp_path / "does_not_exist.flp"
    assert path_guard.guard_path(missing, mode="write", allow_missing=True) == missing.resolve()
    with pytest.raises(ValueError, match="not found"):
        path_guard.guard_path(missing, mode="read", allow_missing=False)

    existing = tmp_path / "real.flp"
    existing.write_bytes(b"FLhd")
    assert path_guard.guard_path(existing, mode="read", allow_missing=False) == existing.resolve()


# ---------------------------------------------------------------------------
# Normal user paths vs sensitive credential/system directories
# ---------------------------------------------------------------------------


def test_normal_project_and_temp_paths_are_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    for sub in ("Documents/Image-Line/Projects", "Desktop", "Music", "AppData/Local/Temp"):
        (fake_home / sub).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    for candidate in (
        tmp_path / "beat.flp",
        fake_home / "Documents" / "Image-Line" / "Projects" / "track.flp",
        fake_home / "Desktop" / "bounce.wav",
        fake_home / "Music" / "stems" / "drums.wav",
        fake_home / "AppData" / "Local" / "Temp" / "preview.wav",
        "~/Music/new_song.flp",
    ):
        resolved = path_guard.guard_path(candidate, mode="write", purpose="project")
        assert resolved.is_absolute()
        assert path_guard.is_sensitive_path(resolved) is None


@pytest.mark.parametrize(
    "rel_path",
    [
        ".ssh/id_rsa",
        ".aws/credentials",
        ".gnupg/secring.gpg",
        ".kube/config",
        ".config/gh/hosts.yml",
        ".config/gcloud/credentials.db",
        ".npmrc",
        ".netrc",
    ],
)
def test_sensitive_home_credentials_are_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rel_path: str,
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    target = fake_home / rel_path
    reason = path_guard.is_sensitive_path(target)
    assert reason is not None
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(target, mode="read", purpose="sample")
    # Also blocked via `~/` expansion.
    with pytest.raises(ValueError, match="sensitive"):
        path_guard.guard_path(f"~/{rel_path}", mode="write")


def test_windows_system_and_device_paths_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    fake_win = tmp_path / "Windows"
    monkeypatch.setenv("SystemRoot", str(fake_win))
    monkeypatch.setenv("WINDIR", str(fake_win))

    for target in (
        fake_win / "System32" / "cmd.exe",
        fake_win / "SysWOW64" / "kernel32.dll",
        fake_win / "WinSxS" / "manifest.xml",
    ):
        assert path_guard.is_sensitive_path(target) is not None
        with pytest.raises(ValueError, match="sensitive"):
            path_guard.guard_path(target, mode="write")

    # Windows verbatim prefix (`\\?\C:\...`) cannot bypass System32 protection.
    if os.name == "nt":
        verbatim = "\\\\?\\" + str(fake_win / "System32" / "drivers" / "etc" / "hosts")
        assert path_guard.is_sensitive_path(Path(verbatim)) is not None
        with pytest.raises(ValueError, match="sensitive"):
            path_guard.guard_path(verbatim, mode="read")

        # Raw device namespaces are blocked without crashing Path.resolve().
        for dev in (r"\\.\PhysicalDrive0", r"\\?\GLOBALROOT\Device\HarddiskVolume1"):
            assert path_guard.is_sensitive_path(Path(dev)) == "Windows device namespace"
            with pytest.raises(ValueError, match="Windows device namespace"):
                path_guard.guard_path(dev, mode="read")


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_posix_system_paths_blocked_and_tmp_allowed(
    monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    for blocked in ("/etc/passwd", "/private/etc/hosts", "/System/Library/CoreServices", "/usr/bin/env", "/sbin/init"):
        assert path_guard.is_sensitive_path(Path(blocked)) is not None
        with pytest.raises(ValueError, match="sensitive"):
            path_guard.guard_path(blocked, mode="read")

    for safe in ("/tmp/render.wav", "/var/folders/ab/cd/T/pytest/song.flp"):
        assert path_guard.is_sensitive_path(Path(safe)) is None
        assert path_guard.guard_path(safe, mode="write").is_absolute()


# ---------------------------------------------------------------------------
# FLMCP_ALLOWED_DIRS allowlist & explicit sensitive opt-in
# ---------------------------------------------------------------------------


def test_allowed_dirs_enforces_containment_and_blocks_prefix_and_traversal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    allowed = tmp_path / "studio"
    sibling = tmp_path / "studio_evil"
    outside = tmp_path / "outside"
    for d in (allowed, sibling, outside):
        d.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # Inside allowed root (existing and missing nested write target).
    ok_path = path_guard.guard_path(allowed / "beats" / "new_track.flp", mode="write")
    assert ok_path == (allowed / "beats" / "new_track.flp").resolve()

    # Sibling prefix collision must NOT match.
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(sibling / "secret.flp", mode="read")

    # Parent traversal (`..`) must NOT escape.
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(allowed / ".." / "outside" / "leak.wav", mode="write")


def test_allowed_dirs_case_insensitivity_on_windows_and_macos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    allowed = tmp_path / "MyProjects"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    if sys.platform in ("win32", "darwin"):
        alt_case = str(allowed).lower() + os.sep + "Song.flp"
        res = path_guard.guard_path(alt_case, mode="write")
        assert res.name.lower() == "song.flp"
    else:
        monkeypatch.setattr(sys, "platform", "darwin")
        alt_case = str(allowed).upper() + "/Song.flp"
        res = path_guard.guard_path(alt_case, mode="write")
        assert res.name == "Song.flp"


def test_broad_allowed_dir_still_protects_credentials_while_explicit_opt_in_allows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / ".ssh").mkdir(parents=True)
    (fake_home / ".aws").mkdir(parents=True)
    (fake_home / "Music").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))

    # Setting FLMCP_ALLOWED_DIRS=$HOME allows ~/Music, but MUST still block ~/.ssh!
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(fake_home))
    assert path_guard.guard_path(fake_home / "Music" / "beat.flp") == (fake_home / "Music" / "beat.flp").resolve()
    with pytest.raises(ValueError, match="SSH"):
        path_guard.guard_path(fake_home / ".ssh" / "id_rsa")

    # Explicitly naming ~/.ssh in FLMCP_ALLOWED_DIRS opts into ~/.ssh only (not ~/.aws).
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(fake_home / ".ssh"))
    assert path_guard.is_sensitive_path(fake_home / ".ssh" / "config") is None
    assert path_guard.guard_path(fake_home / ".ssh" / "config") == (fake_home / ".ssh" / "config").resolve()
    assert path_guard.is_sensitive_path(fake_home / ".aws" / "credentials") is not None


# ---------------------------------------------------------------------------
# Symlink escape detection (existing and non-existent write targets)
# ---------------------------------------------------------------------------


def test_symlink_escape_is_blocked_for_existing_and_nonexistent_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    for d in (allowed, outside, ssh_dir):
        d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    def _make_dir_link(src: Path, dst: Path) -> bool:
        try:
            os.symlink(dst, src, target_is_directory=True)
            return True
        except OSError:
            if sys.platform == "win32":
                proc = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(src), str(dst)],
                    capture_output=True,
                    text=True,
                )
                return proc.returncode == 0
            return False

    link_out = allowed / "escape_dir"
    link_ssh = allowed / "ssh_link"
    if not (_make_dir_link(link_out, outside) and _make_dir_link(link_ssh, ssh_dir)):
        pytest.skip("OS user does not have symlink or junction creation privileges")

    # Existing file behind symlink.
    (outside / "secret.wav").write_bytes(b"data")
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(link_out / "secret.wav", mode="read")

    # Non-existent nested file written through a symlinked parent directory.
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(link_out / "nested" / "new_output.wav", mode="write")

    # Symlink into ~/.ssh blocked even when FLMCP_ALLOWED_DIRS is unset.
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    with pytest.raises(ValueError, match="SSH"):
        path_guard.guard_path(link_ssh / "authorized_keys", mode="write")


def test_symlink_resolution_logic_via_resolve_mock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Always exercises symlink escape handling even on Windows accounts without symlink privilege."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    for d in (allowed, outside, ssh_dir):
        d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    real_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "out_target.wav" and self.parent.name == "link_out":
            return real_resolve(outside / "out_target.wav", strict=False)
        if self.name == "id_rsa" and self.parent.name == "link_ssh":
            return real_resolve(ssh_dir / "id_rsa", strict=False)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(allowed / "link_out" / "out_target.wav", mode="write")
    with pytest.raises(ValueError, match="SSH"):
        path_guard.guard_path(allowed / "link_ssh" / "id_rsa", mode="read")


# ---------------------------------------------------------------------------
# Setup write policy
# ---------------------------------------------------------------------------


def test_setup_write_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    assert path_guard.setup_write_allowed() is True
    path_guard.require_setup_write_allowed("install_bridge")

    for truthy in ("1", "true", "YES", "on", "  "):
        monkeypatch.setenv(path_guard.ALLOW_SETUP_WRITE_ENV, truthy)
        assert path_guard.setup_write_allowed() is True
        path_guard.require_setup_write_allowed("fix")

    for falsy in ("0", "false", "FALSE", "no", "off", " False "):
        monkeypatch.setenv(path_guard.ALLOW_SETUP_WRITE_ENV, falsy)
        assert path_guard.setup_write_allowed() is False
        with pytest.raises(ValueError, match="install_bridge"):
            path_guard.require_setup_write_allowed("install_bridge")


# ---------------------------------------------------------------------------
# Windows normalization hardening (R1-C2 / R2-C2b)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dev_path",
    [
        r"\\.\C:",
        r"\\.\C:\Windows\System32\cmd.exe",
        r"\\.\C:Windows\System32\cmd.exe",
        "//./C:/Windows/System32/cmd.exe",
        "//./C:",
        r"\\.\PhysicalDrive0",
        r"\\.",
        r"\\?\C:",
        r"\\?\C:Windows\System32\cmd.exe",
        "//?/C:",
        r"\\?\GLOBALROOT\Device\HarddiskVolume1",
        r"\\?",
    ],
)
def test_windows_device_namespace_and_bare_verbatim_drive_unconditionally_rejected(
    monkeypatch: pytest.MonkeyPatch, dev_path: str,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    assert path_guard.is_sensitive_path(dev_path) == "Windows device namespace"
    # Python <3.12 pathlib collapses bare r"\\." / r"\\?" before our code sees them.
    if sys.version_info >= (3, 12):
        dev_obj = Path(dev_path) if os.name == "nt" else PureWindowsPath(dev_path)
        assert path_guard.is_sensitive_path(dev_obj) == "Windows device namespace"
    with pytest.raises(ValueError, match="Windows device namespace"):
        path_guard.guard_path(dev_path, mode="read")
    with pytest.raises(ValueError, match="Windows device namespace"):
        path_guard.guard_path(dev_path, mode="write")
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, dev_path)
    with pytest.raises(ValueError, match="Windows device namespace"):
        path_guard.allowed_roots()


def test_windows_valid_verbatim_drive_still_resolves_and_checks_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    if os.name != "nt":
        pytest.skip("Real Windows drive path check")
    ok_file = tmp_path / "beat.flp"
    verbatim_ok = "\\\\?\\" + str(ok_file)
    assert path_guard.guard_path(verbatim_ok, mode="write") == ok_file.resolve()

    fake_win = tmp_path / "Windows"
    monkeypatch.setenv("SystemRoot", str(fake_win))
    verbatim_sys = "\\\\?\\" + str(fake_win / "System32" / "cmd.exe")
    with pytest.raises(ValueError, match="sensitive"):
        path_guard.guard_path(verbatim_sys, mode="read")


@pytest.mark.parametrize(
    "unc_path",
    [
        r"\\localhost\C$\Windows\System32\cmd.exe",
        "//localhost/C$/Windows/System32/cmd.exe",
        r"\\?\UNC\localhost\C$\Windows\System32\cmd.exe",
        r"\\127.0.0.1\ADMIN$\System32\cmd.exe",
        r"\\127.0.0.1\ADMIN$\win.ini",
        r"\\::1\C$\Windows\System32\cmd.exe",
        r"\\192.0.2.1\share\x.wav",
        "//192.0.2.1/share/x.wav",
        r"\\?\UNC\192.0.2.1\share\x.wav",
        r"\\TESTBOX\C$\Windows\System32\cmd.exe",
        r"\\onlyserver",
    ],
)
def test_windows_unc_blocked_by_default_without_network_resolve(
    monkeypatch: pytest.MonkeyPatch, unc_path: str,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("COMPUTERNAME", "TESTBOX")

    resolve_calls: list[str] = []
    real_resolve = Path.resolve

    def spy_resolve(self: Path, strict: bool = False) -> Path:
        text = str(self)
        if text.startswith("\\\\") or text.startswith("//"):
            resolve_calls.append(text)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", spy_resolve)

    assert path_guard.is_sensitive_path(unc_path) is not None
    # Python 3.10 WindowsPath collapses share-less `\\onlyserver` to `\onlyserver` at construction time.
    if str(Path(unc_path)).startswith(("\\\\", "//")):
        assert path_guard.is_sensitive_path(Path(unc_path)) is not None
    with pytest.raises(ValueError, match="Refusing"):
        path_guard.guard_path(unc_path, mode="read")
    # Must reject un-allowlisted UNC paths without touching SMB via Path.resolve().
    assert resolve_calls == []


def test_windows_unc_with_allowed_dirs_enforces_unc_root_and_admin_share_sensitivity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("COMPUTERNAME", "MYSTUDIO")

    if os.name == "nt":
        drive = tmp_path.drive.rstrip(":")
        rel_after_drive = str(tmp_path)[len(tmp_path.drive):].lstrip("\\/")
        fake_home = tmp_path / "home"
        fake_win = tmp_path / "Windows"
    else:
        drive = "C"
        rel_after_drive = r"Users\tester\Studio"
        fake_home = Path(r"C:\Users\tester")
        fake_win = Path(r"C:\Windows")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("SystemRoot", str(fake_win))
    monkeypatch.setenv("WINDIR", str(fake_win))

    # 1. Local allowlist does NOT unlock UNC paths (even loopback admin share).
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(tmp_path))
    with pytest.raises(ValueError, match="Refusing"):
        path_guard.guard_path(rf"\\localhost\{drive}$\{rel_after_drive}\song.flp", mode="read")
    with pytest.raises(ValueError, match="Refusing"):
        path_guard.guard_path(r"\\192.0.2.1\share\song.flp", mode="read")

    # 2. Broad loopback admin share allowlist allows normal files inside it,
    #    but STILL blocks sensitive directories/files mapped from <drive>$ and ADMIN$!
    orig_resolve = Path.resolve

    for host in ("localhost", "127.0.0.1", "::1", "MYSTUDIO"):
        monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, rf"\\{host}\{drive}$")
        if os.name == "nt":
            rel_ssh = str(fake_home / ".ssh" / "id_rsa")[len(tmp_path.drive):].lstrip("\\/")
            rel_sys = str(fake_win / "System32" / "cmd.exe")[len(tmp_path.drive):].lstrip("\\/")
            rel_ok = str(tmp_path / "Music" / "beat.flp")[len(tmp_path.drive):].lstrip("\\/")
        else:
            rel_ssh = r"Users\tester\.ssh\id_rsa"
            rel_sys = r"Windows\System32\cmd.exe"
            rel_ok = r"Users\tester\Music\beat.flp"

        # Avoid network calls on ::1 / fake COMPUTERNAME when running on Windows by mocking resolve for UNC only.
        if os.name == "nt" and host in ("::1", "MYSTUDIO"):
            import ntpath

            def _fake_unc_resolve(self: Path, strict: bool = False) -> Path:
                s = str(self)
                if s.startswith("\\\\") or s.startswith("//"):
                    return Path(ntpath.normpath(s.replace("/", "\\")))
                return orig_resolve(self, strict=strict)

            monkeypatch.setattr(Path, "resolve", _fake_unc_resolve)
        else:
            monkeypatch.setattr(Path, "resolve", orig_resolve)

        with pytest.raises(ValueError, match="SSH"):
            path_guard.guard_path(rf"\\{host}\{drive}$\{rel_ssh}", mode="read")
        with pytest.raises(ValueError, match="System32"):
            path_guard.guard_path(rf"\\{host}\{drive}$\{rel_sys}", mode="read")
        ok = path_guard.guard_path(rf"\\{host}\{drive}$\{rel_ok}", mode="write")
        assert PureWindowsPath(str(ok)).name == "beat.flp"
        # Different host/share still blocked.
        with pytest.raises(ValueError, match="Refusing"):
            path_guard.guard_path(r"\\192.0.2.1\share\x.wav", mode="read")

    monkeypatch.setattr(Path, "resolve", orig_resolve)

    # 3. ADMIN$ maps to SystemRoot and still blocks System32 unless explicitly allowlisted.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, r"\\localhost\ADMIN$")
    with pytest.raises(ValueError, match="System32"):
        path_guard.guard_path(r"\\localhost\ADMIN$\System32\cmd.exe", mode="read")

    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, r"\\localhost\ADMIN$\System32")
    allowed_sys = path_guard.guard_path(r"\\localhost\ADMIN$\System32\drivers\etc\hosts", mode="read")
    assert PureWindowsPath(str(allowed_sys)).name == "hosts"

    # 4. Explicit opt-in on a sensitive UNC directory unlocks ONLY that directory.
    if os.name == "nt":
        rel_ssh_dir = str(fake_home / ".ssh")[len(tmp_path.drive):].lstrip("\\/")
        rel_aws_file = str(fake_home / ".aws" / "credentials")[len(tmp_path.drive):].lstrip("\\/")
    else:
        rel_ssh_dir = r"Users\tester\.ssh"
        rel_aws_file = r"Users\tester\.aws\credentials"
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, rf"\\localhost\{drive}$\{rel_ssh_dir}")
    allowed_ssh = path_guard.guard_path(rf"\\localhost\{drive}$\{rel_ssh_dir}\config", mode="read")
    assert PureWindowsPath(str(allowed_ssh)).name == "config"
    with pytest.raises(ValueError, match="Refusing"):
        path_guard.guard_path(rf"\\localhost\{drive}$\{rel_aws_file}", mode="read")


@pytest.mark.parametrize(
    "ads_path",
    [
        "~/.netrc::$DATA",
        "~/.npmrc:evil.wav",
        "ok.wav:hidden",
        r"C:\Music\ok.wav:hidden",
        r"\\?\C:\Music\ok.wav::$DATA",
        r"\\localhost\C$\Music\ok.wav:secret",
        "C:rel.wav:stream",
        ":onlystream",
    ],
)
def test_windows_ntfs_alternate_data_streams_rejected(
    monkeypatch: pytest.MonkeyPatch, ads_path: str,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="alternate data stream"):
        path_guard.guard_path(ads_path, mode="read")
    with pytest.raises(ValueError, match="alternate data stream"):
        path_guard.is_sensitive_path(Path(ads_path))


def test_posix_colons_still_allowed_off_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    if os.name == "nt":
        pytest.skip("POSIX filename with colon")
    p = tmp_path / "take:1.wav"
    assert path_guard.guard_path(p, mode="write") == p.resolve()


@pytest.mark.parametrize(
    "trailing_path",
    [
        "~/.netrc.",
        "~/.netrc ",
        "~/.ssh./authorized_keys",
        "~/.ssh /id_rsa",
        r"C:\Users\me\Music\beat.flp.",
        r"C:\Users\me\Music\beat.flp ",
        r"C:\Users\me\sub.\beat.flp",
        r"C:\Users\me\sub \beat.flp",
        r"C:\Users\me\...\beat.flp",
        r"\\?\C:\Users\me\.netrc.",
    ],
)
def test_windows_trailing_dots_and_spaces_rejected_and_normalized_in_path_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, trailing_path: str,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(ValueError, match="dot or space"):
        path_guard.guard_path(trailing_path, mode="read")
    with pytest.raises(ValueError, match="dot or space"):
        path_guard.is_sensitive_path(Path(trailing_path))

    # '.' and '..' components remain valid.
    dot_ok = tmp_path / "." / "sub" / ".." / "beat.flp"
    assert path_guard.guard_path(dot_ok, mode="write") == (tmp_path / "beat.flp").resolve()

    # Defense-in-depth: _path_key strips trailing dots and spaces per segment.
    base = tmp_path / ".ssh" / "authorized_keys"
    assert path_guard._path_key(tmp_path / ".ssh." / "authorized_keys") == path_guard._path_key(base)
    assert path_guard._path_key(tmp_path / ".ssh " / "authorized_keys.") == path_guard._path_key(base)
    assert path_guard._path_key(tmp_path / ".netrc.") == path_guard._path_key(tmp_path / ".netrc")
    assert path_guard._path_key(tmp_path / ".netrc ") == path_guard._path_key(tmp_path / ".netrc")


def test_symlink_inside_sensitive_dir_pointing_outside_still_blocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Symlinks located inside a sensitive dir (e.g. Ubuntu /usr/bin/env -> /usr/lib/...) stay blocked."""
    fake_home = tmp_path / "home"
    ssh_dir = fake_home / ".ssh"
    ssh_dir.mkdir(parents=True)
    outside = tmp_path / "outside_target.txt"
    outside.write_text("target", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    # Simulate a symlink inside ~/.ssh resolving to `outside` (works even without OS symlink privileges).
    link_path = ssh_dir / "config_link"
    real_resolve = path_guard._resolve_path

    def fake_resolve(raw: str | os.PathLike[str], *, purpose: str = "file") -> Path:
        if os.fspath(raw) == str(link_path):
            return outside.resolve()
        return real_resolve(raw, purpose=purpose)

    monkeypatch.setattr(path_guard, "_resolve_path", fake_resolve)
    assert path_guard.is_sensitive_path(link_path) == "SSH credentials (~/.ssh)"
    with pytest.raises(ValueError, match="SSH credentials"):
        path_guard.guard_path(link_path, mode="read")


def test_usr_merged_symlinked_sensitive_dir_still_blocks_external_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Simulates Ubuntu usr-merge: /sbin -> /usr/sbin and /sbin/init -> /usr/lib/systemd/systemd."""
    monkeypatch.setattr(sys, "platform", "linux")
    fake_sbin = Path("/sbin")
    fake_usr_sbin = tmp_path / "usr_sbin"
    fake_systemd = tmp_path / "systemd"
    fake_usr_sbin.mkdir()
    fake_systemd.write_text("elf", encoding="utf-8")

    real_resolve = path_guard._resolve_path

    def fake_resolve(raw: str | os.PathLike[str], *, purpose: str = "file") -> Path:
        norm = str(raw).replace("\\", "/")
        if norm.endswith("/sbin") or norm == "/sbin":
            return fake_usr_sbin.resolve()
        if norm.endswith("/sbin/init"):
            return fake_systemd.resolve()
        return real_resolve(raw, purpose=purpose)

    monkeypatch.setattr(path_guard, "_resolve_path", fake_resolve)
    assert path_guard.is_sensitive_path(fake_sbin / "init") is not None
    with pytest.raises(ValueError, match="Refusing"):
        path_guard.guard_path(fake_sbin / "init", mode="read")


# ---------------------------------------------------------------------------
# Rule cache: fast, and never stale
# ---------------------------------------------------------------------------


@pytest.fixture
def cached_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A fake home whose rules are cached when the temp folder allows it."""
    home = tmp_path.resolve() / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(path_guard, "_rules_cache", None)
    if path_guard._rule_inputs() is None:
        pytest.skip("this machine's paths are not cacheable (8.3 short names)")
    return home


def _link_dir(src: Path, dst: Path) -> None:
    try:
        os.symlink(dst, src, target_is_directory=True)
    except OSError:
        made = sys.platform == "win32" and subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(src), str(dst)], capture_output=True).returncode == 0
        if not made:
            pytest.skip("OS user does not have symlink or junction creation privileges")


def _count_resolutions(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    real = path_guard._sensitive_rules

    def counting(watch: list[Path] | None = None) -> list[tuple[Path, str, bool]]:
        calls[0] += 1
        return real(watch)

    monkeypatch.setattr(path_guard, "_sensitive_rules", counting)
    return calls


def test_rules_are_resolved_once_for_repeated_guards(
    monkeypatch: pytest.MonkeyPatch, cached_home: Path, tmp_path: Path,
) -> None:
    calls = _count_resolutions(monkeypatch)
    path_guard.guard_path(tmp_path / "a.wav")
    first = calls[0]
    for i in range(20):
        path_guard.guard_path(tmp_path / f"b{i}.wav", mode="write")
    assert calls[0] == first
    fresh = [(p, cat, is_dir) for p, cat, is_dir, _key in path_guard._active_rules()]
    assert fresh == path_guard._sensitive_rules()


def test_cached_rules_follow_a_directory_that_becomes_a_link_and_moves(cached_home: Path, tmp_path: Path) -> None:
    vault_a, vault_b = tmp_path / "vault_a", tmp_path / "vault_b"
    vault_a.mkdir()
    vault_b.mkdir()
    ssh = cached_home / ".ssh"
    assert path_guard.is_sensitive_path(vault_a / "id_rsa") is None  # caches the rules

    _link_dir(ssh, vault_a)
    assert "SSH" in str(path_guard.is_sensitive_path(vault_a / "id_rsa"))
    assert path_guard.is_sensitive_path(vault_b / "id_rsa") is None

    if ssh.is_symlink():
        ssh.unlink()
    else:
        os.rmdir(ssh)  # removes the junction, not what it points to
    _link_dir(ssh, vault_b)
    assert "SSH" in str(path_guard.is_sensitive_path(vault_b / "id_rsa"))
    assert path_guard.is_sensitive_path(vault_a / "id_rsa") is None
    assert "SSH" in str(path_guard.is_sensitive_path(ssh / "id_rsa"))


def test_cached_rules_follow_a_linked_parent_directory(cached_home: Path, tmp_path: Path) -> None:
    real_config = tmp_path / "dotfiles"
    (real_config / "gh").mkdir(parents=True)
    assert path_guard.is_sensitive_path(real_config / "gh" / "hosts.yml") is None
    _link_dir(cached_home / ".config", real_config)
    assert "GitHub" in str(path_guard.is_sensitive_path(real_config / "gh" / "hosts.yml"))


def test_cached_rules_follow_the_environment(
    monkeypatch: pytest.MonkeyPatch, cached_home: Path, tmp_path: Path,
) -> None:
    other = tmp_path.resolve() / "other_home"
    other.mkdir()
    assert path_guard.is_sensitive_path(other / ".aws" / "credentials") is None
    monkeypatch.setenv("HOME", str(other))
    monkeypatch.setenv("USERPROFILE", str(other))
    assert "AWS" in str(path_guard.is_sensitive_path(other / ".aws" / "credentials"))
    assert path_guard.is_sensitive_path(cached_home / ".aws" / "credentials") is None


def test_rules_that_depend_on_more_than_links_are_not_cached(
    monkeypatch: pytest.MonkeyPatch, cached_home: Path,
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("relative_home")))
    assert path_guard._rule_inputs() is None
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path(r"C:\Users\LONGNA~1")))
        assert path_guard._rule_inputs() is None
    assert path_guard._active_rules()
    assert path_guard._rules_cache is None
