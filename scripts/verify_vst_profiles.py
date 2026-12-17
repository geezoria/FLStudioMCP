"""Verify and optionally learn live VST/stock plugin semantic mappings against FL Studio.

Connects to a running FL Studio instance via `BridgeClient`, scans all loaded Channel Rack
generators and Mixer FX plugins, runs `plugin_semantics.map_plugin_parameters(...)` on each,
and reports `plugin_name`, `profile_matched`, `profile_verification`, mapped control coverage,
and filtered noise count.

Examples:
    python scripts/verify_vst_profiles.py
    python scripts/verify_vst_profiles.py --learn
    python scripts/verify_vst_profiles.py --json
    python scripts/verify_vst_profiles.py --learn --json report.json

Exit status:
    0 on success
    2 when FL Studio is unreachable
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fl_studio_mcp import plugin_semantics  # noqa: E402
from fl_studio_mcp.bridge_client import BridgeClient  # noqa: E402
from fl_studio_mcp.protocol import RPCError  # noqa: E402
from fl_studio_mcp.tools.plugins import _fetch_live_plugin_params  # noqa: E402

log = logging.getLogger(__name__)


class FLUnreachableError(RuntimeError):
    """Raised when FL Studio's bridge cannot be reached."""


def _is_valid_plugin(client: Any, *, location: str, index: int, slot: int) -> bool:
    try:
        resp = client.call("plugins.isValid", index=index, slot=slot, location=location)
    except (RPCError, ValueError, RuntimeError):
        log.debug("plugins.isValid failed at %s index=%s slot=%s", location, index, slot, exc_info=True)
        return False
    return bool(isinstance(resp, dict) and resp.get("valid"))


def _inspect_one_plugin(
    client: Any,
    *,
    location: str,
    index: int,
    slot: int,
    target_name: str,
    learn: bool,
    base_dir: Path | None,
) -> dict[str, Any] | None:
    try:
        live_name, raw_params = _fetch_live_plugin_params(
            client,
            location="channel" if location == "channel" else "mixer",
            index=index,
            slot=slot,
        )
    except (RPCError, ValueError):
        log.debug("Skipping unreadable plugin at %s index=%s slot=%s", location, index, slot, exc_info=True)
        return None

    mapped = plugin_semantics.map_plugin_parameters(live_name, raw_params, base_dir=base_dir)
    profile_learned = False
    if learn and mapped["controls"]:
        saved = plugin_semantics.save_learned_profile(
            live_name,
            mapped,
            param_count=len(raw_params),
            base_dir=base_dir,
        )
        profile_learned = bool(saved.get("persisted"))
        if profile_learned:
            mapped = {
                **mapped,
                "profile": saved["canonical_name"],
                "profile_matched": True,
                "profile_verification": "verified_live",
            }

    mapped_count = len(mapped["controls"])
    useful_total = mapped_count + int(mapped["unmapped_useful_count"])
    coverage = round(mapped_count / useful_total, 4) if useful_total > 0 else 0.0
    return {
        "location": location,
        "channel": index if location == "channel" else None,
        "track": index if location == "mixer" else None,
        "slot": slot,
        "target_name": target_name,
        "plugin_name": live_name,
        "profile": mapped["profile"],
        "profile_matched": bool(mapped["profile_matched"]),
        "profile_verification": mapped["profile_verification"],
        "total_params": int(mapped["total_params"]),
        "filtered_noise_params": int(mapped["filtered_noise_params"]),
        "mapped_controls_count": mapped_count,
        "mapped_controls": sorted(mapped["controls"]),
        "unmapped_useful_count": int(mapped["unmapped_useful_count"]),
        "coverage_ratio": coverage,
        "profile_learned": profile_learned,
    }


def scan_live_plugins(
    client: Any,
    *,
    learn: bool = False,
    base_dir: Path | None = None,
    include_channels: bool = True,
    include_mixer: bool = True,
) -> dict[str, Any]:
    """Scan all loaded channel generators and mixer FX plugins on a running FL Studio instance."""
    try:
        ping = client.ping()
    except (RPCError, ConnectionError, TimeoutError, OSError) as exc:
        raise FLUnreachableError(f"FL Studio is unreachable: {exc}") from exc
    if not isinstance(ping, dict) or ping.get("ok") is False:
        raise FLUnreachableError(f"FL Studio ping failed: {ping!r}")

    rows: list[dict[str, Any]] = []

    if include_channels:
        ch_resp = client.call("channels.all")
        channels = ch_resp.get("channels") or [] if isinstance(ch_resp, dict) else []
        for ch in channels:
            if not isinstance(ch, dict) or "index" not in ch:
                continue
            ch_idx = int(ch["index"])
            if not _is_valid_plugin(client, location="channel", index=ch_idx, slot=-1):
                continue
            row = _inspect_one_plugin(
                client,
                location="channel",
                index=ch_idx,
                slot=-1,
                target_name=str(ch.get("name") or f"Channel {ch_idx}"),
                learn=learn,
                base_dir=base_dir,
            )
            if row is not None:
                rows.append(row)

    if include_mixer:
        mx_resp = client.call("mixer.allTracks", include_empty=True)
        tracks = mx_resp.get("tracks") or [] if isinstance(mx_resp, dict) else []
        for tr in tracks:
            if not isinstance(tr, dict) or "index" not in tr:
                continue
            tr_idx = int(tr["index"])
            tr_name = str(tr.get("name") or ("Master" if tr_idx == 0 else f"Insert {tr_idx}"))
            slot_resp = client.call("plugins.listMixerTrack", track=tr_idx)
            slots = slot_resp.get("slots") or [] if isinstance(slot_resp, dict) else []
            for sl in slots:
                if not isinstance(sl, dict) or not sl.get("valid"):
                    continue
                slot_idx = int(sl["slot"])
                row = _inspect_one_plugin(
                    client,
                    location="mixer",
                    index=tr_idx,
                    slot=slot_idx,
                    target_name=f"{tr_name} [slot {slot_idx}]",
                    learn=learn,
                    base_dir=base_dir,
                )
                if row is not None:
                    rows.append(row)

    by_verification = {
        "verified_live": sum(1 for r in rows if r["profile_verification"] == "verified_live"),
        "curated_unverified_vst": sum(1 for r in rows if r["profile_verification"] == "curated_unverified_vst"),
        "heuristic_fuzzy": sum(1 for r in rows if r["profile_verification"] == "heuristic_fuzzy"),
    }
    return {
        "ok": True,
        "fl_version": ping.get("fl_version"),
        "bridge_version": ping.get("bridge_version"),
        "learn": bool(learn),
        "plugin_count": len(rows),
        "learned_count": sum(1 for r in rows if r["profile_learned"]),
        "by_verification": by_verification,
        "plugins": rows,
    }


def _format_table(report: dict[str, Any]) -> str:
    plugins = report.get("plugins") or []
    lines = [
        f"FL Studio {report.get('fl_version') or '?'} (bridge {report.get('bridge_version') or '?'}) — "
        f"{report['plugin_count']} plugin(s) scanned"
        + (f", {report['learned_count']} profile(s) learned" if report.get("learn") else ""),
    ]
    if not plugins:
        lines.append("  (No loaded channel generators or mixer FX plugins found.)")
        return "\n".join(lines) + "\n"

    lines.append(
        f"{'Location':<14} {'Plugin':<26} {'Matched':<8} {'Verification':<24} {'Controls':<10} {'Noise':<7} {'Learned'}"
    )
    lines.append("-" * 102)
    for row in plugins:
        loc = f"ch:{row['channel']}" if row["location"] == "channel" else f"mx:{row['track']}/s{row['slot']}"
        useful = row["mapped_controls_count"] + row["unmapped_useful_count"]
        cov = f"{row['mapped_controls_count']}/{useful}"
        matched = "yes" if row["profile_matched"] else "no"
        learned = "yes" if row["profile_learned"] else "-"
        lines.append(
            f"{loc:<14} {str(row['plugin_name'])[:25]:<26} {matched:<8} "
            f"{row['profile_verification']:<24} {cov:<10} {row['filtered_noise_params']:<7} {learned}"
        )
    bv = report["by_verification"]
    lines.append(
        f"\nSummary: verified_live={bv['verified_live']}, "
        f"curated_unverified_vst={bv['curated_unverified_vst']}, "
        f"heuristic_fuzzy={bv['heuristic_fuzzy']}"
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--learn",
        action="store_true",
        help="Persist live-verified plugin mappings to the local learned VST profile cache.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit the verification report as JSON to stdout, or write it to PATH if provided.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Bridge client timeout in seconds (default 5.0).",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="Optional state directory override for reading/writing learned profiles.",
    )
    parser.add_argument(
        "--channels-only",
        action="store_true",
        help="Only scan Channel Rack generators (skip Mixer FX slots).",
    )
    parser.add_argument(
        "--mixer-only",
        action="store_true",
        help="Only scan Mixer FX slots (skip Channel Rack generators).",
    )
    return parser


def main(argv: list[str] | None = None, *, client: Any = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")

    if args.channels_only and args.mixer_only:
        parser.error("Choose at most one of --channels-only or --mixer-only.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number of seconds.")

    owned_client = client is None
    active_client = BridgeClient(timeout=args.timeout) if owned_client else client
    try:
        report = scan_live_plugins(
            active_client,
            learn=args.learn,
            base_dir=args.state_dir,
            include_channels=not args.mixer_only,
            include_mixer=not args.channels_only,
        )
    except FLUnreachableError as exc:
        err_payload = {"ok": False, "error": str(exc)}
        if args.json == "-":
            sys.stdout.write(json.dumps(err_payload, indent=2) + "\n")
        elif args.json:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(err_payload, indent=2) + "\n", encoding="utf-8")
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    finally:
        if owned_client and hasattr(active_client, "close"):
            active_client.close()

    if args.json == "-":
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    elif args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(_format_table(report))
    else:
        sys.stdout.write(_format_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
