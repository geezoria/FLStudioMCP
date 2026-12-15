"""Rich media envelope, progress and elicitation helpers (``mcp_ux``) and their ``_meta`` hook."""

from __future__ import annotations

import array
import base64
import io
import json
import math
import threading
import wave
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client import Client
from mcp.server.elicitation import (
    AcceptedElicitation,
    CancelledElicitation,
    DeclinedElicitation,
)
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import (
    AudioContent,
    CallToolResult,
    ElicitResult,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fl_studio_mcp import mcp_ux
from fl_studio_mcp.tools._meta import ToolRegistrar, rich_media

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa7\x35\x81\x84"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _write_wav(
    path: Path, *, seconds: float, rate: int = 44100, channels: int = 2, sampwidth: int = 2,
    amplitude: float = 0.5,
) -> Path:
    n = int(seconds * rate)
    peak = (1 << (8 * sampwidth - 1)) - 1
    raw = bytearray()
    for i in range(n):
        v = int(amplitude * peak * math.sin(2 * math.pi * 440 * i / rate))
        for _ in range(channels):
            if sampwidth == 1:
                raw.append((v + 128) & 0xFF)
            else:
                raw += v.to_bytes(sampwidth, "little", signed=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(rate)
        wf.writeframes(bytes(raw))
    return path


def _read_wav(data: bytes) -> tuple[int, int, int, int, bytes]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        return (
            wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes(),
            wf.readframes(wf.getnframes()),
        )


# --------------------------------------------------------------------------- #
# make_media_entry
# --------------------------------------------------------------------------- #

def test_make_media_entry_describes_file(tmp_path: Path):
    png = tmp_path / "spectrum.png"
    png.write_bytes(PNG_BYTES)
    entry = mcp_ux.make_media_entry("image", png, label="Spectrum")
    assert entry["kind"] == "image"
    assert entry["path"] == str(png.resolve())
    assert entry["uri"].startswith("file:///")
    assert entry["mime_type"] == "image/png"
    assert entry["size_bytes"] == len(PNG_BYTES)
    assert entry["label"] == "Spectrum"
    json.dumps(entry)  # plain JSON

    wav = _write_wav(tmp_path / "a.wav", seconds=0.1)
    audio = mcp_ux.make_media_entry("audio", str(wav), max_bytes=1234, max_audio_sec=3)
    assert audio["mime_type"] == "audio/wav"
    assert audio["max_bytes"] == 1234 and audio["max_audio_sec"] == 3.0


def test_make_media_entry_rejects_bad_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        mcp_ux.make_media_entry("image", tmp_path / "missing.png")
    with pytest.raises(ValueError):
        mcp_ux.make_media_entry("video", tmp_path)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# encode_audio_clip_wav
# --------------------------------------------------------------------------- #

def test_small_wav_passes_through_unchanged(tmp_path: Path):
    wav = _write_wav(tmp_path / "short.wav", seconds=0.5, rate=44100, channels=2)
    data, mime = mcp_ux.encode_audio_clip_wav(wav)
    assert mime == "audio/wav"
    ch, width, rate, frames, _ = _read_wav(data)
    assert (ch, width, rate, frames) == (2, 2, 44100, 22050)


def test_long_wav_is_trimmed_mixed_and_downsampled(tmp_path: Path):
    wav = _write_wav(tmp_path / "long.wav", seconds=20, rate=44100, channels=2)
    res = mcp_ux.encode_audio_clip_wav(wav, max_sec=15.0)
    assert res is not None
    data, _ = res
    assert len(data) <= 750_000
    ch, width, rate, frames, raw = _read_wav(data)
    assert (ch, width, rate) == (1, 2, 22050)
    assert frames == 15 * 22050
    samples = array.array("h")
    samples.frombytes(raw)
    peak = max(abs(s) for s in samples[:2000])
    assert 0.4 * 32767 < peak <= 0.51 * 32767  # amplitude survives the mix/resample


@pytest.mark.parametrize("sampwidth", [1, 3, 4])
def test_other_pcm_widths_convert_to_int16(tmp_path: Path, sampwidth: int):
    wav = _write_wav(tmp_path / f"w{sampwidth}.wav", seconds=1.0, rate=8000, channels=1,
                     sampwidth=sampwidth)
    # Over the cap as-is, so it is converted to 16-bit mono and downsampled 8000 -> 2000 Hz.
    data, _ = mcp_ux.encode_audio_clip_wav(wav, max_bytes=5000, target_rate=2000)
    ch, width, rate, frames, raw = _read_wav(data)
    assert (ch, width, rate, frames) == (1, 2, 2000, 2000)
    samples = array.array("h")
    samples.frombytes(raw)
    peak = max(abs(s) for s in samples)
    assert 0.4 * 32767 < peak <= 0.51 * 32767


def test_non_wav_or_oversized_returns_none(tmp_path: Path):
    bogus = tmp_path / "x.wav"
    bogus.write_bytes(b"not a wav at all")
    assert mcp_ux.encode_audio_clip_wav(bogus) is None
    wav = _write_wav(tmp_path / "big.wav", seconds=2, rate=44100, channels=2)
    assert mcp_ux.encode_audio_clip_wav(wav, max_bytes=1000) is None


# --------------------------------------------------------------------------- #
# build_rich_call_result
# --------------------------------------------------------------------------- #

def test_build_rich_result_image_audio_and_missing(tmp_path: Path):
    png = tmp_path / "shot.png"
    png.write_bytes(PNG_BYTES)
    wav = _write_wav(tmp_path / "mix.wav", seconds=1.0, rate=22050, channels=1)
    gone = tmp_path / "gone.png"
    gone.write_bytes(PNG_BYTES)
    payload = {
        "ok": True,
        "lufs": -9.1,
        "_media": [
            mcp_ux.make_media_entry("image", png, label="Screenshot"),
            mcp_ux.make_media_entry("audio", wav, label="Mix"),
            mcp_ux.make_media_entry("image", gone),
        ],
    }
    gone.unlink()

    res = mcp_ux.build_rich_call_result(payload)
    assert isinstance(res, CallToolResult) and not res.is_error
    kinds = [type(b) for b in res.content]
    assert kinds == [TextContent, ImageContent, AudioContent, ResourceLink]

    sc = res.structured_content
    assert "_media" not in sc and sc["ok"] is True and sc["lufs"] == -9.1
    assert json.loads(res.content[0].text) == sc
    delivered = [a["delivered"] for a in sc["media_attachments"]]
    assert delivered == ["inline", "inline+link", "skipped"]
    assert "FileNotFoundError" in sc["media_attachments"][2]["warning"]

    image = res.content[1]
    assert image.mime_type == "image/png" and base64.b64decode(image.data) == PNG_BYTES
    audio = res.content[2]
    assert audio.mime_type == "audio/wav"
    assert _read_wav(base64.b64decode(audio.data))[3] == 22050
    link = res.content[3]
    assert link.uri == wav.resolve().as_uri() and link.name == "mix.wav" and link.title == "Mix"
    assert "_media" in payload  # caller's dict untouched


def test_build_rich_result_limits_and_options(tmp_path: Path):
    png = tmp_path / "big.png"
    png.write_bytes(PNG_BYTES)
    svg = tmp_path / "plot.svg"
    svg.write_text("<svg/>")
    wav = _write_wav(tmp_path / "w.wav", seconds=0.2, rate=8000, channels=1)

    res = mcp_ux.build_rich_call_result(
        {"_media": [str(png), str(svg), str(wav)]},  # bare paths are accepted too
        include_audio_inline=False,
        max_image_bytes=10,
    )
    kinds = [type(b) for b in res.content]
    assert kinds == [TextContent, ResourceLink, ResourceLink, ResourceLink]
    att = res.structured_content["media_attachments"]
    assert [a["delivered"] for a in att] == ["link", "link", "link"]
    assert "inline limit" in att[0]["note"] and "not an inline image" in att[1]["note"]


def test_build_rich_result_unrecognised_entries_are_skipped():
    res = mcp_ux.build_rich_call_result({"_media": [42, {"kind": "video", "path": "x"}]})
    att = res.structured_content["media_attachments"]
    assert [a["delivered"] for a in att] == ["skipped", "skipped"]
    assert len(res.content) == 1


# --------------------------------------------------------------------------- #
# _meta hook + real MCPServer
# --------------------------------------------------------------------------- #

def _server_with_tools(tmp_path: Path) -> MCPServer:
    png = tmp_path / "s.png"
    png.write_bytes(PNG_BYTES)
    wav = _write_wav(tmp_path / "s.wav", seconds=0.3, rate=16000, channels=1)
    server = MCPServer("ux-test")
    tools = ToolRegistrar(server, lambda name: True, group="test")

    @tools.read("Sync Media Tool")
    def sync_media(n: int = 1) -> dict[str, Any]:
        """Return an image and a clip."""
        return {
            "n": n,
            "_media": [
                mcp_ux.make_media_entry("image", png),
                mcp_ux.make_media_entry("audio", wav),
            ],
        }

    @tools.read("Async Media Tool")
    async def async_media() -> dict[str, Any]:
        """Return an image."""
        return {"async": True, "_media": [mcp_ux.make_media_entry("image", png)]}

    @tools.read("Plain Tool")
    def plain(x: int) -> dict[str, Any]:
        """No media."""
        return {"x": x, "_media": []}

    @tools.write("Failing Tool")
    def failing() -> dict[str, Any]:
        """Fails."""
        raise RuntimeError("boom")

    @tools.read("Progress Tool")
    def progress_sync(ctx: Context) -> dict[str, Any]:
        """Sync tool reporting progress from its worker thread."""
        for i in range(3):
            mcp_ux.report_progress_sync(ctx, (i + 1) / 3, message=f"step {i + 1}")
        return {"done": True}

    @tools.read("Async Progress Tool")
    async def progress_async(ctx: Context) -> dict[str, Any]:
        """Async tool reporting progress."""
        await mcp_ux.report_progress_async(ctx, 0.5, message="half")
        return {"done": True}

    @tools.write("Confirm Tool")
    async def confirm(ctx: Context, dry_run: bool = False) -> dict[str, Any]:
        """Ask for confirmation."""
        return await mcp_ux.confirm_or_elicit(
            ctx, message="Delete 3 clips?", summary={"clips": 3}, dry_run=dry_run,
            fields={"note": (str, "")},
        )

    return server


def test_rich_media_keeps_plain_results_and_signature():
    def tool(a: int) -> dict[str, Any]:
        return {"a": a}

    wrapped = rich_media(tool)
    assert wrapped(a=2) == {"a": 2}
    import inspect
    assert list(inspect.signature(wrapped).parameters) == ["a"]


def test_registrar_spec_keeps_plain_wrapped(tmp_path: Path):
    specs = []
    server = MCPServer("spec-test")
    tools = ToolRegistrar(server, lambda name: True, on_spec=lambda s, e: specs.append(s))
    png = tmp_path / "p.png"
    png.write_bytes(PNG_BYTES)

    @tools.read("T")
    def t() -> dict[str, Any]:
        """Doc."""
        return {"_media": [str(png)]}

    spec = specs[0]
    assert isinstance(spec.wrapped(), dict)  # compact routers rely on plain JSON
    assert isinstance(spec.server_fn(), CallToolResult)
    assert spec.server_fn is spec.rich


def test_mcpserver_accepts_call_tool_result_from_dict_annotated_tool(tmp_path: Path):
    server = _server_with_tools(tmp_path)

    async def exercise() -> None:
        tools = {t.name: t for t in await server.list_tools()}
        # The published output schema is still the dict schema.
        assert tools["sync_media"].output_schema["type"] == "object"

        res = await server.call_tool("sync_media", {"n": 3})
        assert isinstance(res, CallToolResult)
        assert [type(b) for b in res.content] == [
            TextContent, ImageContent, AudioContent, ResourceLink,
        ]
        assert res.structured_content["n"] == 3

        res = await server.call_tool("async_media", {})
        assert [type(b) for b in res.content] == [TextContent, ImageContent]

        res = await server.call_tool("plain", {"x": 5})
        assert res.structured_content == {"x": 5, "_media": []}
        assert [type(b) for b in res.content] == [TextContent]

    anyio.run(exercise)


def test_end_to_end_client_media_progress_and_errors(tmp_path: Path):
    server = _server_with_tools(tmp_path)
    progress: list[tuple[float, float | None, str | None]] = []

    async def on_progress(p: float, total: float | None, message: str | None) -> None:
        progress.append((p, total, message))

    async def exercise() -> None:
        async with Client(server, mode="legacy") as client:
            res = await client.call_tool("sync_media", {"n": 2})
            assert not res.is_error
            types_ = [b.type for b in res.content]
            assert types_ == ["text", "image", "audio", "resource_link"]
            assert res.structured_content["media_attachments"][0]["delivered"] == "inline"

            res = await client.call_tool("failing", {})
            assert res.is_error and "RuntimeError: boom" in res.content[0].text

            res = await client.call_tool("progress_sync", {}, progress_callback=on_progress)
            assert res.structured_content == {"done": True}
            res = await client.call_tool("progress_async", {}, progress_callback=on_progress)
            assert res.structured_content == {"done": True}

    anyio.run(exercise)
    msgs = [m for _, _, m in progress]
    assert msgs == ["step 1", "step 2", "step 3", "half"]
    assert all(total == 1.0 for _, total, _ in progress)


def test_end_to_end_elicitation(tmp_path: Path):
    server = _server_with_tools(tmp_path)
    answers: list[ElicitResult] = []
    seen: list[Any] = []

    async def on_elicit(context: Any, params: Any) -> ElicitResult:
        seen.append(params)
        return answers.pop(0)

    async def exercise() -> list[dict[str, Any]]:
        out = []
        async with Client(server, mode="legacy", elicitation_callback=on_elicit) as client:
            for answer in (
                ElicitResult(action="accept", content={"confirmed": True, "note": "ok"}),
                ElicitResult(action="accept", content={"confirmed": False, "note": ""}),
                ElicitResult(action="decline"),
                ElicitResult(action="cancel"),
            ):
                answers.append(answer)
                out.append((await client.call_tool("confirm", {})).structured_content)
            out.append((await client.call_tool("confirm", {"dry_run": True})).structured_content)
        async with Client(server, mode="legacy") as client:  # no elicitation capability
            out.append((await client.call_tool("confirm", {})).structured_content)
        return out

    results = anyio.run(exercise)
    assert results[0] == {"approved": True, "mode": "elicited", "data": {"confirmed": True, "note": "ok"}}
    assert results[1]["approved"] is False and results[1]["mode"] == "unconfirmed"
    assert results[2]["approved"] is False and results[2]["mode"] == "decline"
    assert results[3]["approved"] is False and results[3]["mode"] == "cancel"
    assert results[4] == {"approved": False, "mode": "dry_run", "summary": {"clips": 3}}
    assert results[5]["approved"] is False and results[5]["mode"] == "fallback_preview"
    assert "elicitation" in results[5]["hint"]
    assert seen[0].message == "Delete 3 clips?"
    assert set(seen[0].requested_schema["properties"]) == {"confirmed", "note"}


# --------------------------------------------------------------------------- #
# progress helpers with fake contexts
# --------------------------------------------------------------------------- #

class _FakeCtx:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[float, float | None, str | None]] = []
        self.fail = fail
        self.thread_ids: list[int] = []

    async def report_progress(self, progress: float, total: float | None = None,
                              message: str | None = None) -> None:
        self.thread_ids.append(threading.get_ident())
        if self.fail:
            raise RuntimeError("client went away")
        self.calls.append((progress, total, message))


def test_progress_helpers_never_raise():
    mcp_ux.report_progress_sync(None, 0.5)
    mcp_ux.report_progress_sync(object(), 0.5)  # no report_progress attribute
    mcp_ux.report_progress_sync(_FakeCtx(), 0.5)  # plain thread, no loop: no-op
    anyio.run(mcp_ux.report_progress_async, None, 0.5)
    anyio.run(mcp_ux.report_progress_async, _FakeCtx(fail=True), 0.5)

    failing = _FakeCtx(fail=True)

    async def from_worker() -> None:
        await anyio.to_thread.run_sync(mcp_ux.report_progress_sync, failing, 0.2)

    anyio.run(from_worker)
    assert failing.thread_ids  # it was attempted


def test_report_progress_sync_from_loop_thread_schedules_task():
    ctx = _FakeCtx()

    async def main() -> None:
        mcp_ux.report_progress_sync(ctx, 0.25, message="on loop")
        await anyio.sleep(0.05)

    anyio.run(main)
    assert ctx.calls == [(0.25, 1.0, "on loop")]


def test_progress_forwarder_from_foreign_thread():
    ctx = _FakeCtx()

    async def main() -> None:
        fwd = mcp_ux.make_progress_forwarder(ctx)
        assert fwd is not None
        t = threading.Thread(target=lambda: (fwd(0.3, "a"), fwd(0.6, "b")))
        t.start()
        await anyio.to_thread.run_sync(t.join)
        await anyio.sleep(0.05)
        fwd.close()
        fwd(0.9, "ignored")
        await anyio.sleep(0.05)

        # Created from a worker thread too.
        fwd2 = await anyio.to_thread.run_sync(mcp_ux.make_progress_forwarder, ctx)
        assert fwd2 is not None

    anyio.run(main)
    assert ctx.calls == [(0.3, 1.0, "a"), (0.6, 1.0, "b")]
    assert mcp_ux.make_progress_forwarder(None) is None
    assert mcp_ux.make_progress_forwarder(ctx) is None  # no loop here


# --------------------------------------------------------------------------- #
# confirm_or_elicit with fake contexts
# --------------------------------------------------------------------------- #

class _ElicitCtx:
    def __init__(self, result: Any = None, exc: Exception | None = None,
                 caps: Any = "unset") -> None:
        self.result, self.exc, self.calls = result, exc, []
        if caps != "unset":
            self.client_capabilities = caps

    async def elicit(self, message: str, schema: type) -> Any:
        self.calls.append((message, schema))
        if self.exc is not None:
            raise self.exc
        return self.result


def _run_confirm(ctx: Any, **kw: Any) -> dict[str, Any]:
    async def main() -> dict[str, Any]:
        return await mcp_ux.confirm_or_elicit(ctx, message="Go?", **kw)
    return anyio.run(main)


def test_confirm_or_elicit_paths():
    assert _run_confirm(None, dry_run=True) == {"approved": False, "mode": "dry_run", "summary": None}
    fb = _run_confirm(None, summary={"x": 1})
    assert fb["mode"] == "fallback_preview" and fb["approved"] is False and fb["summary"] == {"x": 1}
    assert _run_confirm(None, fallback_approve=True)["approved"] is True

    broken = _ElicitCtx(exc=NotImplementedError("no elicitation"))
    out = _run_confirm(broken)
    assert out["mode"] == "fallback_preview" and "NotImplementedError" in out["reason"]

    class Caps:
        elicitation = None

    no_caps = _ElicitCtx(caps=Caps())
    assert _run_confirm(no_caps)["mode"] == "fallback_preview"
    assert no_caps.calls == []  # did not even try

    model_holder: dict[str, Any] = {}

    class Accepting(_ElicitCtx):
        async def elicit(self, message: str, schema: type) -> Any:
            model_holder["schema"] = schema
            return AcceptedElicitation(data=schema(confirmed=True, level=3))

    out = _run_confirm(Accepting(), fields={"level": (int, 1)})
    assert out == {"approved": True, "mode": "elicited", "data": {"confirmed": True, "level": 3}}
    assert set(model_holder["schema"].model_fields) == {"confirmed", "level"}

    assert _run_confirm(_ElicitCtx(DeclinedElicitation()))["mode"] == "decline"
    assert _run_confirm(_ElicitCtx(CancelledElicitation()))["mode"] == "cancel"
