"""The page of the jam: a small web server on this computer for the tracks of one folder.

It starts only when somebody asks for it, with `flmcp jam` or the tool `dnb_jam`. It listens on
127.0.0.1 and checks every request the way the Session Console does, whose handler it extends.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from .. import state_store
from ..console_server import TOKEN_HEADER, _ConsoleRequestHandler, _LoopbackHTTPServer
from . import compose, shelf, unmix
from .jam import Jam, arrangement
from .shelf import folder_name
from .taste import Taste

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
# Always the same one if it is free: the browser remembers the microphone permission per address.
PORT = 17400
_STATE = "dnb-jam"
_UI = Path(__file__).parent / "ui"
_KINDS = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}
_PAGES = {"/" if file.name == "index.html" else f"/{file.name}": (file, f"{_KINDS[file.suffix]}; charset=utf-8")
          for file in _UI.iterdir() if file.suffix in _KINDS}
_CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; "
        "worker-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
_JSON_BYTES, _TAKE_BYTES, _SONG_BYTES = 1 << 20, 48 << 20, 400 << 20
_POLL_S = 20.0


class _Server(_LoopbackHTTPServer):
    # On Windows it would let a second server take the same port while the first one has it.
    allow_reuse_address = os.name != "nt"


class JamServer:
    """Serves the jams of the tracks in `folder`; `build(jam)` makes the FL Studio project."""

    def __init__(self, folder: Path, *, port: int = PORT, token: str | None = None,
                 build: Callable[[Jam], dict[str, Any]] | None = None) -> None:
        self.folder, self.token = folder, token or secrets.token_urlsafe(24)
        self._build = build
        try:
            self._httpd = _Server((HOST, port), _Handler, self)  # type: ignore[arg-type]
        except OSError:
            self._httpd = _Server((HOST, 0), _Handler, self)  # type: ignore[arg-type]
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="dnb-jam", daemon=True)

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}/"

    def __enter__(self) -> JamServer:
        self._thread.start()
        state_store.save_state(_STATE, {"port": self.port, "token": self.token, "folder": str(self.folder)})
        return self

    def __exit__(self, *_: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    # --- what the page asks for ----------------------------------------------------------------

    def jam(self, name: Any) -> Jam:
        if not isinstance(name, str) or not name or folder_name(name) != name or not (self.folder / name / f"{name}.json").is_file():
            raise ValueError(f"there is no track {name!r}")
        return Jam(self.folder / name)

    def tracks(self, _: Mapping[str, str]) -> dict[str, Any]:
        return {"folder": str(self.folder), "tracks": shelf.tracks(self.folder), "styles": compose.STYLES, "forms": compose.FORMS}

    def state(self, query: Mapping[str, str]) -> dict[str, Any]:
        """The session once it is newer than `since`. `listening`: the agent is waiting for a note right now."""
        jam = self.jam(query.get("track"))
        until, since = time.monotonic() + _POLL_S, int(query.get("since") or -1)
        while True:
            state = jam.state()
            listening = state["agent"].get("until", 0) > time.time()
            if state["rev"] > since or listening != (query.get("listening") == "1") or time.monotonic() > until:
                return {**state, "listening": listening, "now": round(time.time(), 1), "separator": unmix.status()}
            time.sleep(0.2)

    def map(self, query: Mapping[str, str]) -> dict[str, Any]:
        return arrangement(self.jam(query.get("track")).spec())

    def sheet(self, query: Mapping[str, str]) -> dict[str, Any]:
        from . import song

        jam = self.jam(query.get("track"))
        sheet = jam.sheet(str(query.get("song")))
        return {**sheet, "sizes": song.sizes(sheet, float(jam.spec().get("bpm", 174)))}

    def taste(self, _: Mapping[str, str]) -> dict[str, Any]:
        return Taste(self.folder).told()

    READS = {"tracks": tracks, "state": state, "map": map, "sheet": sheet, "taste": taste}

    # --- what the page does --------------------------------------------------------------------

    def new(self, said: Mapping[str, Any]) -> dict[str, Any]:
        spec = compose.idea(said.get("style") or "roller", seed=int(said.get("seed") or 1 + secrets.randbelow(999)),
                            form=said.get("form") or "short", key=said.get("key") or None, title=str(said.get("title") or "").strip()[:60] or None)
        jam = Jam.begin(spec, self.folder)
        jam.to_taste()
        return {"track": jam.home.name}

    def go(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).go(said["where"])

    def louder(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).louder(said["layer"], float(said["db"]), said.get("sections"))

    def switch(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).switch(said["layer"], bool(said["on"]), said.get("sections"))

    def others(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).others(said["layer"], said.get("sections"))

    def hunt(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).hunt(said["layer"], said.get("sections"), said.get("part"))

    def closer(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).closer(said["offer"], said.get("i"))

    def correct(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """What the page's person says about their own taste: it isn't true (`forget`), or none of it counts (`on`)."""
        taste = Taste(self.folder)
        taste.correct(said)
        return taste.told()

    def pick(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).pick(said["offer"], said.get("i"))

    def say(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).say(said["text"], layer=said.get("layer"), sections=said.get("sections"))

    def use(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).use(said["take"], said.get("sections"))

    def edit_take(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).edit_take(said["take"], said["change"])

    def tune(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """What the track is written from: its key, the tune's sound and place, or one part less."""
        what, value = said["what"], said.get("value")
        if what == "key":
            return self.jam(said.get("track")).rewrite({"key": value}, f"in {value}")
        if what in ("sound", "drop"):
            named = f"tune on {str(value).replace('_', ' ')}" if what == "sound" else f"tune in the drops: {value}"
            return self.jam(said.get("track")).rewrite({"theme": {what: value}}, named)
        return self.jam(said.get("track")).rewrite({"theme": {what: None}}, f"without the {what} brought along")

    def loop(self, said: Mapping[str, Any]) -> dict[str, Any]:
        jam, sections, spec = self.jam(said.get("track")), said.get("sections"), None
        if said.get("reference"):
            return jam.beside(sections, said.get("first"))
        if said.get("offer"):
            spec = jam.option(said["offer"], int(said["i"]))
        elif said.get("take"):
            spec, sections = jam.tried(said["take"])
        elif said.get("version"):
            spec = jam.spec(int(said["version"]))
        return jam.loop(sections, spec=spec)

    def warm(self, said: Mapping[str, Any]) -> dict[str, Any]:
        _later(self.jam(said.get("track")).warm)
        return {}

    def song_part(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).song_part(said["song"], int(said["first"]), int(said.get("bars") or 8))

    def correct_song(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).correct_song(said["song"], said["right"])

    def split_song(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """Start taking the voice out of a song; the session tells how far it is."""
        self.jam(said.get("track")).split_song(said["song"], install=said.get("install") is True, wait=False)
        return {}

    def compare(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """Compare with the finished track again, or put it away (`forget`); the session tells how far it is."""
        jam = self.jam(said.get("track"))
        jam.set_reference(None) if said.get("forget") else jam.compare(wait=False)
        return jam.state()

    def follow(self, said: Mapping[str, Any]) -> dict[str, Any]:
        return self.jam(said.get("track")).follow(said.get("which"))

    def build(self, said: Mapping[str, Any]) -> dict[str, Any]:
        jam = self.jam(said.get("track"))
        if self._build is None:
            from ..tools.dnb import build_in_fl

            self._build = build_in_fl
        return self._build(jam)

    def release(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """Start making the files that go out; the session tells how far they are."""
        self.jam(said.get("track")).release(stems=bool(said.get("stems", True)), artist=str(said.get("artist") or "")[:80], wait=False)
        return {}

    def show(self, said: Mapping[str, Any]) -> dict[str, Any]:
        """Open the folder with the finished files, or the one of the track."""
        home = self.jam(said.get("track")).home
        _show(home / "release" if (home / "release").is_dir() else home)
        return {}

    WRITES = {"new": new, "go": go, "louder": louder, "switch": switch, "others": others, "hunt": hunt, "closer": closer, "correct": correct, "pick": pick, "say": say, "use": use,
              "edit_take": edit_take, "tune": tune, "loop": loop, "warm": warm, "song_part": song_part, "correct_song": correct_song,
              "split_song": split_song, "compare": compare, "follow": follow, "build": build, "release": release, "show": show}

    # --- recordings and songs ------------------------------------------------------------------

    def take(self, query: Mapping[str, str], body: _Body) -> dict[str, Any]:
        from .take import KINDS, Click

        jam, kind = self.jam(query.get("track")), str(query.get("kind"))
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        click = None
        if query.get("bpm"):
            click = Click(float(query["bpm"]), float(query.get("at_s") or 0.0), int(query["bars"]) if query.get("bars") else None)
        path = _free(jam.dir / "takes", kind, ".wav")
        body.save(path)
        try:
            return jam.hear(path, kind, click=click, over_track=query.get("over") == "1")
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def add_song(self, query: Mapping[str, str], body: _Body) -> dict[str, Any]:
        jam = self.jam(query.get("track"))
        path, name = _keep(jam.dir / "songs", query, body)
        one = jam.add_song(path, name)
        _later(lambda: jam.read_song(one["id"]))
        return one

    def reference(self, query: Mapping[str, str], body: _Body) -> dict[str, Any]:
        jam = self.jam(query.get("track"))
        path, name = _keep(jam.dir / "reference", query, body)
        return jam.set_reference(path, name, wait=False)

    UPLOADS = {"take": (take, _TAKE_BYTES), "song": (add_song, _SONG_BYTES), "reference": (reference, _SONG_BYTES)}


def _later(work: Callable[[], Any]) -> None:
    """Do something that takes longer than an answer may; the session of the jam tells the page how it goes."""
    def run() -> None:
        try:
            work()
        except ValueError:
            log.info("jam: a job gave up", exc_info=True)
        except Exception:  # noqa: BLE001 - nobody waits for this thread
            log.exception("jam: a job failed")

    threading.Thread(target=run, name="dnb-jam-job", daemon=True).start()


def _show(folder: Path) -> None:
    if os.name == "nt":
        os.startfile(folder)  # noqa: S606 - a folder of our own, checked by `JamServer.jam`
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])  # noqa: S603, S607


def _free(folder: Path, stem: str, suffix: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem} {time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}{suffix}"


def _keep(folder: Path, query: Mapping[str, str], body: _Body) -> tuple[Path, str]:
    """Save a song under a name of its own; returns where, and what it is called."""
    said = Path(str(query.get("name") or "song").replace("\\", "/")).name
    kind = Path(said).suffix.lower()
    path = _free(folder, folder_name(Path(said).stem), kind if re.fullmatch(r"\.[a-z0-9]{1,5}", kind) else "")
    body.save(path)
    return path, Path(said).stem


class _Body:
    """What an upload sends; `left` is what nobody has read of it."""

    def __init__(self, stream: BinaryIO, size: int) -> None:
        self._stream, self.left = stream, size

    def save(self, path: Path) -> None:
        try:
            with path.open("wb") as out:
                while self.left:
                    part = self._stream.read(min(1 << 16, self.left))
                    if not part:
                        raise ValueError("the upload was cut off")
                    out.write(part)
                    self.left -= len(part)
        except BaseException:
            path.unlink(missing_ok=True)
            raise


class _Handler(_ConsoleRequestHandler):

    def _query(self) -> tuple[str, dict[str, str]]:
        path, raw = self._split_request_target()
        return path, dict(urllib.parse.parse_qsl(raw))

    def _answer(self, work: Callable[[], Any]) -> None:
        try:
            made = work()
        except (ValueError, KeyError, TypeError) as exc:
            said = f"{exc.args[0]!r} is missing" if isinstance(exc, KeyError) else str(exc)
            self._send_json(400, {"ok": False, "error": said})
        except OSError as exc:
            log.warning("jam: %s failed", self.path.partition("?")[0], exc_info=True)
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, close_after=True)
        except Exception as exc:  # noqa: BLE001
            log.exception("jam: %s failed", self.path.partition("?")[0])
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            self._send_json(200, {"ok": True, **made})

    def do_GET(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        path, query = self._query()
        jams: JamServer = self.server.console_server  # type: ignore[assignment]
        if path in _PAGES:
            if self._validate_fetch_site():
                file, kind = _PAGES[path]
                text = file.read_text(encoding="utf-8").replace("{{token}}", jams.token)
                self._send_bytes(200, text.encode(), content_type=kind, extra_headers=(("Content-Security-Policy", _CSP),))
            return
        verb = path.removeprefix("/api/")
        if verb != "sound" and verb not in JamServer.READS:
            self._send_json(404, {"ok": False, "error": "not_found"})
        elif self._validate_token():
            if verb == "sound":
                self._sound(jams, query)
            else:
                self._answer(lambda: JamServer.READS[verb](jams, query))

    def _sound(self, jams: JamServer, query: Mapping[str, str]) -> None:
        try:
            sound = jams.jam(query.get("track")).sound(str(query.get("name"))).read_bytes()
        except (ValueError, OSError) as exc:
            self._send_json(404, {"ok": False, "error": str(exc)})
        else:
            self._send_bytes(200, sound, content_type="application/octet-stream")

    def do_POST(self) -> None:  # noqa: N802
        if not self._validate_host_and_origin():
            return
        path, query = self._query()
        jams: JamServer = self.server.console_server  # type: ignore[assignment]
        verb = path.removeprefix("/api/")
        if verb not in JamServer.WRITES and verb not in JamServer.UPLOADS:
            self._send_json(404, {"ok": False, "error": "not_found"}, close_after=True)
            return
        if not self._validate_token():
            return
        most = JamServer.UPLOADS[verb][1] if verb in JamServer.UPLOADS else _JSON_BYTES
        length = (self.headers.get("Content-Length") or "").strip()
        if self.headers.get("Transfer-Encoding") or not length.isascii() or not length.isdigit():
            self._send_json(411, {"ok": False, "error": "content_length_required"}, close_after=True)
            return
        size = int(length)
        if size > most:
            self._send_json(413, {"ok": False, "error": f"that is more than {most >> 20} MB"}, close_after=True)
            self._drain_oversized_body(size)
            return
        if verb in JamServer.UPLOADS:
            # What an upload that failed left unread must not look like the next request.
            self.close_connection = True
            sent = _Body(self.rfile, size)
            self._answer(lambda: JamServer.UPLOADS[verb][0](jams, query, sent))
            if sent.left:
                # Windows drops the answer when a connection closes with something unread.
                self._drain_oversized_body(sent.left)
            return
        body = self.rfile.read(size)
        self._body_consumed = True

        def work() -> dict[str, Any]:
            said = json.loads(body or b"{}")
            if not isinstance(said, dict):
                raise ValueError("send a JSON object")
            return JamServer.WRITES[verb](jams, said)

        self._answer(work)


# --- one server for everybody ---------------------------------------------------------------------

_MINE: dict[str, JamServer] = {}


def running(folder: Path) -> str | None:
    """The address of a server that serves `folder` already, from this program or another one."""
    known = state_store.load_state(_STATE)
    if not known or known.get("folder") != str(folder):
        return None
    url = f"http://{HOST}:{int(known['port'])}/"
    ask = urllib.request.Request(f"{url}api/tracks", headers={TOKEN_HEADER: str(known["token"])})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(ask, timeout=2.0) as answer:
            return url if json.load(answer).get("folder") == str(folder) else None
    except (OSError, ValueError):
        return None


def _get_ready() -> None:
    """Load what listens and mixes, which takes seconds the first time, while the person looks at the page."""
    try:
        from . import mixdown, preview, song, take  # noqa: F401
    except (ImportError, RuntimeError):
        log.warning("jam: the page can't listen or play", exc_info=True)


def _start(folder: Path, port: int) -> JamServer:
    threading.Thread(target=_get_ready, name="dnb-jam-ready", daemon=True).start()
    # A page that is still open goes on with the server that comes after its own.
    known = state_store.load_state(_STATE) or {}
    return JamServer(folder, port=port, token=known.get("token"))


def page(folder: Path) -> str:
    """The address of the jam's page. Starts a server that lives as long as this program, unless one runs."""
    if not (url := running(folder)):
        server = _MINE[str(folder)] = _start(folder, PORT)
        server.__enter__()
        url = server.url
    return url


def serve(folder: Path, *, port: int = PORT, track: str | None = None, browser: bool = True) -> None:
    """Run the page until Ctrl+C."""
    url = running(folder)
    if url:
        print(f"The jam is already open at {url}", flush=True)
        if browser:
            webbrowser.open(link(url, track))
        return
    with _start(folder, port) as server:
        print(f"Jam: {link(server.url, track)}\nTracks in {folder}\nCtrl+C stops it.", flush=True)
        if browser:
            webbrowser.open(link(server.url, track))
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass


def link(url: str, track: str | None) -> str:
    return f"{url}#{urllib.parse.quote(track)}" if track else url
