"""The studio's local web server.

It listens on this computer only. Agent logs can hold secrets and text written by strangers,
so every request needs a cookie that is created at start, and the page may load nothing but
the studio's own files.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import signal
import socket
import sys
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from llm_data_lab.studio.runs import CHUNK, Cancelled, Run, StudioError, Workspace

DEFAULT_PORT = 8765
MAX_JSON = 100_000
TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
}
HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self'; "
        "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}
STATIC = resources.files("llm_data_lab.studio") / "static"
# Listing the files once means that no request can name any other path.
FILES = {
    f"{folder}{item.name}": item
    for folder, items in (("", STATIC.iterdir()), ("fonts/", (STATIC / "fonts").iterdir()))
    for item in items
    if item.is_file() and Path(item.name).suffix in TYPES
}


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    # Windows would let a second studio take the same port, and either could then answer.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port: int, workspace: Workspace) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.workspace = workspace
        self.token = secrets.token_urlsafe(24)
        self.cookie = f"studio_{self.server_port}"
        self.first_run: str | None = None

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/?token={self.token}"

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A closed browser tab is normal; never print a traceback that may quote a log."""


class Handler(BaseHTTPRequestHandler):
    server: StudioServer
    server_version = "studio"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *_: Any) -> None:
        """Requests can contain search text, so nothing is logged."""

    # Safety checks

    def _refusal(self) -> tuple[int, str] | None:
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        # A web page could point its own name at 127.0.0.1; its Host header gives it away.
        if self.headers.get("Host") not in hosts:
            return 403, "Open the studio at the address shown in the terminal."
        if not self._signed_in():
            return 401, "Open the full address shown in the terminal, including the token."
        if self.command != "GET":
            origin = self.headers.get("Origin")
            if self.headers.get("X-Studio") != "1" or (
                origin is not None and origin not in {f"http://{host}" for host in hosts}
            ):
                return 403, "This request did not come from the studio page."
        return None

    def _signed_in(self) -> bool:
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == self.server.cookie and hmac.compare_digest(
                value.encode(), self.server.token.encode()
            ):
                return True
        return False

    # Replies

    def _send(self, status: int, body: bytes, kind: str, **extra: str) -> None:
        self.send_response(status)
        for name, value in {**HEADERS, **extra}.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        if status >= 400:
            self.close_connection = True  # An unread upload may still be on the connection.
        extra = {"Connection": "close"} if self.close_connection else {}
        body = json.dumps(value, ensure_ascii=False).encode("utf-8", "replace")
        self._send(status, body, "application/json; charset=utf-8", **extra)

    def _download(self, path: Path, name: str) -> None:
        with path.open("rb") as handle:
            self.send_response(200)
            for header, value in HEADERS.items():
                self.send_header(header, value)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            while block := handle.read(CHUNK):
                self.wfile.write(block)

    def _body(self) -> Any:
        length = self._length()
        if length > MAX_JSON:
            raise StudioError("The request is too large.")
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            raise StudioError("The request is not valid JSON.") from None

    def _length(self) -> int:
        value = self.headers.get("Content-Length", "")
        if not value.isdigit():
            raise StudioError("The request has no length.")
        return int(value)

    # Routes

    def do_GET(self) -> None:
        self._answer(self._get)

    def do_POST(self) -> None:
        self._answer(self._post)

    def do_DELETE(self) -> None:
        self._answer(self._delete)

    def _answer(self, route: Any) -> None:
        url = urlsplit(self.path)
        query = {name: values[-1] for name, values in parse_qs(url.query).items()}
        if self.command == "GET" and url.path == "/" and "token" in query:
            if self._sign_in(query["token"]):
                return
        refusal = self._refusal()
        if refusal:
            self._json({"error": refusal[1]}, refusal[0])
            return
        try:
            route([unquote(part) for part in url.path.split("/")[1:]], query)
        except StudioError as exc:
            self._json({"error": str(exc)}, 400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as exc:
            self._json({"error": f"Something went wrong ({type(exc).__name__})."}, 500)

    def _sign_in(self, token: str) -> bool:
        if self.headers.get("Host", "").partition(":")[0] not in ("127.0.0.1", "localhost"):
            return False
        if not hmac.compare_digest(token.encode(), self.server.token.encode()):
            return False
        cookie = f"{self.server.cookie}={token}; HttpOnly; SameSite=Strict; Path=/"
        first = f"#/run/{self.server.first_run}" if self.server.first_run else ""
        self._send(303, b"", "text/plain", Location=f"/{first}", Set_Cookie=cookie)
        return True

    def _get(self, parts: list[str], query: dict[str, str]) -> None:
        if parts == [""]:
            parts = ["static", "index.html"]
        if parts[0] == "static":
            name = "/".join(parts[1:])
            if name not in FILES:
                self._json({"error": "There is no such page."}, 404)
                return
            self._send(200, FILES[name].read_bytes(), TYPES[Path(name).suffix])
            return
        if parts == ["api", "runs"]:
            runs = self.server.workspace.runs.values()
            self._json({"runs": [run.status() for run in runs]})
            return
        if parts == ["api", "tokenizers"]:
            self._json(self.server.workspace.tokenizers())
            return
        if parts[:2] != ["api", "runs"] or len(parts) < 3:
            self._json({"error": "There is no such page."}, 404)
            return
        run, rest = self.server.workspace.get(parts[2]), parts[3:]
        if not rest:
            self._json(run.status())
            return
        if run.stage != "done":
            raise StudioError("This file has not been checked yet.")
        offset, limit = _number(query, "offset", 0), min(200, _number(query, "limit", 50))
        if rest == ["overview"]:
            self._json(run.overview())
        elif rest == ["records"]:
            filters = {name: query.get(name, "") for name in ("outcome", "tool", "reason")}
            text = query.get("q", "")[:500]
            self._json(run.find(**filters, query=text, offset=offset, limit=limit))
        elif len(rest) == 2 and rest[0] == "records" and rest[1].isdigit():
            self._json(run.record(int(rest[1])))
        elif rest == ["pairs"]:
            self._json(run.pairs(offset, limit))
        elif rest == ["tokens"]:
            self._json(run.tokens.status() if run.tokens else {"stage": "none"})
        elif rest == ["archive"]:
            self._download(run.archive(), "training_data.zip")
        elif len(rest) == 2 and rest[0] == "files":
            self._download(run.file(rest[1]), rest[1])
        else:
            self._json({"error": "There is no such page."}, 404)

    def _post(self, parts: list[str], query: dict[str, str]) -> None:
        workspace = self.server.workspace
        if parts == ["api", "runs"]:
            self._receive(workspace.add(query.get("name", "")))
        elif parts == ["api", "example"]:
            self._length() and self._body()
            run = workspace.add("example.jsonl")
            example = resources.files("llm_data_lab.studio") / "example.jsonl"
            run.example = True
            run.source.write_bytes(example.read_bytes())
            workspace.background(run, run.open)
            self._json(run.status(), 201)
        elif parts == ["api", "tokenizers"]:
            self._json({"name": workspace.add_tokenizer(self.rfile, self._length())}, 201)
        elif len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "tokens":
            run, name = workspace.get(parts[2]), self._body().get("tokenizer")
            if run.stage != "done":
                raise StudioError("This file has not been checked yet.")
            if name is None:
                run.stop_tokens()
            else:
                run.count_tokens(*workspace.find_tokenizer(name))
            self._json(run.tokens.status() if run.tokens else {"stage": "none"})
        elif len(parts) == 4 and parts[:2] == ["api", "runs"]:
            run, options = workspace.get(parts[2]), self._body()
            if parts[3] == "start":
                workspace.start(run, options)
            elif parts[3] == "cancel":
                run.cancelled.set()
            else:
                raise StudioError("Unknown action.")
            self._json(run.status())
        else:
            self._json({"error": "There is no such page."}, 404)

    def _receive(self, run: Run) -> None:
        try:
            run.size = self._length()
            run.receive(self.rfile, run.size)
        except BaseException as exc:
            run.stage = "failed"
            self.server.workspace.close(run)
            if isinstance(exc, Cancelled):
                raise StudioError("The upload was cancelled.") from None
            raise
        self.server.workspace.background(run, run.open)
        self._json(run.status(), 201)

    def _delete(self, parts: list[str], _: dict[str, str]) -> None:
        if len(parts) != 3 or parts[:2] != ["api", "runs"]:
            self._json({"error": "There is no such page."}, 404)
            return
        self.server.workspace.close(self.server.workspace.get(parts[2]))
        self._json({"closed": True})


def _number(query: dict[str, str], name: str, default: int) -> int:
    value = query.get(name, "")
    return int(value) if value.isdigit() and len(value) < 12 else default


def _bind(port: int | None, workspace: Workspace) -> StudioServer:
    if port is not None:
        return StudioServer(port, workspace)
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 20):
        try:
            return StudioServer(candidate, workspace)
        except OSError:
            continue
    return StudioServer(0, workspace)


def serve(
    source: str | None = None, *, port: int | None = None, browser: bool = True,
    work_dir: str | None = None, workers: int | None = None,
) -> None:
    """Run the studio until it is stopped, then delete its private copies."""
    if sys.version_info < (3, 11):
        raise ValueError("the studio needs Python 3.11 or newer, because its rule engine does")
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    path = Path(source).resolve() if source else None
    if path and not path.exists():
        raise ValueError(f"{source}: no such file")

    def stop(*_: Any) -> None:
        raise KeyboardInterrupt

    with tempfile.TemporaryDirectory(
        prefix="llm-data-lab-studio-", dir=work_dir, ignore_cleanup_errors=True
    ) as folder:
        workspace = Workspace(Path(folder), workers)
        server = _bind(port, workspace)
        if path:
            run = workspace.add(path.name, path)
            server.first_run = run.id
            workspace.background(run, run.open)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, stop)
            if hasattr(signal, "SIGBREAK"):  # Windows sends this when the terminal is closed.
                signal.signal(signal.SIGBREAK, stop)
        print(f"LLM Data Lab Studio is running. Open this address:\n\n  {server.address}\n")
        print("Your logs stay on this computer. Download your files before stopping: everything "
              "the studio made is deleted then.\nPress Ctrl+C to stop.", flush=True)
        if browser:
            threading.Thread(target=_open, args=(server.address,), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping.")
        finally:
            for run in workspace.runs.values():
                run.cancelled.set()
                run.stop_tokens()
            server.server_close()


def _open(address: str) -> None:
    try:
        webbrowser.open(address)
    except Exception:  # The address is already printed.
        pass
