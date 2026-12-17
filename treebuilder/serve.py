#!/usr/bin/env python3
"""Clef Tree Builder: a node editor for Argus decision trees.

    python3 treebuilder/serve.py            # then open http://127.0.0.1:8766

Standard library only; it never loads Clef, so building a tree costs no GPU. Saving writes
argus/<name>.json after checking it with the same validator Argus uses.
Argus reloads tree.json on its next tick, so saving to tree.json goes live at once.
The file it replaces is first copied to argus/.tree-history/.

Test mode: the builder forwards /api/argus/test* to Argus, which runs the unsaved tree on one
frame with the Clef model it already holds. The builder can also start Argus for this (with
its live loop paused) and stop the copy it started; that copy is stopped when the builder exits.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
ARGUS_DIR = HERE.parent / "argus"
sys.path.insert(0, str(ARGUS_DIR))
from treecheck import validate_tree  # noqa: E402

TREE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\.json$")
RESERVED = {"config.json"}   # Argus's camera settings, never a tree
HISTORY = ARGUS_DIR / ".tree-history"
MAX_BODY = 2_000_000
MAX_TEST_BODY = 24_000_000   # a test image travels as base64
ARGUS_PORT = 8765
ARGUS_PATHS = {"test", "test/source", "test/stop", "test/status"}
VENV_PYTHON = HERE.parent / ".venv" / "bin" / "python"
ARGUS_EXE = os.environ.get("ARGUS_PYTHON") or (str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable)
owned: subprocess.Popen | None = None  # the Argus this builder started, if any


def argus_running(port: int = ARGUS_PORT) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
    except OSError:
        return False


def shown(path: Path) -> str:
    """A path as people write it: ~/... when it is inside the home folder."""
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path.is_relative_to(home) else str(path)


def tree_name_ok(name: str) -> bool:
    return bool(TREE_NAME.match(name)) and name not in RESERVED


def tree_files() -> list[dict]:
    files = []
    for path in sorted(ARGUS_DIR.glob("*.json")):
        if tree_name_ok(path.name):
            stat = path.stat()
            files.append({"name": path.name, "bytes": stat.st_size, "modified": stat.st_mtime, "live": path.name == "tree.json"})
    return files


def argus_owned() -> bool:
    return owned is not None and owned.poll() is None


def start_argus() -> dict:
    global owned
    if argus_running():
        raise ValueError("Argus is already running")
    if not Path(ARGUS_EXE).is_file():
        raise ValueError(f"can't find the Python that has Clef installed ({ARGUS_EXE}); set ARGUS_PYTHON")
    (ARGUS_DIR / "logs").mkdir(exist_ok=True)
    log = open(ARGUS_DIR / "logs" / "argus-server.log", "ab")
    owned = subprocess.Popen([ARGUS_EXE, str(ARGUS_DIR / "server.py"), "--paused"], cwd=ARGUS_DIR,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    return {"ok": True, "pid": owned.pid}


def stop_argus() -> dict:
    global owned
    if not argus_owned():
        raise ValueError("this Argus wasn't started from the builder, so stop it where it was started")
    owned.terminate()
    try:
        owned.wait(15)
    except subprocess.TimeoutExpired:
        owned.kill()
    owned = None
    return {"ok": True}


def forward(method: str, sub: str, body: bytes | None) -> tuple[int, bytes]:
    request = urllib.request.Request(f"http://127.0.0.1:{ARGUS_PORT}/api/{sub}", data=body, method=method,
                                     headers={"Content-Type": "application/json"} if body else {})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()
    except (urllib.error.URLError, OSError):
        return 503, json.dumps({"detail": "Argus isn't running"}).encode()


def save_tree(name: str, text: str) -> dict:
    if not tree_name_ok(name):
        raise ValueError("use letters, numbers, _ . or - and end the name in .json (config.json is the camera settings)")
    tree = json.loads(text)
    validate_tree(tree)
    target = ARGUS_DIR / name
    backup = None
    if target.exists():
        HISTORY.mkdir(exist_ok=True)
        backup = HISTORY / f"{target.stem}.{time.strftime('%Y%m%d-%H%M%S')}.json"
        backup.write_bytes(target.read_bytes())
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(text if text.endswith("\n") else text + "\n")
    os.replace(tmp, target)
    return {"ok": True, "name": name, "backup": backup.name if backup else None,
            "live": name == "tree.json", "argus_running": argus_running()}


class Handler(BaseHTTPRequestHandler):
    server_version = "ClefTreeBuilder"
    hosts: set[str] = set()

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def send_json(self, body, status: int = 200):
        self.send_raw(json.dumps(body).encode(), status)

    def send_raw(self, data: bytes, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        if self.headers.get("Host") in self.hosts:
            return True
        self.send_json({"detail": "forbidden host"}, 403)
        return False

    def do_GET(self):
        if not self.allowed():
            return
        url = urlsplit(self.path)
        if url.path in ("/", "/index.html"):
            data = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif url.path == "/api/files":
            self.send_json({"files": tree_files(), "dir": shown(ARGUS_DIR), "argus_running": argus_running(), "argus_owned": argus_owned()})
        elif url.path.startswith("/api/argus/") and url.path[11:] in ARGUS_PATHS:
            self.send_raw(*reversed(forward("GET", url.path[8:], None)))
        elif url.path == "/api/file":
            name = (parse_qs(url.query).get("name") or [""])[0]
            path = ARGUS_DIR / name
            if not tree_name_ok(name) or not path.is_file():
                return self.send_json({"detail": "no such tree file"}, 404)
            self.send_json({"name": name, "text": path.read_text()})
        else:
            self.send_json({"detail": "not found"}, 404)

    def do_POST(self):
        if not self.allowed():
            return
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 <= length <= (MAX_TEST_BODY if path == "/api/argus/test" else MAX_BODY):
            return self.send_json({"detail": "that request is too large"}, 413)
        raw = self.rfile.read(length) if length else b"{}"
        if path.startswith("/api/argus/") and path[11:] in ARGUS_PATHS:
            return self.send_raw(*reversed(forward("POST", path[8:], raw)))
        try:
            body = json.loads(raw)
        except ValueError:
            return self.send_json({"detail": "the request was not JSON"}, 400)
        try:
            if path == "/api/argus/start":
                return self.send_json(start_argus())
            if path == "/api/argus/stop":
                return self.send_json(stop_argus())
            if path == "/api/check":
                validate_tree(json.loads(str(body.get("text", ""))))
                return self.send_json({"ok": True})
            if path == "/api/save":
                return self.send_json(save_tree(str(body.get("name", "")), str(body.get("text", ""))))
        except ValueError as exc:  # json errors are ValueErrors too
            return self.send_json({"ok": False, "detail": str(exc)}, 400)
        self.send_json({"detail": "not found"}, 404)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    Handler.hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Clef Tree Builder: http://127.0.0.1:{args.port}  (saves into {ARGUS_DIR})", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if argus_owned():  # don't leave Clef holding the GPU after the builder is gone
            stop_argus()


if __name__ == "__main__":
    main()
