#!/usr/bin/env python
"""Argus: camera frames -> Clef decision tree -> results, event log, snapshots and alerts.

    argus --source rtsp://user:pass@192.168.1.50:554/stream        # runs argus/tree.json
    argus --tree ~/Downloads/tree.json -s door=rtsp://... -s yard=rtsp://...
    argus --sources cameras.txt --no-dashboard                    # one "name = address" per line
(argus is bin/argus, which runs this file with the project's .venv Python or $ARGUS_PYTHON.)
It prints what it sees in the terminal. The dashboard at http://127.0.0.1:8765 is optional.
Logs and snapshots go to argus/logs and argus/snapshots, or under --path DIR.
With no --source/--sources, the cameras saved in config.json are used.

Several cameras share the one Clef model: each is analysed at most once every interval, round
robin, so N cameras get about 1/N of the GPU each. Results, the event log and snapshots carry
the camera's name.

Every tick the newest frame is walked through the IF/THEN tree (tree.json, or --tree). Each node is ONE
joint Clef call (all of the node's questions in a single forward pass); its branches then pick
the next node(s) from the answers. Edit tree.json, or use the dashboard editor, while it runs.

Tree format:
    {"state": "...", "root": "scan", "nodes": {"scan": {
        "title": "...", "follow": "first" | "all",
        "questions": {id: {"type": "noul" | "choice" | "score", "instructions": ..., "criteria": ...}},
        "branches": [{"when": COND, "goto": node, "outcome": "label"}, {"goto": ...}]}}}
    COND: {"q": id, "gte" | "gt" | "lte" | "lt": number}        noul probability or score value
          {"q": id, "is": option} | {"q": id, "in": [options]}  choice; optional "min_conf": 0.5
          {"all": [COND, ...]} | {"any": [COND, ...]} | {"not": COND}
    "q" names a question in the same node, or "node.question" from a node visited earlier.
    A branch without "when" is the else. "follow": "all" takes every matching branch.

Descriptions: each frame also gets one plain-language sentence built from the path it took.
    branch "say": "{count}[ {courier}] {activity}"   phrase for this branch (default: its outcome)
        {q} = an answer in this node, {node.q} = one from another node, {@node} = that node's
        whole description (moved here instead of where it would otherwise go), [ ... ] = only
        shown when every slot inside it has words. A branch may have only a "say".
    question "says": noul {"yes": "in a courier uniform", "no": ""} | choice {option: text} | score [text per level]
    The phrases of the branches taken in a node are joined with commas and "and", and each is
    followed by the description of the node it leads to.

Actions: a branch can also name actions, defined once at the top of the tree:
    "actions": {"snap_visitor": {"type": "snapshot", "min_frames": 2, "cooldown_s": 120, "once": true}}
    ... {"when": COND, "outcome": "Visitor at the door", "actions": ["snap_visitor"]}
    snapshot  saves the full-size frame + a .json of the answers to snapshots/<id>/<time>-<frame>-<camera>.jpg
    log       writes a row to the event log (below)
    webhook   POSTs that JSON (no image) to "url"
    notify    desktop notification via notify-send ("message", default: the description)
An action fires when a branch naming it has been taken on min_frames frames of that camera. One
missed frame in between doesn't reset the count; two in a row do (with min_frames 1, any miss does).
With "once" it then waits for that to happen before it can fire again, and it never fires more
often than every cooldown_s seconds.

Event log: results (outcomes) the tree marks get timestamped rows, and so does every "log" action.
    "record": {"format": "csv", "outcomes": {"Armed person": {"when": "start_end", "min_frames": 2}}}
    format   csv: logs/events-YYYY-MM-DD.csv (opens in Excel)  jsonl: logs/events-YYYY-MM-DD.jsonl
             sqlite: logs/events.db, table "events"
    when     start: a "started" row once the result has shown on min_frames frames (one missed frame in between is fine)
             start_end: also an "ended" row, with duration_s, once it has been gone as many frames
             every: a "seen" row on every frame it shows (about 3,600 rows an hour at 1 frame/s)
    Columns: time, ts, camera, event, outcome, duration_s, description, results, frame, note, answers.
    GET /api/events.csv?days=1 downloads recent rows as CSV whatever the format.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import csv
import io
import json
import os
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")       # Argus says what's wrong with a camera itself
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # no download/loading bars in the terminal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

from treecheck import MAX_STEPS, check_question, describe, holds, validate_tree, value

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

DEFAULTS = {"source": "", "port": 8765, "interval_s": 1.0, "frame_width": 896, "stable_ticks": 2, "jpeg_quality": 80}
NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,32}")
PLACEHOLDER = "rtsp://USER:PASSWORD@CAMERA_IP:554/stream"
DEFAULT_STATE = "One frame from a fixed indoor camera. Judge only what is visible in the attached image."
HISTORY = 60
TEST_IDLE_S = 120          # a test camera nobody has used for this long is closed
MAX_TEST_IMAGE = 20_000_000
QUIET = False              # --quiet: the terminal only gets startup lines and problems
LOG_FILE: Path | None = None   # logs/argus.log: every line, quiet or not, for reading back later
SHOW_NAMES = False         # with several cameras, every line says which one


def say(text: str, always: bool = False) -> None:
    """One timestamped line in the terminal, and in logs/argus.log."""
    if always or not QUIET:
        print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)
    if LOG_FILE is not None:
        try:
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
        except OSError:
            pass


# ---- the GPU: Clef needs most of a 24 GB card, so say plainly when something else holds it
GAP_BREAK = 2               # min_frames counts survive one missed frame; this many misses in a row reset them
CLEF_NEEDS_MB = 20_000      # Clef-flash's weights plus room to analyse a frame (measured about 19.6 GB)
GPU_WAIT_SAY_S = 60         # while waiting for memory, repeat the reason this often (or when it changes)


def gpu_memory() -> dict | None:
    """Free and total memory on GPU 0 and the other programs using it, from nvidia-smi."""
    def query(args):
        return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5, check=True).stdout
    try:
        free, total = (int(x) for x in query(["--query-gpu=memory.free,memory.total", "-i", "0"]).split(",")[:2])
        others = []
        for line in query(["--query-compute-apps=pid,used_memory,process_name"]).splitlines():
            pid, used, name = (x.strip() for x in line.split(",", 2))
            if pid.isdigit() and int(pid) != os.getpid() and used.isdigit() and int(used) >= 200:
                others.append({"pid": int(pid), "mb": int(used), "name": Path(name).name or name})
        others.sort(key=lambda o: -o["mb"])
        return {"free_mb": free, "total_mb": total, "others": others}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_users(mem: dict | None) -> str:
    if not mem or not mem["others"]:
        return "no other program is using it"
    return "also on the GPU: " + ", ".join(f"{o['name']} {o['mb'] / 1024:.1f} GB (pid {o['pid']})" for o in mem["others"])


def is_oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def free_cuda() -> None:
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def shown(path: Path) -> str:
    """A path as people write it: ~/... under the home folder."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home):] if text == home or text.startswith(home + os.sep) else text


def tag(name: str) -> str:
    return f"[{name}] " if name and (SHOW_NAMES or name == "test") else ""


# ----------------------------------------------------------------------------- camera
def check_source(source: str) -> None:
    if source.isdigit() or re.match(r"(rtsps?|https?)://\S+$", source) or (source and Path(source).expanduser().is_file()):
        return
    raise ValueError("use an rtsp:// or http:// camera address, a webcam number such as 0, or the path of a video file")


def source_label(source: str) -> str:
    """What the dashboard may show: never the credentials or the stream path."""
    if source.isdigit():
        return f"webcam {source}"
    if "://" not in source:
        return source
    url = urlsplit(source)
    return f"{url.scheme}://{url.hostname or '?'}{f':{url.port}' if url.port else ''}/…"


class Camera(threading.Thread):
    """Reads the source continuously and keeps only the newest frame, so the loop never sees stale ones."""

    SAYS = {"live": "live", "playing file": "playing the file (it loops)",
            "cannot open the source, retrying": "can't open it; check the address, and add user:password@ if the camera needs a login. Retrying every 3 s",
            "stream dropped, reconnecting": "the stream dropped; reconnecting"}

    def __init__(self, source: str, name: str = "camera"):
        super().__init__(daemon=True)
        self.name = name
        self.source = source.strip()
        self.configured = bool(self.source) and self.source != PLACEHOLDER
        self._status = "connecting" if self.configured else "not configured"
        self.label = source_label(self.source) if self.configured else ""
        self._halt = threading.Event()
        self.fps = 0.0
        self.size = None
        self._lock = threading.Lock()
        self._frame, self._ts = None, 0.0

    @property
    def status(self) -> str:
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        if value != self._status and not self._halt.is_set():
            good = value in ("live", "playing file")
            say(f"{tag(self.name)}camera {self.label}: {self.SAYS.get(value, value)}", always=not good)
        self._status = value

    def newest(self):
        with self._lock:
            return self._frame, self._ts

    def stop(self):
        self._halt.set()

    def run(self):
        if not self.configured:
            return
        path = Path(self.source).expanduser()
        is_file = path.is_file()
        target = int(self.source) if self.source.isdigit() else str(path) if is_file else self.source
        while not self._halt.is_set():
            cap = cv2.VideoCapture(target)
            if not cap.isOpened():
                self.status = "cannot open the source, retrying"
                cap.release()
                self._halt.wait(3)
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if is_file else 0.0
            self.status = "playing file" if is_file else "live"
            count, mark, misses = 0, time.perf_counter(), 0
            while misses < 2 and not self._halt.is_set():
                ok, frame = cap.read()
                if not ok:
                    misses += 1
                    if is_file:  # loop the clip
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                misses = 0
                with self._lock:
                    self._frame, self._ts = frame, time.time()
                self.size = [frame.shape[1], frame.shape[0]]
                count += 1
                now = time.perf_counter()
                if now - mark >= 2.0:
                    self.fps, count, mark = round(count / (now - mark), 1), 0, now
                if delay:
                    time.sleep(delay)
            cap.release()
            if not self._halt.is_set():
                self.status = "stream dropped, reconnecting"
            self.fps = 0.0
            self._halt.wait(2)


# ----------------------------------------------------------------------------- actions
class Recorder:
    """The event log: timestamped rows for the results the tree marks under "record", plus "log" actions.
    CSV and JSON lines get one file per day; SQLite is one running database. A single worker thread
    does all the writing (and owns the SQLite connection), so a slow disk never holds up the loop.
    Occurrences are tracked per camera."""

    FIELDS = ("time", "ts", "camera", "event", "outcome", "duration_s", "description", "results", "frame", "note", "answers")

    def __init__(self, root: Path):
        self.dir = root / "logs"
        self.format = "csv"
        self.state: dict[tuple[str, str], dict] = {}
        self.recent: deque = deque(maxlen=100)
        self.jobs: queue.Queue = queue.Queue(maxsize=5000)
        self.error = None
        threading.Thread(target=self._work, daemon=True).start()

    @staticmethod
    def row(event: str, outcome: str, ctx: dict, ts: float | None = None, duration: float | None = None, note: str = "") -> dict:
        ts = ctx["ts"] if ts is None else ts
        return {"time": datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds"), "ts": round(ts, 3),
                "camera": ctx.get("camera", ""), "event": event, "outcome": outcome,
                "duration_s": None if duration is None else round(duration, 1),
                "description": ctx.get("description", ""), "results": ctx.get("headline", ""), "frame": ctx.get("tick"),
                "note": note, "answers": ctx.get("answers") or {}}

    def configure(self, record) -> None:
        self.format = (record or {}).get("format", "csv")

    def reset(self, why: str, camera: str | None = None) -> None:
        """Close occurrences that are still open (the tree, a camera or Argus stopped), then start fresh."""
        for (cam, label), st in list(self.state.items()):
            if camera is not None and cam != camera:
                continue
            if st["active"] and st["when"] == "start_end":
                self.write(self.row("ended", label, {"ts": st["last"], "camera": cam, "description": st["said"]},
                                    duration=st["last"] - st["start"], note=why))
            del self.state[(cam, label)]

    def observe(self, record, outcomes: list[str], ctx: dict) -> None:
        """Called once per analysed frame with the results it reached."""
        present, cam = set(outcomes), ctx.get("camera", "")
        for label, spec in ((record or {}).get("outcomes") or {}).items():
            when, need = spec.get("when", "start"), spec.get("min_frames", 1)
            st = self.state.setdefault((cam, label), {"present": 0, "absent": 0, "active": False, "first": 0.0, "start": 0.0, "last": 0.0, "said": ""})
            st["when"] = when
            if label in present:
                if not st["present"]:
                    st["first"] = ctx["ts"]
                st["present"], st["absent"], st["last"], st["said"] = st["present"] + 1, 0, ctx["ts"], ctx.get("description", "")
                if when == "every":
                    self.write(self.row("seen", label, ctx))
                elif not st["active"] and st["present"] >= need:
                    st["active"], st["start"] = True, st["first"]
                    self.write(self.row("started", label, ctx, ts=st["first"], note=f"confirmed after {need} frames" if need > 1 else ""))
            else:
                st["absent"] += 1
                if st["absent"] >= min(GAP_BREAK, need):
                    st["present"] = 0
                if st["active"] and st["absent"] >= need:
                    st["active"] = False
                    if when == "start_end":
                        gone = {"ts": ctx["ts"], "tick": ctx.get("tick"), "camera": cam, "description": st["said"]}
                        self.write(self.row("ended", label, gone, ts=st["last"], duration=st["last"] - st["start"],
                                            note=f"gone for {need} frames" if need > 1 else ""))

    def write(self, row: dict) -> str:
        self.recent.appendleft({k: v for k, v in row.items() if k != "answers"})
        if row["event"] in ("started", "ended"):
            took = f" (lasted {row['duration_s']:.0f} s)" if row["duration_s"] is not None else ""
            say(f"{tag(row['camera'])}≡ logged: {row['outcome']} {row['event']}{took}")
        try:
            self.jobs.put_nowait((self.format, row))
        except queue.Full:
            self.error = "the event log fell behind and dropped a row"
        return self.path_label()

    def flush(self, timeout: float = 5.0) -> None:
        deadline = time.time() + timeout
        while self.jobs.unfinished_tasks and time.time() < deadline:
            time.sleep(0.05)

    def path_label(self) -> str:
        return "logs/events.db" if self.format == "sqlite" else f"logs/events-{time.strftime('%Y-%m-%d')}.{self.format}"

    def status(self, record) -> dict:
        outcomes = (record or {}).get("outcomes") or {}
        return {"format": self.format, "path": self.path_label(), "error": self.error,
                "root": shown(self.dir.parent), "logged": {label: spec.get("when", "start") for label, spec in outcomes.items()},
                "open": [{"camera": cam, "outcome": label} for (cam, label), st in list(self.state.items()) if st["active"]],
                "recent": list(self.recent)[:30]}

    def _connect(self):
        db = sqlite3.connect(self.dir / "events.db")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, time TEXT NOT NULL, ts REAL NOT NULL,
                      camera TEXT, event TEXT NOT NULL, outcome TEXT, duration_s REAL, description TEXT, results TEXT,
                      frame INTEGER, note TEXT, answers TEXT)""")
        if "camera" not in {r[1] for r in db.execute("PRAGMA table_info(events)")}:  # made before cameras had names
            db.execute("ALTER TABLE events ADD COLUMN camera TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS events_ts ON events (ts)")
        return db

    def _work(self):
        db = None
        while True:
            fmt, row = self.jobs.get()
            before = self.error
            try:
                self.dir.mkdir(exist_ok=True)
                if fmt == "sqlite":
                    db = db or self._connect()
                    db.execute(f"INSERT INTO events ({', '.join(self.FIELDS)}) VALUES ({', '.join('?' * len(self.FIELDS))})",
                               [json.dumps(row[k], ensure_ascii=False) if k == "answers" else row[k] for k in self.FIELDS])
                    db.commit()
                else:
                    path = self.dir / f"events-{row['time'][:10]}.{fmt}"
                    if fmt == "jsonl":
                        with open(path, "a", encoding="utf-8") as handle:
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    else:
                        new = not path.exists()
                        with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as handle:  # BOM so Excel reads UTF-8
                            out = csv.writer(handle)
                            if new:
                                out.writerow(self.FIELDS)
                            out.writerow(self.cells(row))
                self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            finally:
                self.jobs.task_done()
            if self.error and self.error != before:
                say(f"✕ event log: {self.error}", always=True)

    @classmethod
    def cells(cls, row: dict) -> list:
        return [(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) if k == "answers" else ("" if v is None else v)
                for k, v in ((k, row.get(k)) for k in cls.FIELDS)]

    def read(self, days: float) -> list[dict]:
        """Rows from the last `days` days, oldest first, from whichever format the tree uses now."""
        since, fmt = time.time() - days * 86400, self.format
        if fmt == "sqlite":
            path = self.dir / "events.db"
            if not path.exists():
                return []
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                rows = [dict(r) for r in db.execute("SELECT * FROM events WHERE ts >= ? ORDER BY ts", (since,))]
            return [{k: r.get(k) for k in self.FIELDS} for r in rows]
        first, rows = datetime.fromtimestamp(since).date(), []
        for path in sorted(self.dir.glob(f"events-*.{fmt}")):
            try:
                if date.fromisoformat(path.stem[len("events-"):]) < first:
                    continue
            except ValueError:
                continue
            with open(path, newline="", encoding="utf-8-sig") as handle:
                items = [json.loads(line) for line in handle if line.strip()] if fmt == "jsonl" else list(csv.DictReader(handle))
            rows += [r for r in items if float(r.get("ts") or 0) >= since]
        return sorted(rows, key=lambda r: float(r["ts"]))


class Actions:
    """Runs the tree's actions on a worker thread, so a slow webhook never holds up the camera loop.
    Each camera has its own streaks, cooldowns and "once per occurrence" state."""

    ICONS = {"snapshot": "◉", "log": "≡", "webhook": "↗", "notify": "!"}

    def __init__(self, root: Path, recorder: Recorder):
        self.root, self.recorder = root, recorder
        self.state: dict[tuple[str, str], dict] = {}
        self.recent: deque = deque(maxlen=50)
        self.jobs: queue.Queue = queue.Queue(maxsize=64)
        threading.Thread(target=self._work, daemon=True).start()

    def reset(self, camera: str | None = None):
        for key in [k for k in self.state if camera is None or k[0] == camera]:
            del self.state[key]

    def update(self, specs: dict, hits: dict, ctx: dict) -> None:
        """Called once per analysed frame with the actions whose branches were taken on it."""
        now, cam, short = time.time(), ctx.get("camera", ""), {}
        for aid, spec in specs.items():
            st = self.state.setdefault((cam, aid), {"streak": 0, "miss": 0, "last": 0.0, "armed": True})
            need = spec.get("min_frames", 1)
            if aid not in hits:
                st["miss"] += 1
                if st["miss"] >= min(GAP_BREAK, need):
                    if 2 <= st["streak"] < need:
                        short.setdefault((st["streak"], need), []).append(aid)
                    st["streak"], st["armed"] = 0, True
                continue
            st["miss"] = 0
            st["streak"] += 1
            if st["streak"] < need or (spec.get("once", True) and not st["armed"]):
                continue
            if now - st["last"] < spec.get("cooldown_s", 30):
                continue
            st["last"], st["armed"] = now, False
            job = {**ctx, "rules": hits[aid], "frame": ctx["frame"].copy() if spec["type"] == "snapshot" else None}
            try:
                self.jobs.put_nowait((aid, spec, job))
            except queue.Full:
                self.recent.appendleft({"ts": ctx["ts"], "camera": cam, "action": aid, "type": spec["type"], "rules": hits[aid],
                                        "ok": False, "detail": "skipped: too many actions waiting"})
                say(f"{tag(cam)}✕ {aid} skipped: too many actions waiting", always=True)
        for (got, need), aids in sorted(short.items()):
            say(f"{tag(cam)}· {', '.join(aids)} didn't fire: the rule matched {got} frames, "
                f"{'it needs' if len(aids) == 1 else 'they need'} {need} (min_frames)")

    def _work(self):
        while True:
            aid, spec, ctx = self.jobs.get()
            cam = ctx.get("camera", "")
            entry = {"ts": ctx["ts"], "camera": cam, "action": aid, "type": spec["type"], "rules": ctx["rules"], "ok": True, "detail": ""}
            try:
                entry["detail"] = getattr(self, f"_{spec['type']}")(aid, spec, ctx)
                where = {"snapshot": lambda d: shown(self.root / "snapshots" / d), "log": lambda d: shown(self.root / d)}.get(spec["type"], str)
                say(f"{tag(cam)}{self.ICONS.get(spec['type'], '•')} {aid} ({spec['type']}): {where(entry['detail'])}")
            except Exception as exc:
                entry["ok"], entry["detail"] = False, f"{type(exc).__name__}: {exc}"
                say(f"{tag(cam)}✕ {aid} ({spec['type']}) failed: {entry['detail']}", always=True)
            self.recent.appendleft(entry)

    @staticmethod
    def record(aid: str, ctx: dict) -> dict:
        return {"action": aid, "camera": ctx.get("camera", ""), "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ctx["ts"])),
                "ts": ctx["ts"], "tick": ctx["tick"], "headline": ctx["headline"], "description": ctx.get("description", ""),
                "outcomes": ctx["outcomes"], "rules": ctx["rules"], "answers": ctx["answers"]}

    def _snapshot(self, aid, spec, ctx) -> str:
        folder = self.root / "snapshots" / aid
        folder.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S", time.localtime(ctx["ts"])) + f"-{ctx['tick']}" + (f"-{ctx['camera']}" if ctx.get("camera") else "")
        ok, jpeg = cv2.imencode(".jpg", ctx["frame"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("could not encode the frame")
        (folder / f"{stem}.jpg").write_bytes(jpeg.tobytes())
        (folder / f"{stem}.json").write_text(json.dumps(self.record(aid, ctx), indent=2) + "\n")
        return f"{aid}/{stem}.jpg"

    def _log(self, aid, spec, ctx) -> str:
        return self.recorder.write(Recorder.row("action", aid, ctx, note=", ".join(ctx["rules"])))

    def _webhook(self, aid, spec, ctx) -> str:
        request = urllib.request.Request(spec["url"], data=json.dumps(self.record(aid, ctx)).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "User-Agent": "Argus"})
        with urllib.request.urlopen(request, timeout=5) as response:
            return f"HTTP {response.status} from {urlsplit(spec['url']).hostname}"  # never echo the url: it may hold a token

    def _notify(self, aid, spec, ctx) -> str:
        exe = shutil.which("notify-send")
        if not exe:
            raise RuntimeError("notify-send is not installed")
        message = spec.get("message") or ctx.get("description") or ctx["headline"]
        title = f"Argus · {ctx['camera']}" if SHOW_NAMES and ctx.get("camera") else "Argus"
        subprocess.run([exe, "--app-name=Argus", title, message], timeout=5, check=True)
        return message


# ----------------------------------------------------------------------------- engine
class Watch:
    """One camera and what Argus knows about it. Every watch shares the engine's Clef and tree."""

    def __init__(self, name: str, source: str):
        self.name, self.camera = name, Camera(source, name)
        self.n, self.tick, self.jpeg, self.image = 0, None, None, None
        self.history: dict[str, deque] = {}
        self.events: deque = deque(maxlen=50)
        self.stable, self.candidate, self.streak = None, None, 0
        self.error, self.last_ts, self.due = None, 0.0, 0.0

    def clear(self):
        self.tick, self.jpeg, self.image = None, None, None
        self.history.clear()
        self.stable, self.candidate, self.streak = None, None, 0


class Engine(threading.Thread):
    def __init__(self, cfg: dict, sources: list[tuple[str, str]], cfg_path: Path, tree_path: Path | None = None,
                 out_dir: Path | None = None):
        super().__init__(daemon=True)
        global SHOW_NAMES
        self.cfg, self.cfg_path = cfg, cfg_path
        self.watches = {name: Watch(name, source) for name, source in (sources or [("camera", "")])}
        SHOW_NAMES = len(self.watches) > 1
        self.tree_path = Path(tree_path or HERE / "tree.json")
        self.lock = threading.Lock()  # guards everything the dashboard reads
        self.gpu = threading.Lock()   # one Clef call at a time
        self.clef = None
        self.model = {"status": "loading", "detail": "", "load_s": None}
        self.paused = False
        self.interval_s, self.frame_width = float(cfg["interval_s"]), int(cfg["frame_width"])
        self.tree, self.tree_text, self.tree_error = None, "", None
        self.tree_mtime, self.tree_version, self.said_error = None, 0, None
        self.out_dir = Path(out_dir or HERE)   # logs/ and snapshots/ go here
        self.recorder = Recorder(self.out_dir)
        self.actions = Actions(self.out_dir, self.recorder)
        self.test_camera, self.test_used = None, 0.0

    @property
    def camera(self) -> Camera:   # the first camera, for callers that only know one
        return next(iter(self.watches.values())).camera

    def watch(self, name: str | None = None) -> Watch:
        if not name:
            return next(iter(self.watches.values()))
        if name not in self.watches:
            raise KeyError(name)
        return self.watches[name]

    def _tree_problem(self, text: str | None):
        if text and text != self.said_error:
            say(f"✕ {self.tree_path}: {text}" + (" (still running the last good tree)" if self.tree else ""), always=True)
        self.said_error = text

    def reload_tree(self):
        try:
            mtime = self.tree_path.stat().st_mtime_ns
        except OSError:
            self.tree_error = f"{self.tree_path.name} is missing"
            self._tree_problem(self.tree_error)
            return
        if mtime == self.tree_mtime:
            return
        text = self.tree_path.read_text()
        with self.lock:
            self.tree_mtime, self.tree_text = mtime, text
            try:
                tree = json.loads(text)
                validate_tree(tree)
            except ValueError as exc:  # keep running the last good tree
                self.tree_error = str(exc)
                self._tree_problem(self.tree_error)
                return
            first = self.tree is None
            self.tree, self.tree_error = tree, None
            self.tree_version += 1
            self.actions.reset()
            self.recorder.reset("tree changed")
            self.recorder.configure(tree.get("record"))
            for w in self.watches.values():
                w.history.clear()
        self._tree_problem(None)
        if not first:
            say(f"Tree reloaded: {self.tree_path} ({len(tree['nodes'])} nodes)", always=True)

    def save_tree(self, text: str):
        validate_tree(json.loads(text))
        tmp = self.tree_path.with_suffix(".json.tmp")
        tmp.write_text(text if text.endswith("\n") else text + "\n")
        os.replace(tmp, self.tree_path)
        self.reload_tree()

    def set_source(self, source: str, name: str | None = None):
        """Switch one camera's source without reloading the model, and remember the cameras for the next start."""
        w = self.watch(name)
        old, w.camera = w.camera, Camera(source, w.name)
        old.stop()
        w.camera.start()
        self.recorder.reset("camera changed", w.name)
        self.actions.reset(w.name)
        with self.lock:
            w.clear()
        saved = {key: self.cfg[key] for key in DEFAULTS if key != "source"}
        saved["sources"] = [{"name": x.name, "source": x.camera.source} for x in self.watches.values()]
        tmp = self.cfg_path.with_suffix(".json.tmp")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:  # it holds camera passwords
            json.dump(saved, handle, indent=2)
            handle.write("\n")
        os.replace(tmp, self.cfg_path)

    def ask(self, state, questions: dict, image):
        from clef_client import ask
        started = time.perf_counter()
        with self.gpu:
            response = ask(self.clef, state, questions, images=[image], full=True)
        return response, round((time.perf_counter() - started) * 1000, 1)

    def walk(self, tree: dict, image):
        nodes = tree["nodes"]
        answers, steps, outcomes, hits = {}, [], [], {}
        queue, seen = [tree["root"]], set()
        while queue and len(steps) < MAX_STEPS:
            nid = queue.pop(0)
            if nid in seen:
                continue
            seen.add(nid)
            node = nodes[nid]
            step = {"node": nid, "answers": {}, "ms": 0.0, "tokens": 0, "taken": []}
            if node.get("questions"):
                state = {"task": node.get("state") or tree.get("state") or DEFAULT_STATE}
                response, step["ms"] = self.ask(state, node["questions"], image)
                step["answers"], step["tokens"] = response["answers"], response["usage"]["input_tokens"]
                answers.update({(nid, qid): answer for qid, answer in response["answers"].items()})
            branches = node.get("branches") or []
            taken = [i for i, b in enumerate(branches) if "when" in b and holds(b["when"], nid, nodes, answers)]
            if not taken:  # else
                taken = [i for i, b in enumerate(branches) if "when" not in b][:1]
            if node.get("follow") != "all":
                taken = taken[:1]
            step["taken"] = taken
            for i in taken:
                for aid in branches[i].get("actions") or []:
                    hits.setdefault(aid, []).append(f"{nid} › {f'rule {i + 1}' if 'when' in branches[i] else 'otherwise'}")
            labels = [branches[i]["outcome"] for i in taken if "outcome" in branches[i]]
            onward = [branches[i]["goto"] for i in taken if "goto" in branches[i]]
            if not labels and not onward and node.get("outcome"):
                labels = [node["outcome"]]
            outcomes += labels
            queue += onward
            steps.append(step)
        return steps, outcomes, hits

    def prepare(self, frame):
        """Shrink to the analysis width; returns the small BGR frame and the PIL image Clef sees."""
        height, width = frame.shape[:2]
        if width > self.frame_width:
            size = (self.frame_width, round(height * self.frame_width / width))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        return frame, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def test(self, tree: dict, frame) -> dict:
        """Run any (unsaved) tree on one frame. Actions are only reported, never run."""
        frame, image = self.prepare(frame)
        started = time.perf_counter()
        steps, outcomes, hits = self.walk(tree, image)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return {"ms": round((time.perf_counter() - started) * 1000, 1), "size": [frame.shape[1], frame.shape[0]],
                "calls": sum(1 for s in steps if s["answers"]), "questions": sum(len(s["answers"]) for s in steps),
                "tokens": sum(s["tokens"] for s in steps), "steps": steps, "outcomes": outcomes,
                "headline": " · ".join(outcomes) or "No outcome", "description": describe(tree, steps), "hits": hits,
                "frame": base64.b64encode(jpeg.tobytes()).decode() if ok else None}

    def set_test_source(self, source: str):
        old, self.test_camera = self.test_camera, Camera(source, "test")
        self.test_camera.start()
        self.test_used = time.time()
        if old:
            old.stop()

    def stop_test_source(self):
        camera, self.test_camera = self.test_camera, None
        if camera:
            camera.stop()

    def analyse(self, w: Watch, camera: Camera, frame, ts: float):
        original = frame
        frame, image = self.prepare(frame)
        tree, started = self.tree, time.perf_counter()
        steps, outcomes, hits = self.walk(tree, image)
        ms = round((time.perf_counter() - started) * 1000, 1)
        jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg["jpeg_quality"])])[1].tobytes()
        headline = " · ".join(outcomes) or "No outcome"
        description = describe(tree, steps)
        seen = {f"{s['node']}.{qid}": value(a) for s in steps for qid, a in s["answers"].items() if a["type"] != "choice"}
        changed = None
        with self.lock:
            if tree is not self.tree or camera is not w.camera:  # changed mid-walk; drop this result
                return
            w.n += 1
            w.jpeg, w.image = jpeg, image
            w.tick = {
                "id": w.n, "ts": ts, "ms": ms, "size": [frame.shape[1], frame.shape[0]],
                "calls": sum(1 for s in steps if s["answers"]),
                "questions": sum(len(s["answers"]) for s in steps),
                "tokens": sum(s["tokens"] for s in steps),
                "steps": steps, "outcomes": outcomes, "headline": headline, "description": description, "actions": sorted(hits),
            }
            tick_id = w.n
            for key in set(w.history) | set(seen):
                w.history.setdefault(key, deque(maxlen=HISTORY)).append(seen.get(key))
            w.candidate, w.streak = headline, w.streak + 1 if headline == w.candidate else 1
            if w.streak >= int(self.cfg["stable_ticks"]) and headline != w.stable:
                w.events.appendleft({"ts": ts, "tick": w.n, "from": w.stable, "to": headline})
                w.stable = changed = headline
        if changed:
            same = description.rstrip(".").casefold() == headline.casefold()
            say(f"{tag(w.name)}▶ {headline}" + (f" — {description}" if description and not same else ""))
        answers = {f"{s['node']}.{qid}": (round(v, 3) if isinstance(v := value(a), float) else v)
                   for s in steps for qid, a in s["answers"].items()}
        ctx = {"ts": ts, "tick": tick_id, "camera": w.name, "headline": headline, "description": description,
               "outcomes": outcomes, "answers": answers}
        self.actions.update(tree.get("actions") or {}, hits, {**ctx, "frame": original})
        self.recorder.observe(tree.get("record"), outcomes, ctx)

    def wait_for_gpu(self) -> None:
        """Block until the GPU has room for Clef, saying who holds it meanwhile."""
        said, said_at = None, 0.0
        while True:
            mem = gpu_memory()
            if mem is None or mem["free_mb"] >= CLEF_NEEDS_MB:
                if said:
                    say("✓ The GPU has room now.", always=True)
                return
            reason = (f"Waiting for GPU memory: Clef needs about {CLEF_NEEDS_MB / 1000:.0f} GB and "
                      f"{mem['free_mb'] / 1024:.1f} of {mem['total_mb'] / 1024:.0f} GB is free; {gpu_users(mem)}.")
            self.model = {"status": "waiting", "detail": reason, "load_s": None}
            who = [o["pid"] for o in mem["others"]]
            if who != said or time.time() - said_at >= GPU_WAIT_SAY_S:
                say("… " + reason + (" Checking every 5 s." if said is None else ""), always=True)
                said, said_at = who, time.time()
            time.sleep(5)

    def load_clef(self) -> bool:
        from clef_client import load
        while True:
            self.wait_for_gpu()
            self.model = {"status": "loading", "detail": "", "load_s": None}
            say("Loading Clef onto the GPU…", always=True)
            try:
                started = time.perf_counter()
                self.clef = load()
                self.model = {"status": "ready", "detail": self.clef["name"], "load_s": round(time.perf_counter() - started, 1)}
                return True
            except Exception as exc:
                if not is_oom(exc):
                    self.model = {"status": "error", "detail": f"{type(exc).__name__}: {exc}", "load_s": None}
                    say(f"✕ Clef failed to load: {self.model['detail']}", always=True)
                    return False
                self.clef = None
                free_cuda()
                say(f"✕ The GPU ran out of memory while Clef was loading; {gpu_users(gpu_memory())}. "
                    "Waiting, then trying again.", always=True)
                time.sleep(5)

    def run(self):
        self.reload_tree()
        if not self.load_clef():
            return
        n = len(self.watches)
        say(f"Clef ready in {self.model['load_s']} s. " + ("The live loop is paused." if self.paused else
            f"Watching {n} camera{'s' if n > 1 else ''}, {'each ' if n > 1 else ''}at most once every {self.interval_s:g} s."), always=True)
        while True:
            self.reload_tree()
            if self.test_camera and time.time() - self.test_used > TEST_IDLE_S:
                self.stop_test_source()
            if self.paused or self.tree is None:
                time.sleep(0.05)
                continue
            now, pick = time.time(), None
            for w in list(self.watches.values()):   # round robin: the camera that has waited longest goes next
                frame, ts = w.camera.newest()
                if frame is None or ts == w.last_ts or now < w.due:
                    continue
                if pick is None or w.due < pick[0].due:
                    pick = (w, w.camera, frame, ts)
            if pick is None:
                time.sleep(0.02)
                continue
            w, camera, frame, ts = pick
            w.last_ts, w.due = ts, now + self.interval_s
            try:
                self.analyse(w, camera, frame, ts)
                if w.error:
                    say(f"{tag(w.name)}✓ Analysing frames again.", always=True)
                w.error = None
            except Exception as exc:
                if is_oom(exc):
                    free_cuda()
                    mem = gpu_memory()
                    problem = "GPU out of memory" + (f" ({mem['free_mb'] / 1024:.1f} GB free; {gpu_users(mem)})" if mem else "")
                    if (w.error or "").split(" (")[0] != "GPU out of memory":
                        say(f"{tag(w.name)}✕ {problem}. Skipping frames until there is room.", always=True)
                    w.error, w.due = problem, now + 5.0
                    continue
                problem = f"{type(exc).__name__}: {exc}"
                if problem != w.error:
                    say(f"{tag(w.name)}✕ analysing a frame failed: {problem}", always=True)
                w.error, w.due = problem, now + max(1.0, self.interval_s)

    def snapshot(self, name: str | None = None) -> dict:
        w = self.watch(name)
        camera = w.camera
        with self.lock:
            return {
                "model": self.model,
                "camera": {"name": w.name, "status": camera.status, "source": camera.label, "fps": camera.fps, "size": camera.size},
                "cameras": [{"name": x.name, "status": x.camera.status, "source": x.camera.label, "fps": x.camera.fps,
                             "headline": x.stable or (x.tick or {}).get("headline"), "description": (x.tick or {}).get("description"),
                             "ts": (x.tick or {}).get("ts")} for x in self.watches.values()],
                "loop": {"paused": self.paused, "interval_s": self.interval_s, "frame_width": self.frame_width,
                         "stable_ticks": int(self.cfg["stable_ticks"]), "error": w.error},
                "tick": w.tick, "stable": w.stable,
                "history": {key: list(values) for key, values in w.history.items()},
                "events": list(w.events), "actions": list(self.actions.recent),
                "record": self.recorder.status((self.tree or {}).get("record")),
                "tree": self.tree, "tree_text": self.tree_text, "tree_file": str(self.tree_path),
                "tree_version": self.tree_version, "tree_error": self.tree_error,
            }


# ----------------------------------------------------------------------------- http
def build_app(engine: Engine, port: int) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if request.headers.get("host") not in hosts:  # the frames are of a private room
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        return await call_next(request)

    @app.get("/")
    def dashboard():
        return FileResponse(HERE / "dashboard.html", headers={"Cache-Control": "no-store"})

    def watch(name):
        try:
            return engine.watch(name)
        except KeyError:
            raise HTTPException(404, f"no camera named {str(name)[:40]!r}")

    @app.get("/api/state")
    def state(cam: str | None = None):
        watch(cam)
        return engine.snapshot(cam)

    @app.get("/api/frame.jpg")
    def frame(cam: str | None = None):
        jpeg = watch(cam).jpeg
        if jpeg is None:
            raise HTTPException(404, "no frame analysed yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/test")
    def test(body: dict):
        """Run the tree in the request (saved or not) on one frame; used by the tree builder's Test panel."""
        tree = body.get("tree")
        try:
            validate_tree(tree)
        except ValueError as exc:
            raise HTTPException(400, f"the tree has a problem: {exc}")
        if engine.clef is None:
            raise HTTPException(409, f"Clef is not ready yet ({engine.model['status']})")
        source = body.get("source", "live")
        if source == "image":
            data = body.get("image")
            if not isinstance(data, str) or not data:
                raise HTTPException(400, "send the image as base64")
            if len(data) > MAX_TEST_IMAGE:
                raise HTTPException(413, "that image is too large (20 MB at most)")
            try:
                raw = base64.b64decode(data.split(",", 1)[-1])
            except (binascii.Error, ValueError):
                raise HTTPException(400, "the image was not valid base64")
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise HTTPException(400, "that file is not an image OpenCV can read")
        elif source == "test":
            camera = engine.test_camera
            if camera is None:
                raise HTTPException(409, "connect a test source first")
            engine.test_used = time.time()
            frame, _ = camera.newest()
            if frame is None:
                raise HTTPException(409, f"no frame from the test source yet ({camera.status})")
        else:
            camera = watch(body.get("cam")).camera
            frame, _ = camera.newest()
            if frame is None:
                raise HTTPException(409, f"Argus's camera {camera.name} has no frame yet ({camera.status})")
        try:
            return engine.test(tree, frame)
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")

    @app.post("/api/test/source")
    def test_source(body: dict):
        text = str(body.get("source", "")).strip()
        if len(text) > 500:
            raise HTTPException(400, "that address is too long")
        try:
            check_source(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        engine.set_test_source(text)
        return {"ok": True, "source": engine.test_camera.label}

    @app.post("/api/test/stop")
    def test_stop():
        engine.stop_test_source()
        return {"ok": True}

    @app.get("/api/test/status")
    def test_status():
        info = lambda cam: None if cam is None else {"name": cam.name, "status": cam.status, "source": cam.label, "fps": cam.fps, "size": cam.size}
        return {"model": engine.model, "paused": engine.paused, "live": info(engine.camera), "test": info(engine.test_camera),
                "cameras": [info(w.camera) for w in engine.watches.values()]}

    @app.get("/api/events.csv")
    def events_csv(days: float = 1.0):
        """The event log's recent rows as one CSV, whatever format it is kept in."""
        rows = engine.recorder.read(min(max(days, 0.01), 3660))
        buf = io.StringIO()
        out = csv.writer(buf)
        out.writerow(Recorder.FIELDS)
        out.writerows(Recorder.cells(r) for r in rows)
        name = f"argus-events-{time.strftime('%Y%m%d-%H%M')}.csv"
        return Response("\ufeff" + buf.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.get("/api/snapshots/{aid}/{name}")
    def snapshot_file(aid: str, name: str):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", aid) or not re.fullmatch(r"\d{8}-\d{6}-\d+(-[A-Za-z0-9_-]{1,32})?\.(jpg|json)", name):
            raise HTTPException(404, "no such snapshot")
        path = engine.out_dir / "snapshots" / aid / name
        if not path.is_file():
            raise HTTPException(404, "no such snapshot")
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.post("/api/control")
    def control(body: dict):
        if isinstance(body.get("paused"), bool):
            engine.paused = body["paused"]
        if isinstance(body.get("interval_s"), (int, float)):
            engine.interval_s = min(30.0, max(0.0, float(body["interval_s"])))
        if isinstance(body.get("frame_width"), int):
            engine.frame_width = min(1920, max(256, body["frame_width"]))
        return {"ok": True}

    @app.post("/api/source")
    def source(body: dict):
        text = str(body.get("source", "")).strip()
        if len(text) > 500:
            raise HTTPException(400, "that address is too long")
        try:
            check_source(text)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        w = watch(body.get("cam"))
        engine.set_source(text, w.name)
        return {"ok": True, "source": w.camera.label, "cam": w.name}

    @app.post("/api/ask")
    def ask(body: dict):
        """Ask one extra question about the frame currently on the dashboard."""
        question = {key: body[key] for key in ("type", "instructions", "criteria") if body.get(key)}
        instructions = question.get("instructions")
        if not isinstance(instructions, str) or not 0 < len(instructions) <= 500:
            raise HTTPException(400, "write a question of up to 500 characters")
        try:
            check_question("question", question)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        w = watch(body.get("cam"))
        with engine.lock:
            image, tick = w.image, w.tick
        if engine.clef is None or image is None:
            raise HTTPException(409, "no analysed frame yet")
        try:
            response, ms = engine.ask({"task": (engine.tree or {}).get("state") or DEFAULT_STATE}, {"answer": question}, image)
        except Exception as exc:
            raise HTTPException(500, f"{type(exc).__name__}: {exc}")
        return {"answer": response["answers"]["answer"], "ms": ms, "tokens": response["usage"]["input_tokens"],
                "tick": tick["id"], "question": question}

    @app.post("/api/tree")
    def tree(body: dict):
        try:
            engine.save_tree(str(body.get("text", "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        return {"ok": True, "version": engine.tree_version}

    return app


def parse_sources(items: list[str]) -> list[list]:
    """[NAME=]SOURCE items -> [[name or None, source], ...]"""
    out = []
    for item in items:
        m = re.fullmatch(r"([A-Za-z0-9_-]{1,32})\s*=\s*(\S.*)", item.strip())
        out.append([m.group(1), m.group(2).strip()] if m else [None, item.strip()])
    return out


def read_sources_file(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def main():
    global QUIET, LOG_FILE
    parser = argparse.ArgumentParser(
        prog="argus", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Run a Clef decision tree on one or more cameras. It prints what it sees; the dashboard is optional.",
        epilog=f"""examples:
  argus --source rtsp://user:pass@192.168.1.50:554/stream
  argus --tree ~/Downloads/tree.json -s door=rtsp://... -s yard=rtsp://...
  argus --sources ~/cameras.txt --no-dashboard

a sources file has one camera per line, "name = address" or just the address; # starts a comment.
the event log and snapshots go to {shown(HERE / 'logs')} and {shown(HERE / 'snapshots')}, or under --path DIR.""")
    parser.add_argument("-t", "--tree", default=str(HERE / "tree.json"), metavar="FILE",
                        help=f"the tree to run, as exported by the builder (default: {shown(HERE / 'tree.json')})")
    parser.add_argument("-s", "--source", action="append", default=[], metavar="[NAME=]SOURCE",
                        help="a camera: rtsp:// or http:// address, webcam number or video file. Repeat it for more cameras")
    parser.add_argument("--sources", metavar="FILE", help="read the cameras from a file, one per line")
    parser.add_argument("--path", metavar="DIR", help=f"save the event log and snapshots under DIR/logs and DIR/snapshots (default: {shown(HERE)})")
    parser.add_argument("--interval", type=float, metavar="SECONDS", help="analyse each camera at most this often (default 1)")
    parser.add_argument("--width", type=int, metavar="PX", help="resize frames to this width before analysis (default 896)")
    parser.add_argument("--no-dashboard", action="store_true", help="don't serve the web dashboard")
    parser.add_argument("--port", type=int, help="dashboard port (default 8765)")
    parser.add_argument("-q", "--quiet", action="store_true", help="only print startup lines and problems")
    parser.add_argument("--config", default=str(HERE / "config.json"), help=argparse.SUPPRESS)
    parser.add_argument("--paused", action="store_true", help=argparse.SUPPRESS)  # the tree builder's test mode
    args = parser.parse_args()
    QUIET = args.quiet

    cfg = dict(DEFAULTS)
    if Path(args.config).is_file():
        cfg.update(json.loads(Path(args.config).read_text()))
    cfg.update({key: val for key, val in (("port", args.port), ("interval_s", args.interval), ("frame_width", args.width)) if val is not None})
    if cfg["interval_s"] < 0 or not 256 <= int(cfg["frame_width"]) <= 4096:
        parser.error("--interval must be 0 or more and --width from 256 to 4096")

    items = list(args.source)
    if args.sources:
        path = Path(args.sources).expanduser()
        if not path.is_file():
            parser.error(f"no sources file at {path}")
        items += read_sources_file(path)
    if items:
        sources, saved = parse_sources(items), False
    else:  # the cameras saved from the dashboard
        sources = [[c.get("name"), str(c.get("source", ""))] for c in cfg.get("sources") or [] if isinstance(c, dict)]
        if not sources and cfg.get("source") and cfg["source"] != PLACEHOLDER:
            sources = [[None, str(cfg["source"])]]
        saved = True
    for i, entry in enumerate(sources, 1):
        entry[0] = entry[0] or ("camera" if len(sources) == 1 else f"cam{i}")
        if not NAME_RE.fullmatch(entry[0]):
            parser.error(f"camera {i}: names use letters, numbers, _ or - (at most 32)")
        try:
            check_source(entry[1])
        except ValueError as exc:
            parser.error(f"camera {i} ({entry[0]}): {exc}")   # never echo the address: it may hold a password
    names = [name for name, _ in sources]
    if len(set(names)) != len(names):
        parser.error("two cameras have the same name; give them names with NAME=SOURCE")
    if not sources and args.no_dashboard and not args.paused:
        parser.error("give a camera with --source (or --sources FILE)")

    out_dir = Path(args.path).expanduser().resolve() if args.path else HERE
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"can't use {out_dir} for logs and snapshots: {exc.strerror}")
    if not os.access(out_dir, os.W_OK):
        parser.error(f"can't write to {out_dir}; pick another --path")
    (out_dir / "logs").mkdir(exist_ok=True)
    LOG_FILE = out_dir / "logs" / "argus.log"

    tree_path = Path(args.tree).expanduser().resolve()
    if not args.paused:   # fail now rather than after the model loads
        if not tree_path.is_file():
            example = HERE / "tree.front-door.json"
            parser.error(f"no tree at {tree_path}. Make one in the builder (Compile & export → Save to Argus) and pass it with --tree"
                         + (f", or start from the example: --tree {shown(example)}" if example.is_file() else ""))
        try:
            check = json.loads(tree_path.read_text())
            validate_tree(check)
        except ValueError as exc:
            parser.error(f"{tree_path} has a problem: {exc}")

    engine = Engine(cfg, [tuple(x) for x in sources], Path(args.config), tree_path, out_dir)
    engine.paused = args.paused
    port = int(cfg["port"])
    print("Argus", flush=True)
    if not args.paused:
        rec = check.get("record") or {}
        logged = len(rec.get("outcomes") or {})
        print(f"  tree       {tree_path} ({len(check['nodes'])} nodes"
              + (f"; logs {logged} result{'s' if logged != 1 else ''} as {rec.get('format', 'csv')}" if logged else "") + ")")
    print("  cameras    " + (", ".join(f"{w.name}: {w.camera.label}" for w in engine.watches.values() if w.camera.configured)
                             or "none yet: pass --source, or set one on the dashboard")
          + (" (saved ones from config.json)" if saved and sources else ""))
    print(f"  pace       {'each camera ' if len(engine.watches) > 1 else ''}at most once every {engine.interval_s:g} s, frames resized to {engine.frame_width} px")
    print(f"  saves to   {shown(out_dir / 'logs')} and {shown(out_dir / 'snapshots')}")
    print(f"  messages   also kept in {shown(LOG_FILE)}")
    print(f"  dashboard  {'off' if args.no_dashboard else f'http://127.0.0.1:{port} (optional)'}")
    print("  Ctrl+C stops it.", flush=True)

    for w in engine.watches.values():
        w.camera.start()
    engine.start()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # so `kill` closes open log entries too (uvicorn re-raises it)
    try:
        if args.no_dashboard:
            while engine.model["status"] != "error":
                time.sleep(0.5)
            sys.exit(1)
        uvicorn.run(build_app(engine, port), host="127.0.0.1", port=port, log_level="warning")
    except KeyboardInterrupt:
        pass
    finally:
        engine.recorder.reset("Argus stopped")
        engine.recorder.flush()
        say("Stopped.", always=True)


if __name__ == "__main__":
    main()
