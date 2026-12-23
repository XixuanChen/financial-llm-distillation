"""Crash-safe local state and write-once prediction caches."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import threading
import time
import uuid

from .environment import ROOT, digest, write


def load(path, default=None):
    return json.loads(path.read_bytes()) if path.exists() else default


def key(*inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def gpu():
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.free",
                            "--format=csv,noheader,nounits", "-i", "0"],
                           capture_output=True, text=True, timeout=6, check=True)
        return dict(zip(("percent", "used_mib", "free_mib"), map(int, p.stdout.split(","))))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Busy(Exception):
    pass


class Pause(Exception):
    pass


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Busy() from None
        yield  # Closing the file also releases the lock after an unexpected exit.


def active(root):
    try:
        with lock(root / "worker.lock"), lock(root / "child.lock"):
            return False
    except Busy:
        return True


class Store:
    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.path = root / "control.sqlite"
        with self.db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
                CREATE TABLE IF NOT EXISTS stages(
                   name TEXT PRIMARY KEY, fp TEXT, status TEXT, result TEXT, hash TEXT, seconds REAL);
                CREATE TABLE IF NOT EXISTS events(t TEXT, name TEXT, state TEXT, detail TEXT);
            """)
            db.execute("INSERT OR IGNORE INTO meta VALUES ('run_id',?)", (json.dumps(uuid.uuid4().hex),))

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.path, timeout=20)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def set(self, **fields):
        with self.db() as db:
            db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)",
                           [(k, json.dumps(v, allow_nan=False)) for k, v in fields.items()])

    def info(self):
        with self.db() as db:
            return {k: json.loads(v) for k, v in db.execute("SELECT * FROM meta")}

    def event(self, name, state, detail=""):
        with self.db() as db:
            db.execute("INSERT INTO events VALUES (?,?,?,?)", (utc(), name, state, detail))

    def plan(self, names):
        with self.db() as db:
            db.executemany("INSERT OR IGNORE INTO stages VALUES (?, '', 'pending', '', '', 0)",
                           [(n,) for n in names])

    def records(self):
        with self.db() as db:
            return {name: dict(fp=fp, status=status, path=path, sha=sha, seconds=seconds)
                    for name, fp, status, path, sha, seconds in db.execute("SELECT * FROM stages")}

    def valid(self, name, fp):
        item = self.records().get(name)
        if item and item["status"] == "verified" and item["fp"] == fp:
            result = Path(item["path"])
            if result.is_file() and digest(result) == item["sha"]:
                return load(result)
        return None

    def mark(self, name, fp, status, path=None, elapsed=0):
        assert status in ("running", "blocked", "failed", "verified", "pending")
        with self.db() as db:
            db.execute("""INSERT INTO stages VALUES (?,?,?,?,?,?)
                          ON CONFLICT(name) DO UPDATE SET fp=excluded.fp,status=excluded.status,
                          result=excluded.result,hash=excluded.hash,
                          seconds=(CASE WHEN fp=excluded.fp THEN seconds ELSE 0 END)+excluded.seconds""",
                       (name, fp, status, str(path or ""), digest(path) if path else "", elapsed))
        self.event(name, status)

    def progress(self, done, total, **more):
        self.set(completed=done, remaining=total-done, **more)
        self.boundary()

    def boundary(self):
        if (self.root/"pause").exists():
            raise Pause()

    def snapshot(self, check=False):
        meta = self.info()
        result = {k: meta.get(k) for k in
                  ("run_id", "state", "stage", "heartbeat", "completed", "remaining", "step",
                   "best", "epoch", "validation_position", "last_error", "publication", "eta_seconds")}
        result["gpu"] = gpu()
        result["stages"] = {n: v["status"] for n, v in self.records().items()}
        result["last_remote"] = load(ROOT/"published.json")
        if check:
            result["process_active"] = active(self.root)
            if result["state"] == "running" and not result["process_active"]:
                result["state"] = "interrupted"
        return result

    @contextmanager
    def heartbeat(self):
        stop = threading.Event()

        def pulse():
            self.set(heartbeat=utc())
            write(self.root / "status.json", self.snapshot())

        def background():
            while not stop.wait(20):
                pulse()
        pulse()
        thread = threading.Thread(target=background, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            pulse()


class Cache:
    """A separate database per split, protocol and model. Commit one inference at a time."""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=20)
        self.conn.execute("CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, fp TEXT, data TEXT, hash TEXT)")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.conn.close()

    def put(self, row, policy, data):
        fp = key(row["id"], row["split"], row["prompt"], policy)
        with self.conn:
            self.conn.execute("INSERT INTO predictions VALUES (?,?,?,?)",
                              (row["id"], fp, json.dumps(data, allow_nan=False), key(fp, data)))

    def get(self, row, policy):
        found = self.conn.execute("SELECT fp,data,hash FROM predictions WHERE id=?", (row["id"],)).fetchone()
        if found is None:
            return None
        fp, text, sha = found
        data = json.loads(text)
        if fp != key(row["id"], row["split"], row["prompt"], policy) or sha != key(fp, data):
            raise ValueError("Invalid prediction cache")
        return data
