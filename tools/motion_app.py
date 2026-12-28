"""Local server for the motion UI (tools/motion-ui).

It serves the built app from tools/motion-ui/dist, runs `bcno-apf motion` on an
uploaded MIDI or MusicXML/MXL file and serves the resulting CSV. It listens on
127.0.0.1 only. The notes returned for a score are the ones the motion command
itself used (`--notes-json`), so audio and motion share one parser and clock.
"""
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "tools" / "motion-ui" / "dist"
PORT = 8765
# Same bound as the score reader's MusicXML/MXL entry limit (64 MiB).
MAX_UPLOAD = 64 * 1024 * 1024
MAX_JOBS = 2
RUN_TIMEOUT = 300
# Every socket read (request line, headers, upload body) must make progress
# within this many seconds, so a stalled client cannot hold a run slot.
SOCKET_TIMEOUT = 30
# Finished CSVs are kept for the viewer to fetch, then pruned.
KEEP_OUTPUTS = 8
OUTPUT_TTL = 3600
OUTPUT_NAME = re.compile(r"output_[0-9a-f]{32}\.csv")
INPUT_SUFFIXES = (".mid", ".midi", ".xml", ".musicxml", ".mxl")
SCORE_SUFFIXES = (".xml", ".musicxml", ".mxl")
CONTENT_TYPES = {
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

JOBS = threading.BoundedSemaphore(MAX_JOBS)


def binary():
    """The bcno-apf release binary (BCNO_BIN overrides)."""
    env = os.environ.get("BCNO_BIN")
    if env:
        return Path(env)
    base = ROOT / "target" / "release" / "bcno-apf"
    exe = base.with_suffix(".exe")
    return exe if exe.is_file() else base


def static_file(dist, url_path):
    """A file under dist for a URL path, or None if it is outside dist or missing."""
    rel = url_path.lstrip("/")
    if not rel or "\x00" in rel:
        return None
    root = Path(dist).resolve()
    try:
        target = (root / rel).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if not target.is_relative_to(root) or not target.is_file():
        return None
    return target


def output_file(output_dir, name):
    """A generated output CSV by its exact name, or None.

    The file must be a regular file directly in output_dir: a symlink, or a
    name that resolves elsewhere, is refused.
    """
    if not OUTPUT_NAME.fullmatch(name):
        return None
    root = Path(output_dir).resolve()
    target = root / name
    try:
        if target.is_symlink() or not target.is_file():
            return None
        if target.resolve().parent != root:
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return target


def upload_length(header):
    """The request body length, or an (HTTP status, message) error."""
    if header is None:
        return None, (411, "Content-Length is required")
    try:
        length = int(header)
    except ValueError:
        return None, (400, "invalid Content-Length")
    if length <= 0:
        return None, (400, "empty upload")
    if length > MAX_UPLOAD:
        return None, (413, f"upload exceeds {MAX_UPLOAD} bytes")
    return length, None


def input_suffix(filename):
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in INPUT_SUFFIXES else ".mid"


def prune_outputs(output_dir, keep=KEEP_OUTPUTS, ttl=OUTPUT_TTL, now=None):
    """Remove generated CSVs older than ttl seconds, and all but the newest keep."""
    now = time.time() if now is None else now
    files = []
    for p in Path(output_dir).glob("output_*.csv"):
        if not OUTPUT_NAME.fullmatch(p.name):
            continue
        try:
            files.append((p.stat().st_mtime, p))
        except OSError:
            continue
    files.sort(reverse=True)
    for i, (mtime, p) in enumerate(files):
        if i >= keep or now - mtime > ttl:
            p.unlink(missing_ok=True)


def run_motion(data, filename, output_dir, bin_path=None, timeout=RUN_TIMEOUT):
    """Run the motion command; returns (HTTP status, JSON object)."""
    suffix = input_suffix(filename)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bcno-motion-run-") as work:
        work = Path(work)
        inp = work / f"input{suffix}"
        inp.write_bytes(data)
        csv = work / "output.csv"
        notes_json = work / "notes.json"
        cmd = [str(bin_path or binary()), "motion", str(inp), str(csv), "--body",
               "--notes-json", str(notes_json)]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return 504, {"error": f"motion did not finish within {timeout} s"}
        except OSError as e:
            return 500, {"error": str(e)}
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        if proc.returncode != 0 or not csv.is_file():
            return 500, {"error": (stderr or stdout or "motion failed").strip()}
        notes = []
        if suffix in SCORE_SUFFIXES:
            try:
                notes = json.loads(notes_json.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                return 500, {"error": f"motion notes unreadable: {e}"}
        with csv.open(encoding="utf-8") as f:
            frames = sum(1 for _ in f) - 1
        out = output_dir / f"output_{uuid.uuid4().hex}.csv"
        shutil.move(str(csv), str(out))
    prune_outputs(output_dir)
    return 200, {"csv": "/output/" + out.name, "frames": frames,
                 "stdout": stdout.strip(), "notes": notes}


class Handler(http.server.BaseHTTPRequestHandler):
    dist = DIST
    # Set to a private directory made for this process (see main()).
    output_dir = None
    bin_path = None
    # StreamRequestHandler applies this to the connection's socket.
    timeout = SOCKET_TIMEOUT

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            path = "/index.html"
        elif path == "/viewer.html":
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()
            return
        if path.startswith("/output/"):
            p = output_file(self.output_dir, path[len("/output/"):])
            if p is None:
                self.send_error(404)
                return
            self.serve_file(p, "text/csv; charset=utf-8")
            return
        f = static_file(self.dist, path)
        if f is None:
            self.send_error(404)
            return
        self.serve_file(f, CONTENT_TYPES.get(f.suffix, "text/plain; charset=utf-8"))

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/run":
            self.send_error(404)
            return
        length, error = upload_length(self.headers.get("Content-Length"))
        if error:
            self.close_connection = True
            self.json_response(error[0], {"error": error[1]})
            return
        if not JOBS.acquire(blocking=False):
            self.close_connection = True
            self.json_response(503, {"error": "another motion run is in progress"})
            return
        try:
            try:
                data = self.rfile.read(length)
            except (socket.timeout, TimeoutError):
                self.close_connection = True
                self.json_response(408, {"error": "upload timed out"})
                return
            if len(data) != length:
                self.close_connection = True
                self.json_response(400, {"error": "incomplete upload"})
                return
            code, obj = run_motion(data, self.headers.get("X-Filename", "input.mid"),
                                   self.output_dir, self.bin_path)
        finally:
            JOBS.release()
        self.json_response(code, obj)

    def serve_file(self, path, ctype):
        data = Path(path).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(data)

    def json_response(self, code, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    # A fresh directory only this process uses (mode 0700), removed on exit,
    # so no other user or earlier run can place files the server would serve.
    out = Path(tempfile.mkdtemp(prefix="bcno-motion-app-"))
    Handler.output_dir = out
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    try:
        with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as httpd:
            print(f"Motion app running at http://127.0.0.1:{PORT}")
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
