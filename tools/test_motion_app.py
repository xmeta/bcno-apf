"""Tests for tools/motion_app.py (run: python3 -B tools/test_motion_app.py)."""
import http.client
import http.server
import socket
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion_app  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FAKE = """#!{python}
import json, sys
args = sys.argv[1:]
assert args[0] == "motion"
inp, csv = args[1], args[2]
notes = args[args.index("--notes-json") + 1]
if open(inp, "rb").read() == b"fail":
    sys.stderr.write("bad input")
    sys.exit(1)
open(csv, "w").write("frame,time_s\\n0,0.0\\n1,0.1\\n")
open(notes, "w").write(json.dumps([{{"start": 0.0, "end": 1.0, "pitch": 60, "vel": 64,
                                    "hand": "R", "finger": 1}}]))
print("ok")
"""

# A chord (C4+E4), D4, a backup to C3, then a tempo change before G4.
SCORE = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1"><attributes><divisions>2</divisions><staves>2</staves></attributes>
<direction><sound tempo="60"/></direction>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
<backup><duration>4</duration></backup>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
</measure>
<measure number="2"><direction><sound tempo="120"/></direction>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
</measure></part></score-partwise>"""


class Server:
    def __init__(self, dist, output_dir, bin_path, timeout=motion_app.SOCKET_TIMEOUT):
        handler = type("H", (motion_app.Handler,), {
            "dist": Path(dist), "output_dir": Path(output_dir), "bin_path": bin_path,
            "timeout": timeout})
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        # Send the path as given, without client-side normalization.
        conn.putrequest(method, path, skip_accept_encoding=True)
        for k, v in (headers or {}).items():
            conn.putheader(k, v)
        conn.endheaders(body)
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, data

    def stalled_upload(self, declared, sent):
        """Open a connection that declares a body but sends only part of it."""
        sock = socket.create_connection(("127.0.0.1", self.httpd.server_address[1]), timeout=30)
        sock.sendall((f"POST /run HTTP/1.1\r\nHost: x\r\nContent-Length: {declared}\r\n"
                      "X-Filename: a.mid\r\n\r\n").encode() + sent)
        return sock

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class MotionAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.dist = base / "dist"
        (self.dist / "assets").mkdir(parents=True)
        (self.dist / "index.html").write_text("<html>app</html>", encoding="utf-8")
        (self.dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
        (base / "secret.txt").write_text("secret", encoding="utf-8")
        self.out = base / "out"
        self.out.mkdir()
        (self.out / "notes.txt").write_text("not an output", encoding="utf-8")
        self.fake = base / "fake-bcno"
        self.fake.write_text(FAKE.format(python=sys.executable), encoding="utf-8")
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        self.server = Server(self.dist, self.out, self.fake)

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def test_static_files_stay_inside_dist(self):
        self.assertEqual(self.server.request("GET", "/")[1], b"<html>app</html>")
        self.assertEqual(self.server.request("GET", "/assets/app.js")[0], 200)
        for path in ("/../secret.txt", "/assets/../../secret.txt", "/..%2fsecret.txt",
                     "//etc/passwd", "/" + str(Path(self.tmp.name) / "secret.txt")):
            status, data = self.server.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertNotIn(b"secret", data)
        self.assertIsNone(motion_app.static_file(self.dist, "/../secret.txt"))
        self.assertIsNotNone(motion_app.static_file(self.dist, "/assets/app.js"))

    def test_outputs_only_by_generated_name(self):
        for path in ("/output/../secret.txt", "/output/notes.txt",
                     "/output/output_" + "0" * 32 + ".csv"):
            self.assertEqual(self.server.request("GET", path)[0], 404, path)
        self.assertIsNone(motion_app.output_file(self.out, "../secret.txt"))
        self.assertIsNone(motion_app.output_file(self.out, "output_ABC.csv"))

    def test_debug_endpoints_are_gone(self):
        for path in ("/testmxl", "/testmidi"):
            self.assertEqual(self.server.request("GET", path)[0], 404)

    def test_upload_length_limits(self):
        self.assertEqual(motion_app.upload_length(None)[1][0], 411)
        self.assertEqual(motion_app.upload_length("x")[1][0], 400)
        self.assertEqual(motion_app.upload_length("0")[1][0], 400)
        self.assertEqual(motion_app.upload_length("-1")[1][0], 400)
        self.assertEqual(motion_app.upload_length(str(motion_app.MAX_UPLOAD + 1))[1][0], 413)
        self.assertEqual(motion_app.upload_length(str(motion_app.MAX_UPLOAD)), (motion_app.MAX_UPLOAD, None))
        status, _ = self.server.request("POST", "/run", b"", {
            "Content-Length": str(motion_app.MAX_UPLOAD + 1), "X-Filename": "a.mid"})
        self.assertEqual(status, 413)

    def test_run_returns_notes_from_the_motion_command_and_cleans_up(self):
        body = SCORE.encode()
        status, data = self.server.request("POST", "/run", body, {
            "Content-Length": str(len(body)), "X-Filename": "score.musicxml"})
        self.assertEqual(status, 200, data)
        obj = json.loads(data)
        self.assertEqual(obj["frames"], 2)
        self.assertEqual(obj["notes"][0]["pitch"], 60)
        name = obj["csv"].removeprefix("/output/")
        self.assertRegex(name, motion_app.OUTPUT_NAME)
        self.assertEqual(self.server.request("GET", obj["csv"])[0], 200)
        # Only the generated CSV remains: no input, notes JSON or work directory.
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), sorted([name, "notes.txt"]))
        # MIDI input returns no score notes; the viewer reads the MIDI itself.
        status, data = self.server.request("POST", "/run", b"MThd", {
            "Content-Length": "4", "X-Filename": "a.mid"})
        self.assertEqual(json.loads(data)["notes"], [])

    def test_failed_run_reports_error_and_leaves_nothing(self):
        status, data = self.server.request("POST", "/run", b"fail", {
            "Content-Length": "4", "X-Filename": "a.mid"})
        self.assertEqual(status, 500)
        self.assertIn("bad input", json.loads(data)["error"])
        self.assertEqual([p.name for p in self.out.iterdir()], ["notes.txt"])

    def test_only_a_bounded_number_of_runs_at_once(self):
        for _ in range(motion_app.MAX_JOBS):
            self.assertTrue(motion_app.JOBS.acquire(blocking=False))
        try:
            status, data = self.server.request("POST", "/run", b"x", {
                "Content-Length": "1", "X-Filename": "a.mid"})
            self.assertEqual(status, 503)
        finally:
            for _ in range(motion_app.MAX_JOBS):
                motion_app.JOBS.release()

    def test_outputs_refuse_symlinks(self):
        secret = Path(self.tmp.name) / "secret.txt"
        link = self.out / ("output_" + "a" * 32 + ".csv")
        link.symlink_to(secret)
        self.assertIsNone(motion_app.output_file(self.out, link.name))
        status, data = self.server.request("GET", "/output/" + link.name)
        self.assertEqual(status, 404)
        self.assertNotIn(b"secret", data)

    def test_stalled_uploads_time_out_and_free_their_slots(self):
        self.server.close()
        self.server = Server(self.dist, self.out, self.fake, timeout=0.5)
        socks = [self.server.stalled_upload(10, b"ab") for _ in range(motion_app.MAX_JOBS)]
        try:
            for sock in socks:
                reply = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    reply += chunk
                # A 408 answer, then the server closes the connection.
                self.assertTrue(reply.startswith(b"HTTP/1.0 408"), reply[:80])
        finally:
            for sock in socks:
                sock.close()
        # Both slots are free again: a complete request runs.
        body = SCORE.encode()
        status, data = self.server.request("POST", "/run", body, {
            "Content-Length": str(len(body)), "X-Filename": "score.musicxml"})
        self.assertEqual(status, 200, data)
        for _ in range(motion_app.MAX_JOBS):
            self.assertTrue(motion_app.JOBS.acquire(blocking=False))
        for _ in range(motion_app.MAX_JOBS):
            motion_app.JOBS.release()

    def test_private_output_directory_is_removed(self):
        made = []
        real = tempfile.mkdtemp

        def mkdtemp(**kw):
            made.append(Path(real(**kw)))
            return str(made[-1])

        class Stop(http.server.ThreadingHTTPServer):
            def serve_forever(self, *a):
                raise KeyboardInterrupt

        orig = (tempfile.mkdtemp, motion_app.http.server.ThreadingHTTPServer, motion_app.PORT)
        tempfile.mkdtemp, motion_app.http.server.ThreadingHTTPServer, motion_app.PORT = mkdtemp, Stop, 0
        try:
            motion_app.main()
        finally:
            tempfile.mkdtemp, motion_app.http.server.ThreadingHTTPServer, motion_app.PORT = orig
            motion_app.Handler.output_dir = None
        self.assertEqual(len(made), 1)
        self.assertTrue(made[0].name.startswith("bcno-motion-app-"))
        self.assertFalse(made[0].exists())

    def test_prune_outputs(self):
        now = time.time()
        names = [f"output_{i:032x}.csv" for i in range(12)]
        for i, n in enumerate(names):
            p = self.out / n
            p.write_text("x")
            os.utime(p, (now - i, now - i))
        old = self.out / ("output_" + "f" * 32 + ".csv")
        old.write_text("x")
        os.utime(old, (now - 10_000, now - 10_000))
        motion_app.prune_outputs(self.out, keep=8, ttl=3600, now=now)
        left = sorted(p.name for p in self.out.glob("output_*.csv"))
        self.assertEqual(left, sorted(names[:8]))
        self.assertTrue((self.out / "notes.txt").exists())


@unittest.skipUnless((ROOT / "target" / "release" / "bcno-apf").is_file()
                     or os.environ.get("BCNO_BIN"), "release binary not built")
class RealBinaryTests(unittest.TestCase):
    def test_mxl_notes_follow_container_chords_backup_and_tempo(self):
        with tempfile.TemporaryDirectory() as tmp:
            mxl = Path(tmp) / "score.mxl"
            with zipfile.ZipFile(mxl, "w") as z:
                z.writestr("decoy.xml", "<score-partwise/>")
                z.writestr("META-INF/container.xml",
                           '<container><rootfiles><rootfile full-path="music/real.musicxml"/>'
                           '</rootfiles></container>')
                z.writestr("music/real.musicxml", SCORE)
            code, obj = motion_app.run_motion(mxl.read_bytes(), "score.mxl", Path(tmp) / "out")
            self.assertEqual(code, 200, obj)
            got = sorted((n["start"], n["pitch"], n["end"]) for n in obj["notes"])
            want = [(0.0, 48, 2.0), (0.0, 60, 1.0), (0.0, 64, 1.0), (1.0, 62, 2.0), (2.0, 67, 2.5)]
            self.assertEqual(len(got), len(want))
            for (s, p, e), (ws, wp, we) in zip(got, want):
                self.assertEqual(p, wp)
                self.assertAlmostEqual(s, ws, places=6)
                self.assertAlmostEqual(e, we, places=6)


if __name__ == "__main__":
    unittest.main()
