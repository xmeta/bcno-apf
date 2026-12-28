import http.server
import json
import os
import subprocess
import tempfile
import uuid
import zipfile
import io
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "target" / "release" / "bcno-apf.exe"
PORT = 8765
OUTPUT_DIR = Path(tempfile.gettempdir()) / "bcno-motion-app"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_musicxml_notes(data, filename):
    """Extract note events (seconds) from MusicXML/MXL bytes."""
    if filename.lower().endswith(".mxl"):
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
            # find first xml rootfile
            names = [n for n in zf.namelist() if n.lower().endswith((".xml", ".musicxml"))]
            if not names:
                return []
            data = zf.read(names[0])
        except Exception:
            return []
    try:
        root = ET.fromstring(data)
    except Exception:
        return []
    notes = []
    # MusicXML namespace
    ns = ""
    if "}" in root.tag:
        ns = root.tag.split("}")[0] + "}"
    step_semi = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    def midi_number(step, alter, octave):
        return (octave + 1) * 12 + step_semi.get(step, 0) + int(alter or 0)

    for part in root.findall(f"{ns}part"):
        divisions = 1
        tempo = 120.0
        cur = 0.0  # in divisions
        for meas in part.findall(f"{ns}measure"):
            # update attributes
            for attr in meas.findall(f"{ns}attributes"):
                d = attr.find(f"{ns}divisions")
                if d is not None and d.text:
                    divisions = int(d.text)
            for snd in meas.findall(f"{ns}sound"):
                if snd.get("tempo"):
                    try:
                        tempo = float(snd.get("tempo"))
                    except Exception:
                        pass
            sec_per_div = 60.0 / (tempo * divisions) if divisions else 0.5
            for child in meas:
                tag = child.tag.replace(ns, "")
                if tag == "backup":
                    dur = child.find(f"{ns}duration")
                    if dur is not None and dur.text:
                        cur -= float(dur.text)
                        if cur < 0:
                            cur = 0
                elif tag == "forward":
                    dur = child.find(f"{ns}duration")
                    if dur is not None and dur.text:
                        cur += float(dur.text)
                elif tag == "note":
                    dur_el = child.find(f"{ns}duration")
                    dur = float(dur_el.text) if (dur_el is not None and dur_el.text) else 0.0
                    is_chord = child.find(f"{ns}chord") is not None
                    is_rest = child.find(f"{ns}rest") is not None
                    if is_rest:
                        if not is_chord:
                            cur += dur
                        continue
                    pitch = child.find(f"{ns}pitch")
                    if pitch is None:
                        if not is_chord:
                            cur += dur
                        continue
                    step = pitch.find(f"{ns}step")
                    alter = pitch.find(f"{ns}alter")
                    octave = pitch.find(f"{ns}octave")
                    pstep = step.text if step is not None else "C"
                    palter = alter.text if alter is not None else "0"
                    poct = int(octave.text) if octave is not None else 4
                    pitch_num = midi_number(pstep, palter, poct)
                    vel_el = child.find(f"{ns}velocity")
                    vel = int(vel_el.text) if (vel_el is not None and vel_el.text) else 80
                    start = cur * sec_per_div
                    end = (cur + dur) * sec_per_div if dur > 0 else start + 0.1
                    notes.append({"start": start, "end": max(end, start + 0.05), "pitch": pitch_num, "vel": vel})
                    if not is_chord:
                        cur += dur
    notes.sort(key=lambda n: n["start"])
    return notes


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        dist = ROOT / "tools" / "motion-ui" / "dist"
        if path == "/" or path == "/index.html":
            idx = dist / "index.html"
            if idx.is_file():
                self.serve_file(idx, "text/html; charset=utf-8")
                return
            self.send_error(404)
            return
        if path == "/viewer.html":
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()
            return
        if dist.is_dir() and path.startswith("/") and not path.startswith("/output/"):
            rel = path.lstrip("/")
            f = dist / rel
            if f.is_file():
                ctype = "text/plain; charset=utf-8"
                if f.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif f.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif f.suffix == ".html":
                    ctype = "text/html; charset=utf-8"
                elif f.suffix == ".svg":
                    ctype = "image/svg+xml"
                elif f.suffix == ".png":
                    ctype = "image/png"
                self.serve_file(f, ctype)
                return
        if self.path == "/testmxl":
            try:
                import json as _j
                d = _j.load(open(r"I:/temp/run_mxl.json"))
                body = _j.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception:
                self.send_error(404)
                return
        if self.path == "/testmxl":
            try:
                import json as _j
                d = _j.load(open(r"I:/temp/run_mxl.json"))
                body = _j.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception:
                self.send_error(404)
                return
        if self.path == "/testmidi":
            try:
                import json as _j
                d = _j.load(open(r"I:/temp/run_midi.json"))
                body = _j.dumps(d).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception:
                self.send_error(404)
                return
        if self.path.startswith("/output/"):
            name = self.path[len("/output/"):]
            p = OUTPUT_DIR / name
            if p.is_file():
                self.serve_file(p, "text/csv; charset=utf-8")
                return
            self.send_error(404)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/run":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        filename = self.headers.get("X-Filename", "input.mid")
        suffix = Path(filename).suffix.lower() or ".mid"
        if suffix not in (".mid", ".midi", ".xml", ".musicxml", ".mxl"):
            suffix = ".mid"
        inp = OUTPUT_DIR / f"input_{uuid.uuid4().hex}{suffix}"
        inp.write_bytes(data)
        out = OUTPUT_DIR / f"output_{uuid.uuid4().hex}.csv"
        cmd = [str(BINARY), "motion", str(inp), str(out), "--body"]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=300)
        except Exception as e:
            self.json_response(500, {"error": str(e)})
            return
        stderr = (proc.stderr or b"").decode("utf-8", errors="replace")
        stdout = (proc.stdout or b"").decode("utf-8", errors="replace")
        if proc.returncode != 0 or not out.is_file():
            self.json_response(500, {"error": (stderr or stdout or "motion failed").strip()})
            return
        frames = sum(1 for _ in out.open(encoding="utf-8")) - 1
        notes = []
        if suffix in (".xml", ".musicxml", ".mxl"):
            notes = extract_musicxml_notes(data, filename)
        self.json_response(200, {"csv": "/output/" + out.name, "frames": frames, "stdout": stdout.strip(), "notes": notes})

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


if __name__ == "__main__":
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"Motion app running at http://127.0.0.1:{PORT}")
        httpd.serve_forever()