"""Exercise the staged IVORY application in Chromium."""
import sys
import io
import zipfile
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright

def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=sys.argv[1]))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            assert page.locator("h1").inner_text() == "ピアノ自動運指生成"
            assert page.locator("#run").inner_text() == "運指を生成"
            page.locator("#run").click()
            assert page.locator("#status").inner_text() == "4 MiB以下の空でないファイルを選択してください"
            assert page.locator('label[for="file"]').inner_text() == "楽譜ファイル（最大4 MiB）"
            assert "??" not in page.locator("body").inner_text()
            page.goto(f"http://127.0.0.1:{server.server_port}/ivory/")
            page.wait_for_function("!!window.ivory", timeout=120000)
            for mode in ("0", "1"):
                page.locator("#handMode").select_option(mode)
                page.locator("#demo").click()
                page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
                notes = page.evaluate("ivory.notes")
                assert len(notes) == 144
                assert all(1 <= n["f"] <= 5 and n["e"] > n["t"] for n in notes)
                with page.expect_download() as download:
                    page.locator("#saveResult").click()
                assert "<fingering" in Path(download.value.path()).read_text(encoding="utf-8")
            # Exercise the actual playback clock, then seek while paused.
            page.locator("#play").click()
            page.wait_for_function("Number(document.querySelector('#seek').value) > 0.1", timeout=15000)
            page.locator("#play").click()
            page.locator("#seek").evaluate("(e) => { e.value = 0.5; e.dispatchEvent(new Event('input')); }")
            page.wait_for_function("Math.abs(Number(document.querySelector('#seek').value)-0.5)<0.02")
            # Independent expected values for a tempo-changing canonical plan.
            page.evaluate("""ivory.loadJoint({schema:'joint-attack-v1',status:'feasible',
                divisions:4,default_bpm:120,override_bpm:null,tempo_changes:[[4,60]],
                notes:[{pitch:60,hand:'left',finger:2,onset_tick:0,physical_end_tick:8},
                       {pitch:64,hand:'right',finger:3,onset_tick:4,physical_end_tick:8}]})""")
            assert page.evaluate("ivory.notes") == [
                {"p":60,"h":0,"f":2,"t":0,"e":1.5},
                {"p":64,"h":1,"f":3,"t":0.5,"e":1.5},
            ]
            # Real MXL upload with fixed fingers and two separate parts.
            xml = b"""<score-partwise version="4.0"><part-list><score-part id="R"><part-name>Right</part-name></score-part><score-part id="L"><part-name>Left</part-name></score-part></part-list><part id="R"><measure number="1"><attributes><divisions>4</divisions></attributes><direction><sound tempo="120"/></direction><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><fingering>3</fingering></technical></notations></note></measure></part><part id="L"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><notations><technical><fingering>2</fingering></technical></notations></note></measure></part></score-partwise>"""
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>')
                z.writestr("score.musicxml", xml)
            page.locator("#handMode").select_option("2")
            page.locator("#file").set_input_files({"name":"two.mxl","mimeType":"application/zip","buffer":buf.getvalue()})
            page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
            assert sorted(page.evaluate("ivory.notes"), key=lambda n:n["p"]) == [
                {"p":48,"h":0,"f":2,"t":0,"e":0.5},
                {"p":64,"h":1,"f":3,"t":0,"e":0.5},
            ]
            # Reject oversized files before reading, and cancel a new request synchronously.
            page.locator("#file").set_input_files({"name":"large.xml","mimeType":"application/xml","buffer":b"x"*4194305})
            page.wait_for_function("document.querySelector('#status').textContent.includes('4 MiB')")
            assert page.locator("#saveResult").is_disabled()
            page.evaluate("document.querySelector('#demo').click(); document.querySelector('#cancelInference').click()")
            page.wait_for_function("document.querySelector('#status').textContent==='Cancelled'")
            assert page.locator("#saveResult").is_disabled()
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()

if __name__ == "__main__":
    main()
