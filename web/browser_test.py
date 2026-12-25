"""Exercise the staged IVORY application in Chromium."""
import sys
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
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()

if __name__ == "__main__":
    main()
