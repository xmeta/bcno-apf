"""Exercise the staged IVORY application in Chromium."""
import sys
import io
import json
import zipfile
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright

DIAGNOSTICS = []

def screenshots(browser, base, out):
    """Save desktop, mobile and IVORY pictures for visual review (not asserted)."""
    out.mkdir(parents=True, exist_ok=True)
    for name, size in (("main-desktop", {"width": 1280, "height": 800}),
                       ("main-mobile", {"width": 390, "height": 844})):
        page = browser.new_page(viewport=size)
        page.goto(base + "/")
        page.screenshot(path=str(out / f"{name}.png"), full_page=True)
        page.close()
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(base + "/")
    page.locator("#file").set_input_files(str(Path(__file__).resolve().parent / "ivory/ivory-demo.musicxml"))
    page.locator("#run").click()
    page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
    page.wait_for_timeout(800)
    page.screenshot(path=str(out / "main-result.png"), full_page=True)
    page.close()
    ivory_shots(browser, base + "/ivory/", out)

def ivory_shots(browser, url, out):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.goto(url)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(out / "ivory-empty.png"))
    page.wait_for_function("!!window.ivory", timeout=120000)
    page.locator("#demo").click()
    page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
    for name, zoom in (("ivory-play", False), ("ivory-hands", True)):
        if zoom:
            page.locator("#handsZoom").evaluate("(e) => { e.checked = true; e.dispatchEvent(new Event('change')); }")
        page.evaluate("ivory.time = 4.2")
        page.wait_for_timeout(1500)
        page.mouse.move(640, 400)
        page.screenshot(path=str(out / f"{name}.png"))
    page.close()
    # Frames around a thumb attack after the middle finger (#345), with the experimental planned
    # motion and with the default solve, to compare how the hand moves to the next key.
    for name, query in (("after", "?motion=legato"), ("before", "")):
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(url + query)
        page.wait_for_function("!!window.ivory", timeout=120000)
        page.evaluate("""ivory.loadJoint({schema:'joint-attack-v1',status:'feasible',divisions:1000,
            default_bpm:60,notes:[[60,1],[62,2],[64,3],[65,1],[67,2]].map(([pitch,finger],i)=>(
            {pitch,hand:'right',finger,onset_tick:i*250,physical_end_tick:(i+1)*250}))})""")
        page.locator("#handsZoom").evaluate("(e) => { e.checked = true; e.dispatchEvent(new Event('change')); }")
        for i, time in enumerate((.66, .70, .73, .75, .78)):
            page.evaluate(f"ivory.time = {time}")
            page.wait_for_timeout(700)
            page.screenshot(path=str(out / f"ivory-legato-{name}-{i}.png"))
        page.close()

def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=sys.argv[1]))
    Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--enable-unsafe-swiftshader"])
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("pageerror", lambda e: DIAGNOSTICS.append("pageerror: " + str(e)))
            page.on("console", lambda m: DIAGNOSTICS.append(f"console.{m.type}: {m.text}"[:500]))
            DIAGNOSTICS.append(page)
            def rest_on(control):
                """Put the real pointer on a control in the cinema-mode footer (#359)."""
                box = control.bounding_box()
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                # The first move wakes hidden controls; the second hits the visible one.
                page.mouse.move(x, y)
                page.mouse.move(x + 1, y)
                page.wait_for_function("document.querySelector('footer').matches(':hover')"
                                       " && !document.body.classList.contains('cinema')")
            page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
            page.goto(f"http://127.0.0.1:{server.server_port}/")
            assert page.locator("h1").inner_text() == "ピアノ自動運指生成"
            assert page.locator("#run").inner_text() == "運指を生成"
            page.locator("#run").click()
            assert page.locator("#status").inner_text() == "4 MiB以下の空でないファイルを選択してください"
            assert page.locator('label[for="file"]').inner_text() == "楽譜ファイル（最大4 MiB）"
            assert "??" not in page.locator("body").inner_text()
            def track(hex_data):
                data = bytes.fromhex(hex_data)
                return b"MTrk" + len(data).to_bytes(4, "big") + data
            overlap = (bytes.fromhex("4d546864000000060001000201e0")
                       + track("00903d408360803d0000ff2f00")
                       + track("8170903d408360803d0000ff2f00"))
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert not page.locator("#save").is_disabled()
            with page.expect_download() as download:
                page.locator("#save").click()
            result = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
            assert len(result["notes"]) == 2
            assert result["notes"][0]["physical_end_tick"] == result["notes"][1]["onset_tick"]
            # Hand the converted score to IVORY in a new tab (#364).
            with page.context.expect_page() as opened:
                page.locator("#open-ivory").click()
            ivory_tab = opened.value
            ivory_tab.wait_for_function("window.ivory && ivory.notes.length === 2", timeout=120000)
            assert [n["p"] for n in ivory_tab.evaluate("ivory.notes")] == [61, 61]
            assert not page.evaluate("bcnoHandoffPending()")
            ivory_tab.close()
            # A tab closed before IVORY is ready must not keep the listener and the input.
            with page.context.expect_page() as opened:
                page.locator("#open-ivory").click()
            opened.value.close()
            page.wait_for_function("!bcnoHandoffPending()", timeout=10000)
            assert "閉じられた" in page.locator("#status").inner_text()
            # A summary that cannot be drawn must not block saving the result.
            page.evaluate("""() => { window.__getContext = HTMLCanvasElement.prototype.getContext;
                HTMLCanvasElement.prototype.getContext = () => { throw new Error('draw failed'); }; }""")
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert "要約は表示できませんでした" in page.locator("#status").inner_text()
            assert not page.locator("#save").is_disabled()
            with page.expect_download() as download:
                page.locator("#save").click()
            assert len(json.loads(Path(download.value.path()).read_text(encoding="utf-8"))["notes"]) == 2
            page.evaluate("() => { HTMLCanvasElement.prototype.getContext = window.__getContext; }")
            # A large score (4,000 notes) is summarized without note-sized argument lists.
            steps = [("C", 4), ("D", 4), ("E", 4), ("F", 4), ("G", 4), ("A", 4), ("B", 4),
                     ("C", 5), ("B", 4), ("A", 4), ("G", 4), ("F", 4), ("E", 4), ("D", 4)]
            def scale_note(i):
                step, octave = steps[i % len(steps)]
                return f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>1</duration></note>"
            measures = "".join(
                f'<measure number="{m + 1}">' + ("<attributes><divisions>1</divisions></attributes>" if m == 0 else "")
                + "".join(scale_note(m * 4 + k) for k in range(4)) + "</measure>" for m in range(1000))
            large = ('<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name>'
                     '</score-part></part-list><part id="P1">' + measures + "</part></score-partwise>").encode()
            page.locator("#file").set_input_files({"name": "large.musicxml", "mimeType": "application/xml", "buffer": large})
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert page.locator("#status").inner_text().startswith("完了"), page.locator("#status").inner_text()
            assert "要約は表示できませんでした" not in page.locator("#status").inner_text()
            assert page.locator("#stats div").first.locator("b").inner_text() == "4000"
            assert not page.locator("#save").is_disabled()
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.locator("#midi-options summary").click()
            # A stale/corrupted WASM must fail before inference, then recover.
            def corrupt_wasm(route):
                route.fulfill(status=200, content_type="application/wasm", body=b"stale")
            page.route("**/bcno-apf.wasm?*", corrupt_wasm)
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert "Runtime version mismatch" in page.locator("#status").inner_text()
            assert page.locator("#save").is_disabled()
            page.unroute("**/bcno-apf.wasm?*", corrupt_wasm)
            page.locator("#reattack").uncheck()
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert page.locator("#save").is_disabled()
            assert not page.locator("#file").is_disabled()
            page.locator("#reattack").check()
            page.locator("#run").click()
            page.wait_for_function("!document.querySelector('#run').disabled", timeout=120000)
            assert not page.locator("#save").is_disabled()
            page.goto(f"http://127.0.0.1:{server.server_port}/ivory/")
            # Inspect actual Web Audio oscillator parameters and scheduled stops.
            audio = page.evaluate("""async () => {
                const {PianoSynthesis}=await import('./ivory-audio.js');
                return [0.5,1,2].map(rate=>{
                    const ac=new OfflineAudioContext(2,48000,48000), oscillators=[], stops=[];
                    const create=ac.createOscillator.bind(ac);
                    ac.createOscillator=()=>{
                        const o=create(), stop=o.stop.bind(o);
                        o.stop=t=>{stops.push(t);stop(t)};
                        oscillators.push(o);return o;
                    };
                    new PianoSynthesis(ac).play({p:69,t:0,e:1,h:1},rate);
                    return {frequencies:oscillators.map(o=>o.frequency.value),stops};
                });
            }""")
            assert audio[0]["frequencies"] == audio[1]["frequencies"] == audio[2]["frequencies"], audio
            assert abs(audio[1]["frequencies"][0] - 440) < .02, audio
            assert audio[0]["stops"][0] > audio[1]["stops"][0] > audio[2]["stops"][0], audio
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
            # A long, silent-tail fixture isolates transport controls from demo
            # completion on slow software-rendered CI runners.
            page.evaluate("""ivory.loadJoint({schema:'joint-attack-v1',
                status:'feasible',divisions:480,default_bpm:60,notes:[
                    {pitch:60,hand:'right',finger:1,onset_tick:0,physical_end_tick:480},
                    {pitch:60,hand:'right',finger:1,onset_tick:288000,physical_end_tick:288480}
                ]})""")
            # Keep the settings panel open: cinema mode must not hide controls
            # during the transport regression, even if rendering is slow.
            page.locator("#settings").click()
            assert page.locator("#panel").is_visible()
            play = page.locator("#play")
            assert "\u518d\u751f" in play.inner_text()
            page.mouse.move(10, 10)
            page.wait_for_function("!document.body.classList.contains('cinema')")
            play.click()
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u505c\\u6b62')")
            page.wait_for_function("Number(document.querySelector('#seek').value) > 0.1", timeout=15000)
            page.mouse.move(10, 10)
            page.wait_for_function("!document.body.classList.contains('cinema')")
            play.click()
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u518d\\u751f')", timeout=15000)
            assert "\u518d\u751f" in play.inner_text()
            page.mouse.move(10, 10)
            page.wait_for_function("!document.body.classList.contains('cinema')")
            play.click()
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u505c\\u6b62')")
            page.evaluate("document.querySelector('#seek').dispatchEvent(new Event('input'))")
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u518d\\u751f')", timeout=15000)
            assert "\u518d\u751f" in play.inner_text()
            page.locator("#settings").click()
            assert not page.locator("#panel").is_visible()
            # Cinema mode hides the controls 3.5 s after the last pointer movement, but
            # keeps them while the pointer rests on them (#359). The count starts at the
            # last movement, not when the pointer leaves, so each check moves the clock
            # 4 s past the last move. The test controls the page's performance.now()
            # instead of waiting in real time (#423); playback itself follows the audio
            # clock and is not affected. frame() is called directly so slow rendering
            # cannot skip it.
            page.evaluate("""() => { window.__realNow = performance.now.bind(performance);
                window.__clockOffset = 0;
                performance.now = () => window.__realNow() + window.__clockOffset; }""")
            def elapse(ms):
                """Move the page's performance.now() ms forward and draw one frame (#423)."""
                page.evaluate(f"window.__clockOffset += {ms}; ivory.frame()")
            cinema = "document.body.classList.contains('cinema')"
            focused = "!!document.activeElement.closest('header,footer') && document.activeElement.matches(':focus-visible')"
            playing = "document.querySelector('#play').textContent.includes('\u505c\u6b62')"
            in_header = "!!document.activeElement.closest('header')"
            in_footer = "!!document.activeElement.closest('footer')"
            in_controls = "!!document.activeElement.closest('header,footer')"
            play.click()
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u505c\\u6b62')")
            elapse(4000)
            assert not page.evaluate(cinema)
            page.mouse.move(640, 300)
            elapse(4000)
            assert page.evaluate(cinema)
            rest_on(play)
            elapse(4000)
            assert not page.evaluate(cinema)
            # Keyboard focus alone restores hidden controls (#396). Start with
            # a stationary pointer outside both control regions.
            page.mouse.move(640, 300)
            elapse(4000)
            assert page.evaluate(cinema)
            assert page.evaluate(playing)
            assert not page.evaluate("!!document.querySelector('header:hover,footer:hover')")
            # The next keyboard focus must restore controls, even if it first
            # lands in the header. The header keeps them while it has focus (#423).
            page.keyboard.press("Tab")
            assert page.evaluate(focused)
            elapse(0)
            assert not page.evaluate(cinema)
            for _ in range(40):
                if page.evaluate(in_header):
                    break
                page.keyboard.press("Tab")
            assert page.evaluate(in_header + " && " + focused)
            elapse(4000)
            assert page.evaluate(playing)
            assert not page.evaluate(cinema)
            # Then navigate to the footer.
            for _ in range(40):
                if page.evaluate(in_footer):
                    break
                page.keyboard.press("Tab")
            assert page.evaluate(in_footer + " && " + focused)
            elapse(4000)
            assert page.evaluate(playing)
            assert not page.evaluate(cinema)
            # Leave the controls using real keyboard navigation, not blur().
            for _ in range(40):
                page.keyboard.press("Tab")
                if not page.evaluate(in_controls):
                    break
            assert not page.evaluate(in_controls)
            elapse(4000)
            assert page.evaluate(cinema)
            assert page.evaluate(playing)
            # Moving backwards with Shift+Tab enters the footer from the end, and the
            # controls come back and stay there and in the header (#423).
            page.keyboard.press("Shift+Tab")
            assert page.evaluate(in_footer + " && " + focused)
            elapse(0)
            assert not page.evaluate(cinema)
            elapse(4000)
            assert page.evaluate(playing)
            assert not page.evaluate(cinema)
            for _ in range(40):
                if page.evaluate(in_header):
                    break
                page.keyboard.press("Shift+Tab")
            assert page.evaluate(in_header + " && " + focused)
            elapse(4000)
            assert page.evaluate(playing)
            assert not page.evaluate(cinema)
            # Leaving backwards past the first header control hides them again.
            for _ in range(40):
                page.keyboard.press("Shift+Tab")
                if not page.evaluate(in_controls):
                    break
            assert not page.evaluate(in_controls)
            elapse(4000)
            assert page.evaluate(cinema)
            assert page.evaluate(playing)
            # Give the page its real clock back. The pointer moves in rest_on() restart
            # the 3.5 s count on that clock.
            page.evaluate("performance.now = window.__realNow")
            rest_on(play)
            play.click()
            page.wait_for_function("document.querySelector('#play').textContent.includes('\\u518d\\u751f')", timeout=15000)
            # Cross-track MIDI overlap must load with the default repair settings.
            def track(hex_data):
                data = bytes.fromhex(hex_data)
                return b"MTrk" + len(data).to_bytes(4, "big") + data
            overlap = (bytes.fromhex("4d546864000000060001000201e0")
                       + track("00903d408360803d0000ff2f00")
                       + track("8170903d408360803d0000ff2f00"))
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
            notes = page.evaluate("ivory.notes")
            assert len(notes) == 2 and all(n["p"] == 61 for n in notes)
            assert abs(notes[0]["e"] - notes[1]["t"]) < 1e-9
            assert not page.locator("#play").is_disabled()
            page.route("**/ivory/bcno-apf.wasm?*", corrupt_wasm)
            page.locator("#file").set_input_files([])
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.wait_for_function("document.querySelector('#status').textContent.includes('Runtime version mismatch')", timeout=120000)
            assert page.locator("#play").is_disabled()
            assert page.locator("#saveResult").is_disabled()
            page.unroute("**/ivory/bcno-apf.wasm?*", corrupt_wasm)
            page.locator("#file").set_input_files([])
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
            assert page.evaluate("ivory.notes") == notes
            page.locator("#midiReattack").evaluate("(e) => e.checked = false")
            page.locator("#file").set_input_files([])
            page.locator("#file").set_input_files({"name": "overlap.mid", "mimeType": "audio/midi", "buffer": overlap})
            page.wait_for_function("document.querySelector('#cancelInference').disabled", timeout=120000)
            assert page.locator("#play").is_disabled()
            page.locator("#midiReattack").evaluate("(e) => e.checked = true")
            page.locator("#demo").click()
            page.wait_for_function("!document.querySelector('#saveResult').disabled", timeout=120000)
            # Exercise the actual playback clock, then seek while paused.
            page.locator("#play").click()
            page.wait_for_function("Number(document.querySelector('#seek').value) > 0.1", timeout=15000)
            # Rest the pointer on the button, as a person does: the controls then stay
            # (#359), so the press below cannot land on the canvas.
            rest_on(page.locator("#play"))
            # While it plays, software rendering can hold the page for seconds per frame: on a slow
            # runner this click was done, but only after the usual 30 seconds.
            page.locator("#play").click(timeout=120000)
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

            # Short thumb/little-finger passages must share a wrist station, while
            # each assigned finger still reaches its own key. Use synthetic fixtures.
            def sample_spread(pitches, fingers, hand="left"):
                return page.evaluate("""({pitches,fingers,hand}) => {
                    const hi=hand==="left"?0:1;
                    ivory.loadJoint({schema:"joint-attack-v1",status:"feasible",
                        divisions:4,default_bpm:120,notes:pitches.map((pitch,i)=>({
                        pitch,hand,finger:fingers[i],onset_tick:i*2,physical_end_tick:(i+1)*2}))});
                    const sample=time=>{
                        ivory.time=time;
                        const active=ivory.notes.filter(n=>n.t<=time&&n.e>time);
                        const errors=ivory.pose(active),h=ivory.hands[hi],n=active[0];
                        // Independent key contact check after restoring cached bones.
                        const tip=h.tips[n.f-1].getWorldPosition(h.group.position.clone());
                        let white=0;
                        for(let p=21;p<n.p;p++)if(![1,3,6,8,10].includes(p%12))white++;
                        const black=[1,3,6,8,10].includes(n.p%12);
                        const x=(white-(black?.5:0)-26)*.02358;
                        const angle=Math.asin(.010/.180),pivot=.015+.075-.180;
                        const y=black?.026:.009*Math.cos(angle)-(.05-pivot)*Math.sin(angle)+.003;
                        const z=black?-.01:pivot+.009*Math.sin(angle)+(.05-pivot)*Math.cos(angle);
                        const error=1000*Math.hypot(tip.x-x,tip.y-y,tip.z-z);
                        const other=n.f===1?5:1;
                        const hover=h.tips[other-1].getWorldPosition(h.group.position.clone());
                        return {wrist:h.group.position.toArray(),error,errors,hoverY:hover.y,
                            span:Math.abs(tip.x-hover.x),
                            collisions:ivory.motionStats.collisionPairs,missed:ivory.motionStats.missed};
                    };
                    const times=Array.from({length:pitches.length*4},(_,i)=>i/16);
                    const rows=times.map(sample),reverse=[...times].reverse().map(sample).reverse();
                    return {rows,reverse};
                }""", {"pitches":pitches,"fingers":fingers,"hand":hand})

            # Default playback must not activate the discrete experimental station.
            default_rows = sample_spread([64,55], [1,5])["rows"]
            assert abs(default_rows[-1]["wrist"][0] - default_rows[0]["wrist"][0]) > .005
            page.evaluate("history.replaceState(null, '', '?spread=on')")

            for pitches, fingers, hand in [
                    ([64,55,64,55], [1,5,1,5], "left"),
                    ([65,55], [1,5], "left"),
                    ([60,69], [1,5], "right")]:
                result = sample_spread(pitches, fingers, hand)
                rows = result["rows"]
                assert result["reverse"] == rows, "Non-deterministic seek"
                assert all(r["wrist"] == rows[0]["wrist"] for r in rows), rows
                assert all(r["error"] <= 3.01 and max(r["errors"]) <= 3.01
                           and r["hoverY"] >= .015 and r["span"] >= .105
                           and not r["collisions"] and not r["missed"] for r in rows), rows

            # A large reversed leap must not be forced into a stationary wrist.
            leap = sample_spread([60,76], [1,5])["rows"]
            assert abs(leap[-1]["wrist"][0] - leap[0]["wrist"][0]) > .1
            assert all(r["error"] <= 4 and not r["missed"] for r in leap), leap
            same = sample_spread([64,55], [1,1])["rows"]
            assert abs(same[-1]["wrist"][0] - same[0]["wrist"][0]) > .05
            assert all(r["error"] <= 4 and not r["missed"] for r in same), same
            # At the four-white-key-pitch boundary (94.32 mm), rounding must not disable the station.
            boundary = sample_spread([62,55], [1,5])["rows"]
            assert all(r["wrist"] == boundary[0]["wrist"] and r["error"] <= 3.01
                       for r in boundary), boundary
            # Black-key depth is not yet calibrated for shared stations.
            black = sample_spread([66,56], [1,5])["rows"]
            assert abs(black[-1]["wrist"][0] - black[0]["wrist"][0]) > .025
            assert all(r["error"] <= 4 and not r["missed"] for r in black), black

            # The rest interpolator must use the station as its endpoint; otherwise
            # the first attack and last release introduce new wrist teleports.
            gaps = page.evaluate("""() => {
                ivory.loadJoint({schema:"joint-attack-v1",status:"feasible",
                    divisions:4,default_bpm:120,notes:[
                    {pitch:60,hand:"left",finger:3,onset_tick:0,physical_end_tick:2},
                    {pitch:64,hand:"left",finger:1,onset_tick:4,physical_end_tick:6},
                    {pitch:55,hand:"left",finger:5,onset_tick:6,physical_end_tick:8},
                    {pitch:67,hand:"left",finger:2,onset_tick:10,physical_end_tick:12}]});
                return [.499999,.5,.749999,.75,.999999,1].map(t=>{
                    ivory.time=t;ivory.pose(ivory.notes.filter(n=>n.t<=t&&n.e>t));
                    return ivory.hands[0].group.position.toArray();
                });
            }""")
            for i in (0, 2, 4):
                assert sum((a-b)**2 for a,b in zip(gaps[i],gaps[i+1])) < 1e-10, gaps

            page.evaluate("history.replaceState(null, '', location.pathname)")

            # The experimental ?motion=legato plans the wrist across contiguous, slightly detached
            # and overlapping notes (#345): no wrist jump between 4 ms samples, every attack on
            # its key, a finger more than 3 mm off a sounding key only where legatoReleases()
            # lists an early lift, collisions counted on the pose as shown, wrist speed within
            # each planned peak (targets 1 m/s, or 2.5 m/s for a lift, unless listed as fast), and
            # the same pose whatever the seek order. Default playback keeps the solve per frame.
            def sample_legato(case, legacy=False):
                return page.evaluate("""({seq,hand,beat,gap,overlap,legacy}) => {
                    history.replaceState(null,'',legacy?location.pathname:'?motion=legato');
                    const hi=hand==="left"?0:1;
                    ivory.loadJoint({schema:"joint-attack-v1",status:"feasible",divisions:1000,default_bpm:60,
                        notes:seq.flatMap((step,i)=>(Array.isArray(step[0])?step:[step]).map(([pitch,finger])=>({pitch,hand,finger,
                            onset_tick:i*beat,physical_end_tick:(i+1)*beat-gap+(i+1<seq.length?overlap:0)})))});
                    const notes=ivory.notes,end=Math.max(...notes.map(n=>n.e)),h=ivory.hands[hi];
                    // Independent key geometry, as for the shared-station checks above.
                    const expected=p=>{let white=0;for(let q=21;q<p;q++)if(![1,3,6,8,10].includes(q%12))white++;
                        const black=[1,3,6,8,10].includes(p%12),x=(white-(black?.5:0)-26)*.02358;
                        const angle=Math.asin(.010/.180),pivot=.015+.075-.180;
                        return [x,black?.026:.009*Math.cos(angle)-(.05-pivot)*Math.sin(angle)+.003,
                            black?-.01:pivot+.009*Math.sin(angle)+(.05-pivot)*Math.cos(angle)];};
                    // Independent finger clearance of the pose as shown: joints, tips and their midpoints.
                    const names=['thumb','index','middle','ring','pinky'];
                    const clashes=()=>{const v=()=>h.group.position.clone();
                        const ps=names.map((f,i)=>{const p=[1,2,3].map(j=>h.by('_'+f+'_'+j).getWorldPosition(v()));
                            p.push(h.tips[i].getWorldPosition(v()));
                            return p.flatMap((x,k)=>k===3?[x]:[x,x.clone().lerp(p[k+1],.5)]).slice(1);});
                        let n=0;for(let i=0;i<5;i++)for(let j=i+1;j<5;j++)
                            if(ps[i].some(a=>ps[j].some(b=>a.distanceTo(b)<.009)))n++;return n;};
                    // Planned early lifts, listed before sampling (listing them solves every transition).
                    const planReleases=legacy?[]:ivory.legatoReleases(hi);
                    const sample=time=>{
                        ivory.time=time;const active=notes.filter(n=>n.t<=time&&n.e>time);ivory.pose(active);
                        const lifted=ivory.motionStats.lifted??[],off=[],attacks=[];
                        for(const n of active){
                            const tip=h.tips[n.f-1].getWorldPosition(h.group.position.clone()),[x,y,z]=expected(n.p);
                            const e=1000*Math.hypot(tip.x-x,tip.y-y,tip.z-z);
                            if(time-n.t<.004)attacks.push(e);
                            const planned=lifted.some(([a,b])=>a===n.h&&b===n.p);
                            if(e>3.01&&!planned)off.push(e);
                            if(planned&&!legacy&&!planReleases.some(r=>r.p===n.p&&r.t===n.t&&r.lift<=time+1e-9))off.push(-1);
                        }
                        return {wrist:h.group.position.toArray(),attacks,off,clashes:clashes(),
                            collisions:ivory.motionStats.collisionPairs,missed:ivory.motionStats.missed};
                    };
                    const times=[];for(let x=0;x<=end;x+=.004)times.push(x);
                    const rows=times.map(sample),reverse=[...times].reverse().map(sample).reverse();
                    let step=0;for(let i=1;i<rows.length;i++)step=Math.max(step,Math.hypot(...rows[i].wrist.map((v,k)=>v-rows[i-1].wrist[k])));
                    const report=legacy?[]:ivory.legatoReport(hi),releases=planReleases;
                    history.replaceState(null,'',location.pathname);
                    return {step,attack:Math.max(0,...rows.flatMap(r=>r.attacks)),attacked:rows.filter(r=>r.attacks.length).length,
                        unplanned:rows.filter(r=>r.off.length).length,
                        collisions:rows.filter(r=>r.collisions).length,missed:rows.filter(r=>r.missed).length,
                        mismeasured:rows.filter(r=>r.clashes!==r.collisions).length,report,releases,
                        same:JSON.stringify(rows)===JSON.stringify(reverse)};
                }""", {**case, "legacy": legacy})

            for case in [
                    {"seq": [[60,1],[62,2],[64,3],[65,1],[67,2],[69,3],[71,4],[72,5]],
                     "hand": "right", "beat": 250, "gap": 0, "overlap": 0},
                    {"seq": [[64,1],[55,5],[64,1],[55,5]], "hand": "left", "beat": 250, "gap": 0, "overlap": 0},
                    {"seq": [[60,1],[62,2],[64,3],[65,1],[67,2]], "hand": "right", "beat": 250, "gap": 5, "overlap": 0},
                    {"seq": [[55,1],[50,2],[48,4],[50,2],[55,1]], "hand": "left", "beat": 250, "gap": 0, "overlap": 10},
                    # Two-note chords held 10 ms into the next chord: tails kept together stay on their keys (#427).
                    {"seq": [[[60,1],[62,2]],[[64,3],[65,4]],[[60,1],[62,2]],[[64,3],[65,4]]], "hand": "right",
                     "beat": 250, "gap": 0, "overlap": 10},
                    # Five fingers up and down, each held 50 ms into the next, so the blends after each
                    # attack run while a tail is kept: the pose as shown keeps it on its key (#427).
                    {"seq": [[60,1],[62,2],[64,3],[65,4],[67,5],[65,4],[64,3],[62,2],[60,1]], "hand": "right",
                     "beat": 250, "gap": 0, "overlap": 50}]:
                result = sample_legato(case)
                assert result["step"] <= .012, (case, result)
                assert result["attack"] <= 3.01 and result["attacked"] == len(case["seq"]), (case, result)
                assert not result["unplanned"] and not result["mismeasured"], (case, result)
                assert not result["collisions"] and not result["missed"] and result["same"], (case, result)
                report = result["report"]
                assert len(report) == len(case["seq"]) - 1, (case, report)
                assert all(r["fast"] or r["peak"] <= (1 if r["held"] else 2.5) + 1e-6 for r in report), (case, report)
                assert result["step"] / .004 <= max(r["peak"] for r in report) * 1.05, (case, result)
                assert all(0 < r["earlyMs"] <= 125 + case["overlap"] for r in result["releases"]), (case, result)
                if case["gap"]:
                    # A short gap between different fingers still keeps the released finger on its key (#427).
                    assert any(r["held"] and r["gap"] > 0 for r in report), (case, report)
                if case["overlap"]:
                    # An overlap tail stays on its key to its end where the planned wrist lets it (#427).
                    assert len(result["releases"]) < len(case["seq"]) - 1, (case, result["releases"])
            # Default playback still solves each frame on its own and jumps at the thumb attack.
            legacy = sample_legato({"seq": [[60,1],[62,2],[64,3],[65,1]], "hand": "right",
                                    "beat": 250, "gap": 0, "overlap": 0}, legacy=True)
            assert legacy["step"] > .05 and not legacy["releases"], legacy
            # Splitting a long piece into stretches is one sweep, not a scan per stretch.
            split = page.evaluate("""() => [4000, 16000].map(count => {
                history.replaceState(null,'','?motion=legato');
                ivory.loadJoint({schema:"joint-attack-v1",status:"feasible",divisions:480,default_bpm:120,
                    notes:Array.from({length:count},(_,i)=>({pitch:60+[0,2,4,5,7,5,4,2][i%8],hand:"right",
                        finger:[1,2,3,4,5,4,3,2][i%8],onset_tick:i*120,physical_end_tick:i*120+130}))});
                const start=performance.now(),segments=ivory.legatoSegments(1);
                history.replaceState(null,'',location.pathname);
                return {count,segments,ms:performance.now()-start};
            })""")
            assert [r["segments"] for r in split] == [4000, 16000], split
            assert split[1]["ms"] < 2000, split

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
            page.wait_for_function("document.querySelector('#status').textContent==='中止しました'")
            assert page.locator("#saveResult").is_disabled()
            assert not errors, errors
            if len(sys.argv) > 2:
                screenshots(browser, f"http://127.0.0.1:{server.server_port}", Path(sys.argv[2]))
            browser.close()
    finally:
        server.shutdown()

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        # GitHub annotations show the failure without opening the job log.
        lines = [traceback.format_exc()[-2500:]]
        for item in DIAGNOSTICS:
            if isinstance(item, str):
                lines.append(item)
            else:
                try:
                    lines.append("status: " + item.locator("#status").inner_text(timeout=2000) + " @ " + item.url)
                except BaseException as e:
                    lines.append("status unavailable: " + str(e)[:200])
        message = "\n".join(lines[:1] + lines[-25:])[-6000:].replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print("::error title=browser_test failed::" + message, flush=True)
        raise

