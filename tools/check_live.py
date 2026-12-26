"""Check browser-only and loopback training with real CPU updates and no external requests."""

import argparse
import hashlib
import http.client
import json
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright
from recheck import live_trace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WIDTHS = (1366, 768, 390)


def until(page, expression, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if page.evaluate(expression):
            return
        page.wait_for_timeout(60)
    raise AssertionError((expression, page.inner_text("#main")[:550], page.inner_text("#notice")))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(page, button):
    with page.expect_download() as dl:
        page.click("#" + button)
    return dl.value.path().read_bytes()


def check_trace(page, n, paired, output):
    raw = save(page, "liveJson")
    b = json.loads(raw)
    summary = live_trace(b)
    assert summary["policy_blocks"] == n * (2 if paired else 1)
    output.write_bytes(raw)
    assert b["schema"] == "commons.live-trace/1" and sha(b["payload"].encode()) == b["sha256"]
    rec = json.loads(b["payload"])
    assert rec["count"] == len(rec["rows"]) == n and "sample" not in rec
    assert rec["settings"]["paired"] == paired
    t = rec["rows"]
    assert sorted(e["source"] for e in t[:3]) == [0, 1, 2]
    for i, e in enumerate(t):
        assert e["block"] == i + 1 and e["bytes"] == (i + 1) * 8192
        assert e["before"] == (t[i - 1]["probe"] if i else rec["initial"])
        assert "updates" not in e and "text" not in e
        if i < 3:
            assert e["forced"] and e["roll"] is None
        else:
            assert abs(sum(e["p"]) - 1) < 1e-9
            assert sum(e["p"][: e["source"]]) <= e["roll"] < sum(e["p"][: e["source"] + 1])
            assert min(e["p"]) >= 0.2 / 3 - 1e-10
            assert len(e["replayed"]) == (8 if rec["settings"]["arm"] == "G" else 0)
        if paired:
            assert e["reference"]["bytes"] == e["bytes"]
            if i < 3:
                assert e["reference"]["probe"] == e["probe"]
            else:
                assert e["reference"]["p"] == [1 / 3] * 3
    csv = save(page, "liveCsv").decode("utf8").splitlines()
    assert len(csv) == n + 1 and "Draw" in csv[0]
    return rec


def probe_http(server):
    def call(method, endpoint, headers=None, data=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request(method, endpoint, body=data, headers=headers or {})
            r = conn.getresponse()
            assert "Access-Control-Allow-Origin" not in r.headers
            assert r.headers.get("Cache-Control") == "no-store"
            r.read()
            return r.status
        finally:
            conn.close()

    assert call("GET", "/api/live") == 200
    navigation = {
        "Sec-Fetch-Site": "cross-site",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Dest": "document",
    }
    assert call("GET", "/", navigation) == 200
    assert call("GET", "/api/live", navigation) == 403
    assert call("GET", "/api/model", navigation) == 403
    assert call("POST", "/api/control", navigation, b"{}") == 403
    assert call("GET", "/api/live", {"Origin": "https://example.org"}) == 403
    assert call("GET", "/api/live", {"Host": "example.org"}) == 403
    for _ in range(12):
        assert call("POST", "/api/control", data=b"{}") == 403
    for path in ("/local/three/train.bin", "/../.env", "/runs/live", "/api/live?after=-1&foo=2"):
        assert call("GET", path) in (400, 404)
    headers = {
        "Origin": "http://" + server.authority,
        "X-Commons-Control": server.key,
        "Content-Type": "application/json",
    }
    for data in (b"{", b"[]", b"0" * 1234, b'{"run":"x","action":"pause"}'):
        assert call("POST", "/api/control", headers, data) == 400


@contextmanager
def localhost(root, output, html):
    from commons_lab.live_server import LocalServer, exclusive
    from commons_lab.live_controller import Controller

    settings = dict(seed=19, blocks=24, arm="G", paired=False)
    with LocalServer(0, html.read_bytes()) as server, exclusive(output):
        controller = server.controller = Controller(root, output, settings, pace=500)
        serving = threading.Thread(target=server.serve_forever, daemon=True)
        serving.start()
        try:
            probe_http(server)
            yield "http://" + server.authority + "/#live"
        finally:
            server.shutdown()
            serving.join()
            controller.close()


def exercise(browser, name, url, out, native):
    context = browser.new_context(
        offline=not native,
        viewport={"width": 1366, "height": 860},
        accept_downloads=True,
        reduced_motion="reduce",
    )
    page = context.new_page()
    page.set_default_timeout(25000)
    errors = []
    requests = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(urlsplit(request.url)))
    page.goto(url)

    def field(ident):
        return page.inner_text("#" + ident)

    def wait_phase(phase):
        until(page, f"document.getElementById('liveIndicator')?.textContent==='{phase}'")

    def toggle():
        page.click("#liveToggle")

    def num():
        return int(field("liveAt").split(" / ")[1])

    def shots(kind):
        for w in WIDTHS:
            page.set_viewport_size({"width": w, "height": 850})
            page.wait_for_timeout(120)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
            assert page.evaluate("""[...document.querySelectorAll("#liveRoot button, #liveRoot select")]
               .every(x=>x.hidden||x.getBoundingClientRect().right<=innerWidth+1)""")
            page.screenshot(path=out / f"{name}-{kind}-{w}.png", full_page=True)
        page.set_viewport_size({"width": 1366, "height": 850})

    wait_phase("Ready")
    assert ("80,544" if native else "9,768") in field("liveSubtitle")
    assert "Initial" in field("liveCurve")
    page.focus("#liveStep")
    page.keyboard.press("Enter")
    wait_phase("Paused")
    assert num() == 1 and "Warm-up" in field("livePick")
    page.select_option("#livePace", "500")
    toggle()
    until(page, "document.getElementById('liveAt').textContent.split(' / ')[1]>=6")
    assert "interval" in field("livePick") or "Draw" in field("livePick")
    page.click("#liveReplays summary")
    n = num()
    until(page, f"document.getElementById('liveAt').textContent.split(' / ')[1]>{n}")
    assert page.locator("#liveReplays details").get_attribute("open") is not None
    page.click("#liveReplays summary")
    page.focus("#liveCursor")
    page.keyboard.press("Home")
    assert field("liveAt").startswith("Block 1 /") and "inspecting" in field("livePick").lower()
    assert "Warm-up" in field("livePick")
    n = num()
    until(page, f"document.getElementById('liveAt').textContent.split(' / ')[1]>{n}")
    assert field("liveAt").startswith("Block 1 /")
    page.click("#liveFollow")
    page.select_option("#liveMetric", "1")
    assert "PEP" in field("liveCurve")
    page.select_option("#liveMetric", "-1")
    page.evaluate("scrollTo(0,0)")
    page.screenshot(path=out / f"{name}-training.png")
    toggle()
    wait_phase("Paused")
    n = num()
    assert n >= 8
    page.wait_for_timeout(640)
    assert n == num()
    page.get_by_role("button", name="Compare", exact=True).click()
    assert page.locator("#studyToolbar").is_visible()
    page.get_by_role("button", name="Live training", exact=True).click()
    wait_phase("Paused")
    assert n == num()
    if native:
        page.reload()
        wait_phase("Paused")
        assert n == num()
    shots("paused")
    candidate = check_trace(page, n, False, out / f"{name}-pause.json")
    assert ("torch" if native else "worker") == candidate["engine"]
    if native:
        from commons_lab.portable import unpack

        assert "ready to save" in field("liveRecord")
        package = save(page, "liveWeights")
        h, _ = unpack(package)
        assert h["format"] == "int8" and h["source"] == candidate["rows"][-1]["tensor"]
    else:
        assert not page.locator("#liveWeights").count()
    page.select_option("#livePace", "0")
    page.click("#liveSettings")
    page.select_option("#liveArm", "B")
    assert page.is_disabled("#livePair")
    page.select_option("#liveArm", "C")
    page.check("#livePair")
    page.fill("#liveSeed", "19")
    page.fill("#liveBudget", "8")
    page.locator("#liveForm button[type=submit]").click()
    wait_phase("Complete")
    assert num() == 8 and "Gain over B" in field("liveCurve")
    paired = check_trace(page, 8, True, out / f"{name}-pair.json")
    assert candidate["run"] != paired["run"]
    assert paired["settings"]["arm"] == "C" and paired["initial"] == candidate["initial"]
    assert sum(paired["rows"][-1]["probe"]) < sum(paired["initial"])
    assert page.is_disabled("#liveStep") and page.is_disabled("#liveToggle")
    assert "8 of 8 blocks complete" in page.locator("#liveBar").get_attribute("aria-valuetext")
    assert page.is_enabled("#liveSettings")
    if native:
        assert "ready to save" in field("liveRecord")
    shots("paired")
    assert all(
        x.scheme in ("file", "blob", "data")
        or (native and x.netloc == urlsplit(url).netloc and x.scheme == "http")
        for x in requests
    )
    assert not errors, errors
    context.close()
    return dict(
        kind=candidate["engine"],
        source=candidate["namespace"],
        widths=WIDTHS,
        schemes=sorted({x.scheme for x in requests}),
        errors=errors,
        pause_at=n,
        initial=candidate["initial"],
        paired_final=paired["rows"][-1]["probe"],
        equal_final=paired["rows"][-1]["reference"]["probe"],
        paired_blocks=8,
        reload_verified=native,
        exported_int8=native,
        trace_and_csv=True,
        independently_replayed=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path, default=ROOT / "dist/Commons-Lab.html")
    p.add_argument("--out", type=Path, default=ROOT / "local/live-browser")
    p.add_argument(
        "--data",
        type=Path,
        help="explicit local pack for the server (defaults to a disposable fixture)",
    )
    p.add_argument("--file-only", action="store_true")
    p.add_argument("--engine", choices=["all", "chrome", "edge", "chromium"], default="all")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    options = {
        "chrome": Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        "edge": next(
            Path(r"C:\Program Files (x86)\Microsoft\EdgeCore").glob("*/msedge.exe"),
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        ),
    }
    engines = {k: v for k, v in options.items() if v.exists()}
    if not engines or args.engine == "chromium":
        engines = {"chromium": None}
    if args.engine != "all":
        engines = {args.engine: engines[args.engine]}
    with (
        tempfile.TemporaryDirectory(prefix="live QA β ", dir=args.out) as folder,
        sync_playwright() as pw,
    ):
        tmp = Path(folder)
        if not args.file_only and not args.data:
            from commons_lab.stage import prepare

            args.data = tmp / "fixture"
            prepare(tmp / "inputs", args.data, fixture=True)
        for name, exe in engines.items():
            browser = pw.chromium.launch(
                headless=True, **({"executable_path": str(exe)} if exe else {})
            )
            summary = dict(browser=browser.version, html_sha256=sha(args.html.read_bytes()))
            summary["offline"] = exercise(
                browser, name + "-file", args.html.resolve().as_uri() + "#live", args.out, False
            )
            if not args.file_only:
                with localhost(args.data, tmp / name, args.html) as url:
                    summary["local"] = exercise(browser, name + "-cpu", url, args.out, True)
            browser.close()
            (args.out / (name + ".json")).write_bytes(
                json.dumps(summary, sort_keys=True, indent=2).encode() + b"\n"
            )
            print(name, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
