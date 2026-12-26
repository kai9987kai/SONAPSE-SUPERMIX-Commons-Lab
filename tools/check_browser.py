"""File-only UI regression tests. Python Playwright is an optional dev dependency."""

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = [1366, 768, 390]


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def payload(obj, name="file.json"):
    return {"name": name, "mimeType": "application/json", "buffer": canonical(obj)}


def tampered_receipt(b):
    content = canonical(b)
    return payload(
        {
            "schema": "commons.receipt/1",
            "payload": content.decode(),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    )


def changed_header(path, mutate):
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[8:12])[0]
    header = json.loads(raw[12 : 12 + n])
    mutate(header)
    encoded = canonical(header)
    body = raw[:8] + struct.pack("<I", len(encoded)) + encoded + raw[12 + n : -32]
    return {
        "name": "damaged.commons",
        "mimeType": "application/octet-stream",
        "buffer": body + hashlib.sha256(body).digest(),
    }


def worst(a, b):
    assert len(a) == len(b)
    if isinstance(a[0], list):
        return max(worst(x, y) for x, y in zip(a, b, strict=True))
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def exercise(pw, name, exe, html, folder, real):
    launches = {"executable_path": str(exe)} if exe else {}
    browser = pw.chromium.launch(headless=True, **launches)
    context = browser.new_context(offline=True, accept_downloads=True, reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(15000)
    errors = []
    requests = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url.split(":")[0]))
    page.goto(html.resolve().as_uri())
    page.wait_for_selector("#arm")
    combined = page.evaluate("assets.bundles.map(b=>JSON.parse(b.payload).profile)") == [
        "smoke",
        "pilot",
        "confirm",
    ]
    if real and not combined:
        raise ValueError(
            "--real needs the combined lab. Run python tools/build.py --from-demo first."
        )
    if combined:
        assert "Sealed" in page.inner_text("#badge")
        page.get_by_role("button", name="Model bench").click()
        page.click("#showFixture")
        page.wait_for_selector("#precision")
        page.get_by_role("button", name="Compare").click()
    assert "Fixture" in page.inner_text("#badge")
    assert page.locator("#nav button").count() == 6
    assert page.evaluate("csvCell('=2+2')").startswith("\"'")
    assert '""' in page.evaluate("""csvCell('say "hi"')""")
    assert (
        page.evaluate("safeLink('javascript:alert(1)')") == ""
        and page.evaluate("safeLink('file:///x')") == ""
    )
    assert page.evaluate("safeLink('https://example.org')").startswith("<a")
    assert page.evaluate("!window.navigator.onLine")

    def until(expression, arg=None):
        # Keep the page CSP intact. Playwright's string wait predicate uses eval.
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if page.evaluate(expression, arg):
                return
            page.wait_for_timeout(40)
        raise AssertionError((expression, page.inner_text("#notice"), errors))

    def tab(title):
        page.get_by_role("button", name=title, exact=True).click()

    def screenshot(key, width):
        file = folder / f"{name}-{key}-{width}.png"
        page.screenshot(path=file, full_page=True)
        return file

    def width_ok():
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")

    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 900})
        tab("Compare")
        width_ok()
        screenshot("fixture", width)
        for view in ["Lesson replay", "Model bench", "Library", "Evidence"]:
            tab(view)
            width_ok()
    tab("Compare")
    page.click("#gapMode")
    assert page.get_attribute("#gapMode", "aria-pressed") == "true"
    page.focus("#probeBlock")
    page.keyboard.press("Home")
    assert page.is_disabled("#inspectBlock") and "Initial" in page.inner_text("#probeValue")
    page.keyboard.press("ArrowRight")
    page.keyboard.press("ArrowRight")
    assert "Block 2" in page.inner_text("#probeValue")
    page.click("#inspectBlock")
    assert page.input_value("#scrub") == "2"
    page.select_option("#base", "A")
    assert "A gain" in page.inner_text("#lesson")
    page.select_option("#base", "B")
    page.click("#prev")
    tab("Compare")
    page.select_option("#metric", "pep")
    page.select_option("#arm", "G")
    assert "Python PEPs" in page.inner_text("main")
    with page.expect_download() as dl:
        page.click("#csv")
    assert "Gain BPB" in dl.value.path().read_text(encoding="utf8")
    page.get_by_role("button", name="Lesson replay").focus()
    page.keyboard.press("Enter")
    page.focus("#scrub")
    page.keyboard.press("ArrowRight")
    assert page.input_value("#scrub") == "2"
    page.click("#play")
    until("document.querySelector('#scrub').value==='3'")
    page.click("#play")
    assert page.inner_text("#play") == "Play"
    page.click("#next")
    assert "8 / 64" in page.inner_text("#lesson")
    screenshot("lesson", 390)
    tab("Model bench")
    page.select_option("#precision", "int4")
    page.select_option("#against", "fp32")
    page.fill("#length", "512")
    page.click("#generate")
    page.click("#stop")
    assert page.inner_text("#genState") == "Stopped"
    page.click("#reset")
    assert page.inner_text("#generated") == ""
    page.fill("#prompt", "A café · 09\n")
    page.fill("#temp", "0")
    page.fill("#length", "24")
    page.click("#generate")
    until("document.querySelector('#generate').disabled===false")
    assert "Maximum logit" in page.inner_text("#top")
    page.get_by_text("Raw hex", exact=True).click()
    raw = page.inner_text("#raw")
    assert raw, (page.inner_text("#genState"), page.inner_text("#notice"))

    def test_model(path):
        expected = json.loads(path.with_suffix(".trace.json").read_bytes())
        page.set_input_files("#modelFile", path)
        until(
            "(fmt)=>document.getElementById('precision')?.value===fmt", arg=path.stem.split("-")[-1]
        )
        until("document.getElementById('notice').textContent.includes('Verified local package')")
        result = page.evaluate("input=>Runtime.trace(models[active],input)", expected["input"])
        h, z = (
            worst(result["hidden"], expected["hidden"]),
            worst(result["logits"], expected["logits"]),
        )
        assert h <= 1e-4 and z <= 1e-4 and result["greedy"] == expected["greedy"], (h, z)
        return {"hidden_max_abs": h, "logit_max_abs": z, "greedy": len(result["greedy"])}

    # Match the displayed fixture by package digests. A fresh build on another
    # CPU stack can have different weights from the demonstration in the ZIP.
    fixture_id = page.evaluate("data.data_id")
    hashes = page.evaluate("data.models.map(m=>m.sha256).sort()")
    for directory in (ROOT / "demo", ROOT / "runs/smoke/exports"):
        fixture = directory if directory.name == "demo" else directory.parent
        paths = sorted(directory.glob("C-7-*.commons"))
        passages = fixture / "fixture.passages.json"
        if (
            len(paths) == 4
            and passages.is_file()
            and json.loads(passages.read_bytes())["data_id"] == fixture_id
            and all(f.with_suffix(".trace.json").is_file() for f in paths)
            and sorted(hashlib.sha256(f.read_bytes()).hexdigest() for f in paths) == hashes
        ):
            break
    else:
        raise ValueError("No matching fixture files and traces in demo/ or runs/smoke/.")
    traces = {}
    for path in paths:
        if path.name == "C-7-int4.commons":
            expected = json.loads(path.with_suffix(".trace.json").read_bytes())
            assert raw == bytes(expected["greedy"]).hex(), raw
        traces[path.stem] = test_model(path)
    assert len(traces) == 4
    original_model = directory / "C-7-int4.commons"
    for change, message in [
        (lambda h: h["tensors"][1].update(offset=0), "Invalid tensor layout"),
        (lambda h: h.update(layers=2), "width-96 v1 GRU"),
    ]:
        page.set_input_files("#modelFile", changed_header(original_model, change))
        until("(s)=>document.getElementById('notice').textContent.includes(s)", message)
    page.set_input_files(
        "#modelFile",
        {"name": "bad.commons", "mimeType": "application/octet-stream", "buffer": b"bad"},
    )
    until("document.getElementById('notice').textContent.includes('.commons v1')")
    tab("Library")
    assert "43 seeds" in page.inner_text("#hits")
    page.fill("#query", "ghostquay9999")
    page.press("#query", "Enter")
    assert "No evidence" in page.inner_text("#hits")
    index = json.loads((fixture / "fixture.passages.json").read_bytes())
    index.pop("digest")
    injection = '<img src=x onerror="window.pwned=1">'
    item = index["passages"][0]
    item.update(text="uniqueproof " + injection, title=injection, url="javascript:alert(1)")
    item["end"] = item["start"] + len(item["text"])
    index["digest"] = hashlib.sha256(canonical(index)).hexdigest()
    page.set_input_files("#libFile", payload(index))
    until("document.getElementById('notice').textContent.includes('Training index verified')")
    page.fill("#query", "uniqueproof")
    page.click("#search")
    assert injection in page.inner_text("#hits")
    assert not page.locator("#hits img,#hits a").count() and not page.evaluate("!!window.pwned")
    with page.expect_download() as dl:
        page.click("#brief")
    assert json.loads(dl.value.path().read_bytes())["evidence"][0]["id"] == item["id"]
    index["passages"][0]["split"] = "test"
    del index["digest"]
    index["digest"] = hashlib.sha256(canonical(index)).hexdigest()
    page.set_input_files("#libFile", payload(index))
    until("document.getElementById('notice').textContent.includes('Invalid training passage')")
    tab("Evidence")
    with page.expect_download() as dl:
        page.click("#download")
    original = json.loads(dl.value.path().read_bytes())
    for change, message in [
        (lambda b: b["runs"][2]["trace"][2].update(row=17), "Invalid recorded lesson"),
        (
            lambda b: b["runs"][7]["trace"][0].update(row=b["runs"][7]["trace"][0]["source"]),
            "Lesson disagrees",
        ),
        (lambda b: b["analysis"]["primary"].update(wins=7), "Summary disagrees"),
        (
            lambda b: b["runs"][1]["score"]["pooled"].update(correct=-1),
            "Inconsistent score counters",
        ),
        (lambda b: b["models"][0].update(origin="1" * 64), "Model is not bound"),
    ]:
        bad = json.loads(original["payload"])
        change(bad)
        page.set_input_files("#runFile", tampered_receipt(bad))
        until("(s)=>document.getElementById('notice').textContent.includes(s)", message)
        assert page.evaluate("selected===0")
    page.set_input_files("#runFile", payload(original))
    until("document.getElementById('notice').textContent.includes('Local receipt loaded')")
    assert page.evaluate("Object.keys(models).length===0&&library===null")
    page.set_input_files("#runFile", payload({"schema": "bad"}))
    until("document.getElementById('notice').textContent.includes('checksum')")
    body = json.loads(original["payload"])
    body["runs"].pop()
    original["payload"] = canonical(body).decode()
    original["sha256"] = hashlib.sha256(canonical(body)).hexdigest()
    page.set_input_files("#runFile", payload(original))
    until("document.getElementById('notice').textContent.includes('Incomplete receipt')")
    page.evaluate("""()=>{const dt=new DataTransfer();dt.items.add(new File([new Uint8Array(16777217)],'huge.json'));
          const f=document.querySelector('#runFile');f.files=dt.files;f.dispatchEvent(new Event('change'))}""")
    until("document.getElementById('notice').textContent.includes('16 MiB')")
    page.select_option("#dataset", "0")
    until("selected===0&&library!==null")
    if combined:
        page.set_viewport_size({"width": 1366, "height": 900})
        pilot = ROOT / ("runs/pilot/import.commons.json" if real else "demo/pilot.commons.json")
        page.set_input_files("#runFile", pilot)
        until("data.profile==='pilot'")
        tab("Branch diagnostic")
        assert "excess" in page.inner_text("main").lower()
        page.select_option("#dataset", "1")
        until("selected===1 && data.profile==='pilot'")
        tab("Branch diagnostic")
        screenshot("branch", 1366)
        for width in [390, 768, 1366]:
            page.set_viewport_size({"width": width, "height": 900})
            width_ok()
        tab("Lesson replay")
        page.click("#mixed")
        assert int(page.input_value("#scrub")) > 0
        page.select_option("#arm", "G")
        page.focus("#scrub")
        page.keyboard.press("End")
        assert page.input_value("#scrub") == "64" and "8 / 64" in page.inner_text("#lesson")
        if real:
            tab("Model bench")
            for path in sorted((ROOT / "runs/pilot/exports").glob("*.commons")):
                traces[path.stem] = test_model(path)
            assert len(traces) == 12
            local_models = ROOT / "runs/pilot/exports"
            page.set_input_files(
                "#modelFile",
                [local_models / "B-19-int8.commons", local_models / "C-19-int4.commons"],
            )
            until("document.getElementById('notice').textContent.includes('same checkpoint')")
            assert page.evaluate("models[active].h.source===data.runs.find(r=>r.arm==='C').tensor")
            page.select_option("#against", "fp32")
            page.click("#generate")
            until("document.querySelector('#generate').disabled===false")
            screenshot("model", 1366)
            tab("Library")
            page.set_input_files("#libFile", ROOT / "local/reference.passages.json")
            until(
                "document.getElementById('notice').textContent.includes('Training index verified')"
            )
            assert page.locator("#hits article").count() > 0
            pending = ROOT / "runs/confirm/before-import.commons.json"
            if pending.is_file():
                page.set_input_files("#runFile", pending)
                until("data.profile==='confirm' && !data.sealed")
                assert "Awaiting evaluation" in page.inner_text("main")
                assert "Frozen verdict" not in page.inner_text("main")
        current = ROOT / (
            "runs/confirm/import.commons.json" if real else "demo/confirm.commons.json"
        )
        page.set_input_files("#runFile", current)
        until("data.profile==='confirm' && data.sealed")
        assert "Frozen verdict" in page.inner_text("main")
        assert not page.get_by_role("button", name="Branch diagnostic").count()
        page.select_option("#dataset", "2")
        until("selected===2 && data.sealed")
        assert "Sealed results by domain" in page.inner_text("main")
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 900})
            tab("Compare")
            width_ok()
            screenshot("confirm", width)
        page.select_option("#seed", "307")
        assert page.locator("main table").first.locator("tbody tr").count() == 1
        page.click("#gapMode")
        page.focus("#probeBlock")
        page.keyboard.press("ArrowLeft")
        assert "Block 127" in page.inner_text("#probeValue")
        page.click("#inspectBlock")
        assert page.input_value("#seed") == "307" and page.input_value("#scrub") == "127"
        for width in WIDTHS:
            page.set_viewport_size({"width": width, "height": 900})
            for view in ("Lesson replay", "Evidence", "Library", "Model bench"):
                tab(view)
                width_ok()
        case = json.loads(json.loads(current.read_bytes())["payload"])
        case["analysis"]["criteria"]["min_gain"] = not case["analysis"]["criteria"]["min_gain"]
        page.set_input_files("#runFile", tampered_receipt(case))
        until("document.getElementById('notice').textContent.includes('Verdict disagrees')")
    info = dict(
        engine=browser.version,
        widths=WIDTHS,
        offline=True,
        errors=errors,
        schemes=sorted(set(requests)),
        traces=traces,
        real=real,
        combined=combined,
        fixture_origin=directory.relative_to(ROOT).as_posix(),
    )
    browser.close()
    assert not errors and set(requests) <= {"file", "blob", "data"}, (errors, requests)
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--html", type=Path, default=ROOT / "dist/Commons-Lab.html")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--engine", choices=["all", "chrome", "edge", "chromium"], default="all")
    args = parser.parse_args()
    if args.out is None:
        args.out = ROOT / ("local/browser" if args.real else "local/browser-fixture")
    args.out.mkdir(exist_ok=True, parents=True)
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge = next(
        Path(r"C:\Program Files (x86)\Microsoft\EdgeCore").glob("*/msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    )
    available = {k: v for k, v in (("chrome", chrome), ("edge", edge)) if v.is_file()}
    if not available or args.engine == "chromium":
        available = {"chromium": None}
    if args.engine != "all" and args.engine not in available:
        parser.error(
            f"Could not locate {args.engine}. Try --engine chromium with Playwright Chromium installed."
        )
    engines = available if args.engine == "all" else {args.engine: available[args.engine]}
    with sync_playwright() as pw:
        for name, exe in engines.items():
            info = exercise(pw, name, exe, args.html, args.out, args.real)
            info["html_sha256"] = hashlib.sha256(args.html.read_bytes()).hexdigest()
            (args.out / f"{name}.json").write_bytes(canonical(info))
            print(name, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
