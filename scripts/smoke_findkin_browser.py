"""Run a real Edge browser smoke test against a started localhost FindKin server."""
import argparse
from base64 import b64decode
from contextlib import closing
import json
from pathlib import Path
import subprocess
import tempfile
import time
from urllib.request import urlopen

import websocket


class Browser:
    def __init__(self, connection):
        self.connection = connection
        self.sequence = 0
        self.errors = []
        self.failed_responses = []
        self.requests = []

    def call(self, method, **params):
        self.sequence += 1
        self.connection.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        while True:
            message = json.loads(self.connection.recv())
            event = message.get("method")
            if event == "Runtime.exceptionThrown":
                details = message["params"]["exceptionDetails"]
                self.errors.append(details.get("exception", {}).get("description", details["text"]))
            if event == "Runtime.consoleAPICalled" and message["params"]["type"] == "error":
                self.errors.append(str(message["params"]["args"]))
            if event == "Network.requestWillBeSent":
                self.requests.append(message["params"]["request"]["url"])
            if event == "Network.responseReceived":
                response = message["params"]["response"]
                if response["status"] >= 400:
                    self.failed_responses.append((response["status"], response["url"]))
            if message.get("id") == self.sequence:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message.get("result", {})

    def js(self, expr):
        result = self.call("Runtime.evaluate", expression=expr, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def wait(self, expr, timeout=20):
        return until(lambda: self.js(expr), timeout, expr)

    def click(self, label):
        self.wait("Array.from(document.querySelectorAll('button,a')).some(element => "
                  + "element.textContent.trim() === " + json.dumps(label) + " && !element.disabled)")
        self.js("Array.from(document.querySelectorAll('button,a')).find(element => "
                + "element.textContent.trim() === " + json.dumps(label) + " && !element.disabled).click()")

    def route(self, name, title):
        self.js("location.hash=" + json.dumps(name))
        self.wait("document.querySelector('h1')?.textContent === " + json.dumps(title))

    def screenshot(self, path):
        path.write_bytes(b64decode(self.call("Page.captureScreenshot", format="png")["data"]))


def until(operation, timeout, description):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        answer = operation()
        if answer:
            return answer
        time.sleep(.15)
    raise RuntimeError(f"Timed out waiting for {description}")


def response_json(url):
    with urlopen(url, timeout=2) as response:
        return json.load(response)


def key(browser, name, code):
    text_payload = {"text": "\r", "unmodifiedText": "\r"} if name == "Enter" else {}
    browser.call("Input.dispatchKeyEvent", type="keyDown", key=name, code=name,
                 windowsVirtualKeyCode=code, nativeVirtualKeyCode=code, **text_payload)
    browser.call("Input.dispatchKeyEvent", type="keyUp", key=name, code=name,
                 windowsVirtualKeyCode=code, nativeVirtualKeyCode=code)


def set_file(browser, path):
    doc = browser.call("DOM.getDocument")["root"]["nodeId"]
    node = browser.call("DOM.querySelector", nodeId=doc, selector="input[type=file]")["nodeId"]
    browser.call("DOM.setFileInputFiles", nodeId=node, files=[str(path)])


def drop_file(browser, payload, name, mime="image/png"):
    script = r"""(() => {
        const data = new DataTransfer();
        data.items.add(new File([Uint8Array.from(atob(PAYLOAD), x => x.charCodeAt(0))], NAME, {type: TYPE}));
        document.querySelector('.drop-zone').dispatchEvent(new DragEvent('drop', {bubbles:true, cancelable:true, dataTransfer:data}));
    })()"""
    from base64 import b64encode
    browser.js(script.replace("PAYLOAD", json.dumps(b64encode(payload).decode()))
               .replace("NAME", json.dumps(name)).replace("TYPE", json.dumps(mime)))


def choose_example(browser, label):
    browser.wait("document.querySelector('select')?.options.length === 9")
    browser.js("(() => {const select = document.querySelector('select'); select.value = "
               + json.dumps(label) + "; select.dispatchEvent(new Event('change',{bubbles:true}));})()")


def smoke(browser, base, scratch, screenshots):
    for domain in ("Page", "Runtime", "DOM", "Network"):
        browser.call(domain + ".enable")
    browser.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
    browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1020, deviceScaleFactor=1, mobile=False)
    browser.call("Page.bringToFront")
    browser.call("Page.navigate", url=base)
    browser.wait("document.body.innerText.includes('Local model ready')")
    browser.wait("document.querySelector('h1').textContent === 'Connecting Families Through Responsible AI'")
    browser.wait("performance.getEntriesByType('resource').some(e => e.name.includes('foothills'))")
    if screenshots:
        browser.screenshot(screenshots / "findkin-refined-desktop.png")

    browser.js("document.querySelector('.skip-link').focus()")
    key(browser, "Enter", 13)
    browser.wait("document.activeElement.id === 'main'")
    browser.js("document.querySelector('.home-technical summary').click()")
    browser.wait("document.querySelector('.home-technical[open] .metrics')?.innerText.includes('25.0%')")

    gallery = response_json(base + "/api/gallery")
    with urlopen(base + gallery["references"][0]["image"]) as response:
        payload = response.read()
    reference = scratch / "authorized-reference.png"
    reference.write_bytes(payload)
    browser.click("Start Photo Search")
    browser.wait("document.querySelector('h1')?.textContent === 'Photo Search'")
    assert browser.js("document.querySelector('button[type=submit]').disabled")
    if screenshots:
        browser.screenshot(screenshots / "findkin-refined-photo-search.png")
    for file, filename, expected in (
        (b"no", "unsupported.gif", "Choose a JPEG or PNG"),
        (b"x" * (8 * 1024 * 1024 + 1), "large.jpg", "no larger than 8 MiB"),
    ):
        invalid = scratch / filename
        invalid.write_bytes(file)
        set_file(browser, invalid)
        browser.wait("document.querySelector('[role=alert]')?.innerText.includes(" + json.dumps(expected) + ")")
    corrupt = scratch / "corrupted.jpg"
    corrupt.write_bytes(b"\xff\xd8broken")
    set_file(browser, corrupt)
    browser.click("Search photo")
    browser.wait("document.querySelector('[role=alert]')?.innerText.includes('could not be decoded')")

    browser.click("Reset")
    drop_file(browser, payload, "authorized-reference.png")
    browser.wait("document.querySelector('.query-preview img')?.naturalWidth > 0")
    browser.click("Search photo")
    browser.wait("document.querySelectorAll('.ranking li').length === 5")
    assert browser.js("document.querySelector('.notice.accepted')?.innerText.includes('human review')")
    browser.wait("Array.from(document.querySelectorAll('.ranking img')).every(img => img.complete && img.naturalWidth)")
    browser.js("document.querySelector('.result-details summary').click()")
    browser.wait("document.querySelector('.result-details[open]')?.innerText.includes('frozen cutoff')")
    browser.js("document.querySelector('.ranking button').click()")
    browser.wait("document.querySelectorAll('.visual-grid figure img').length === 3")
    assert browser.js("document.querySelector('h1').textContent === 'Explain a Result'")

    browser.route("search", "Photo Search")
    for example, decision in (("FK-003", "rejected"), ("FK-022", "accepted"), ("FK-003", "rejected")):
        choose_example(browser, example)
        browser.click("Search photo")
        browser.wait(f"document.querySelector('.notice.{decision}') !== null")
    browser.click("Reset")
    assert browser.js("!document.querySelector('.query-preview') && !document.querySelector('.ranking')")

    browser.js("""(() => {
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 64;
      const context = canvas.getContext('2d'); context.fillStyle = '#497377'; context.fillRect(0, 0, 64, 64);
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(atob(canvas.toDataURL().split(',')[1]), x => x.charCodeAt(0))], 'non-face.png', {type:'image/png'}));
      document.querySelector('.drop-zone').dispatchEvent(new DragEvent('drop', {bubbles:true, dataTransfer:data}));
    })()""")
    browser.click("Search photo")
    browser.wait("document.querySelectorAll('.ranking li').length === 5")
    assert browser.js("document.querySelector('main').innerText.includes('does not check whether a face is present')")
    latencies = browser.js("""(async () => {
      const result = [];
      for(let i=0;i<16;i++) result.push((await (await fetch('/api/examples/FK-022/inference', {method:'POST'})).json()).latency_ms);
      return result;
    })()""")
    assert all(0 < x < 1000 for x in latencies)

    browser.route("gallery", "Reference Gallery")
    browser.wait("document.querySelectorAll('.image-card').length === 80")
    browser.js("document.querySelector('.image-card').click()")
    browser.wait("document.querySelector('dialog')?.open")
    key(browser, "Escape", 27)
    browser.wait("!document.querySelector('dialog')?.open")

    browser.route("robustness", "Image Robustness Lab")
    browser.wait("document.querySelectorAll('input[type=range]').length === 4")
    browser.js("document.querySelector('input[type=range]').focus()")
    for _ in range(10):
        key(browser, "ArrowLeft", 37)
    browser.wait("document.querySelector('.slider-list strong')?.textContent === '50%'")
    browser.click("Apply and compare")
    browser.wait("document.querySelectorAll('.ranking').length === 2")
    assert browser.js("document.querySelectorAll('.ranking .tabular')[0].textContent !== document.querySelectorAll('.ranking .tabular')[5].textContent")

    browser.route("analytics", "Research Results")
    browser.wait("document.querySelectorAll('.recharts-wrapper').length >= 2")
    assert browser.js("document.querySelector('.metrics').innerText.includes('53.0%')")
    for label in ("Training and ablations", "Calibration", "Robustness and efficiency"):
        browser.click(label)
        browser.wait("document.querySelectorAll('.recharts-wrapper').length >= 2")
    browser.click("Photo quality study")
    browser.wait("document.querySelector('main').innerText.includes('98.1%')")
    browser.route("model", "Model Details")
    browser.wait("document.body.innerText.includes('159,360')")
    browser.route("about", "About FindKin")
    assert browser.js("document.body.innerText.includes('Academic context')")

    for width in (768, 390):
        browser.call("Emulation.setDeviceMetricsOverride", width=width, height=844, deviceScaleFactor=1, mobile=True)
        browser.route("home", "Connecting Families Through Responsible AI")
        browser.wait(f"document.documentElement.clientWidth === {width}")
        assert browser.js("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        browser.js("document.querySelector('.mobile-menu').focus()")
        key(browser, "Enter", 13)
        browser.wait("document.querySelector('aside.open') !== null")
        assert browser.js("document.activeElement.classList.contains('mobile-close')")
        key(browser, "Escape", 27)
        browser.wait("!document.querySelector('aside.open') && document.activeElement.classList.contains('mobile-menu')")
    browser.js("document.querySelector('[aria-label=\"Dark theme\"]').focus()")
    key(browser, "Enter", 13)
    browser.wait("document.documentElement.dataset.theme === 'dark'")
    browser.call("Page.reload")
    browser.wait("document.documentElement.dataset.theme === 'dark' && !!document.querySelector('.hero-visual')")
    if screenshots:
        browser.screenshot(screenshots / "findkin-refined-mobile-dark.png")
    browser.js("document.querySelector('[aria-label=\"Dark theme\"]').click()")
    browser.wait("document.documentElement.dataset.theme === 'light'")
    if screenshots:
        browser.screenshot(screenshots / "findkin-refined-mobile.png")

    expected_error = [(422, base + "/api/inference")]
    assert not browser.errors, browser.errors
    assert browser.failed_responses == expected_error, browser.failed_responses
    assert not [url for url in browser.requests if url.startswith("http") and not url.startswith(base + "/")]
    from statistics import median
    print(f"Retrieval CPU model and ranking, 16 calls: median={median(latencies):.3f} ms, range={min(latencies):.3f}–{max(latencies):.3f} ms")
    print("Edge passed all eight routes, repeated and dragged uploads, invalid files, non-face disclosure, both decisions, Grad-CAM, gallery, keyboard robustness, analytics, tablet/mobile, keyboard themes and localhost-only networking.")


def debug_tabs(port):
    try:
        return response_json(f"http://127.0.0.1:{port}/json/list")
    except (OSError, ValueError):
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--edge", type=Path, default=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"))
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    assert response_json(args.url + "/api/health")["ready"]
    with tempfile.TemporaryDirectory(prefix="findkin-smoke-") as directory:
        scratch = Path(directory)
        profile = scratch / "edge"
        process = subprocess.Popen([
            str(args.edge), "--headless=new", "--disable-gpu", "--disable-extensions",
            "--no-first-run", "--disable-background-networking", "--remote-debugging-port=0",
            f"--user-data-dir={profile}", "about:blank",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_file = profile / "DevToolsActivePort"
            until(port_file.is_file, 15, "Edge debugging port")
            port = int(port_file.read_text().splitlines()[0])
            tabs = until(lambda: debug_tabs(port), 15, "Edge page target")
            target = next(tab for tab in tabs if tab["type"] == "page")
            with closing(websocket.create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=10)) as connection:
                smoke(Browser(connection), args.url, scratch, args.screenshots)
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
