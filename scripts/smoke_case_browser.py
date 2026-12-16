"""Verify the case UI in Edge against two fresh localhost server processes."""
import argparse
from contextlib import closing, contextmanager
from base64 import b64decode, b64encode
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import websocket

from scripts.seed_case_demo import synthetic_attachment
from scripts.smoke_findkin_browser import Browser, debug_tabs, response_json, set_file, until


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def server(profile, port):
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "FINDKIN_CASE_DIR": str(profile), "FINDKIN_CASE_DEMO": "1"}
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "findkin.web:app", "--port", str(port), "--no-access-log"],
            env=env, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        def ready():
            if process.poll() is not None:
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace"))
            try:
                return response_json(base + "/api/cases/config")["demo_reviewer"]
            except (OSError, ValueError):
                return False
        try:
            until(ready, 40, "FindKin startup")
            yield base
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def fill(browser, selector, value, change=False):
    event = "change" if change else "input"
    browser.js(f"""(() => {{
      const field = document.querySelector({json.dumps(selector)});
      Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set.call(field, {json.dumps(value)});
      field.dispatchEvent(new Event({json.dumps(event)}, {{bubbles:true}}));
    }})()""")


def push_file(browser, path):
    data = json.dumps(b64encode(path.read_bytes()).decode("ascii"))
    browser.js("""(() => {
      const attachment = document.querySelector('.case-attachment');
      const files = new DataTransfer();
      files.items.add(new File([Uint8Array.from(atob(PHOTO), byte => byte.charCodeAt(0))],
        'fictional-attachment.png', {type:'image/png'}));
      attachment.dispatchEvent(new DragEvent('drop', {bubbles:true, cancelable:true, dataTransfer:files}));
    })()""".replace("PHOTO", data))


def report(browser, kind, place, attachment=None, drag=False):
    values = {"occurred": "2024-03-07" if kind == "missing" else "2024-03-08T15:30",
              "location": place, "age": "24", "clothing": "Mint jacket",
              "distinguishing": "Orange scarf", "notes": "Fictional classroom case.",
              "contact": "fictional-contact@example.test"}
    if kind == "missing":
        values["name"] = "Fictional Avery Linden"
    for field, value in values.items():
        fill(browser, f'[name={field}]', value)
    if attachment:
        if drag:
            push_file(browser, attachment)
        else:
            set_file(browser, attachment)
        browser.wait("document.querySelector('.case-attachment img')?.naturalWidth > 0")
    browser.js("document.querySelector('[name=consent]').click()")
    browser.click("Submit report")
    browser.wait("document.querySelector('h1')?.textContent === 'Your report was saved'")
    case_id, token = browser.js("Array.from(document.querySelectorAll('.reference-value input'), el => el.value)")
    assert len(case_id) == 19 and len(token) == 43
    return case_id, token


def screenshot(browser, directory, name):
    if directory:
        browser.screenshot(directory / name)


def open_reviewer(browser):
    browser.route("cases", "Reviewer workspace")
    browser.click("Enter Reviewer Workspace")
    browser.wait("document.querySelector('.review-monitor') !== null")


def smoke(browser, scratch, screenshots):
    for domain in ("Page", "Runtime", "DOM", "Network"):
        browser.call(domain + ".enable")
    browser.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "light"}])
    browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)
    profile = scratch / "case-workspace"
    attachment = scratch / "fictional-found.png"
    attachment.write_bytes(b64decode(synthetic_attachment("#9ac5b0")))
    missing_photo = scratch / "fictional-missing.png"
    missing_photo.write_bytes(b64decode(synthetic_attachment("#badbd1")))
    port = free_port()
    with server(profile, port) as base:
        research_ready = response_json(base + "/api/health")["ready"]
        browser.call("Page.navigate", url=base)
        browser.wait("document.querySelector('h1') !== null")
        browser.wait("performance.getEntriesByType('resource').some(e => e.name.includes('foothills'))")
        screenshot(browser, screenshots, "findkin-monitor-home.png")
        browser.click("I Found Someone")
        browser.wait("document.querySelector('[name=location]') !== null")
        assert browser.js("!document.querySelector('[name=operator-key]')")
        set_file(browser, attachment)
        browser.wait("document.querySelector('.case-attachment img')?.naturalWidth > 0")
        browser.click("Remove attachment")
        browser.wait("!document.querySelector('.case-attachment img')")
        found_id, token = report(browser, "found", "Cedarbridge Library Courtyard", attachment, drag=True)
        assert browser.js("document.querySelector('[aria-label=\"Copy case id\"]') !== null")
        assert browser.js("document.querySelector('[aria-label=\"Copy private tracking token\"]') !== null")
        browser.click("Track My Report")
        browser.click("Check report status")
        browser.wait("document.querySelector('main')?.innerText.includes('Current status: Open')")
        assert browser.js("!document.body.innerText.includes('fictional-contact@example.test')")
    with server(profile, port):
        browser.call("Page.reload")
        browser.wait("document.querySelector('[name=case-id]') !== null")
        fill(browser, "[name=case-id]", found_id)
        fill(browser, "[name=tracking-token]", token)
        browser.click("Check report status")
        browser.wait("document.querySelector('main')?.innerText.includes('Current status: Open')")
        assert browser.js("!location.href.includes(document.querySelector('[name=tracking-token]').value)")
        browser.route("report-found", "I Found Someone")
        unrelated_id, _ = report(browser, "found", "Oakridge Transit Hall")
        browser.route("report-missing", "Someone Is Missing")
        missing_id, _ = report(browser, "missing", "Cedarbridge Library Courtyard", missing_photo)
        open_reviewer(browser)
        browser.wait("document.querySelectorAll('.review-connection img').length === 2")
        assert browser.js("document.querySelectorAll('.review-connection').length === 1")
        assert browser.js("document.querySelector('.review-side:first-child').innerText.includes(" + json.dumps(missing_id) + ")")
        assert browser.js("document.querySelector('.review-side:last-child').innerText.includes(" + json.dumps(found_id) + ")")
        assert browser.js("!document.querySelector('.review-connection').innerText.includes(" + json.dumps(unrelated_id) + ")")
        assert browser.js("document.querySelectorAll('.review-metrics .metric').length === 5")
        assert browser.js("document.querySelector('.review-card-header .case-notification-badge') !== null")
        assert browser.js("Array.from(document.querySelectorAll('.review-photo')).every(el => el.clientHeight === document.querySelector('.review-photo').clientHeight)")
        browser.js("window.scrollTo(0,0)")
        screenshot(browser, screenshots, "findkin-review-dashboard.png")
        browser.js("document.querySelector('.review-connection').scrollIntoView({block:'start'})")
        screenshot(browser, screenshots, "findkin-review-connection.png")
        browser.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
        browser.wait("document.documentElement.clientWidth === 390")
        browser.wait("getComputedStyle(document.querySelector('aside')).visibility === 'hidden'")
        assert browser.js("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        browser.js("document.querySelector('.review-connection').scrollIntoView({block:'start'})")
        screenshot(browser, screenshots, "findkin-review-mobile.png")
        browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)

        browser.wait("""document.querySelector('a[href="#cases/missing"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/missing"]').click()""")
        browser.wait("document.querySelectorAll('.directory-card').length === 1 && document.querySelector('.directory-thumbnail img')?.naturalWidth > 0")
        assert browser.js("document.querySelector('.directory-card').innerText.includes(" + json.dumps(missing_id) + ")")
        assert browser.js("document.querySelector('.directory-card time[datetime]') !== null")
        assert browser.js("!document.querySelector('.directory-card').innerText.includes('fictional-contact@example.test')")
        browser.js("document.querySelector('.directory-card a').click()")
        browser.wait("document.querySelector('.case-facts') !== null")
        browser.click("Back to missing-person reports")
        browser.wait("document.querySelectorAll('.directory-card').length === 1")
        browser.click("Back to Dashboard")

        browser.wait("""document.querySelector('a[href="#cases/found"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/found"]').click()""")
        browser.wait("document.querySelectorAll('.directory-card').length === 2")
        browser.wait("document.querySelector('.directory-thumbnail img')?.naturalWidth > 0")
        screenshot(browser, screenshots, "findkin-test-found-directory.png")
        assert browser.js("document.querySelector('.directory-list').innerText.includes(" + json.dumps(unrelated_id) + ")")
        fill(browser, ".directory-filters input[type=search]", "oakridge")
        browser.wait("document.querySelectorAll('.directory-card').length === 1 && document.querySelector('.directory-card').innerText.includes('Oakridge')")
        fill(browser, ".directory-filters select", "Resolved", change=True)
        browser.wait("document.querySelector('main').innerText.includes('No reports match these filters')")
        browser.click("Clear filters")
        browser.wait("document.querySelectorAll('.directory-card').length === 2")
        fill(browser, ".directory-filters input[type=date]", "2099-01-01")
        browser.wait("document.querySelector('main').innerText.includes('No reports match these filters')")
        browser.click("Clear filters")
        browser.wait("document.querySelectorAll('.directory-card').length === 2")
        browser.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
        browser.wait("document.documentElement.clientWidth === 390")
        assert browser.js("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)
        browser.click("Back to Dashboard")

        browser.wait("""document.querySelector('a[href="#cases/new"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/new"]').click()""")
        browser.wait("document.querySelectorAll('.review-connection').length === 1")
        browser.click("View Full Details")
        browser.wait("document.querySelectorAll('dialog .review-detail-pair section').length === 2")
        browser.js("document.querySelector('dialog button[aria-label=\"Close dialog\"]').click()")
        browser.wait("!document.querySelector('dialog[open]') && document.querySelectorAll('.review-connection').length === 0")
        browser.click("Back to Dashboard")
        browser.wait("""document.querySelector('a[href="#cases/pending"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/pending"]').click()""")
        browser.wait("document.querySelectorAll('.review-connection').length === 1")
        browser.click("Back to Dashboard")

        browser.click("View Full Details")
        browser.wait("document.querySelectorAll('dialog .review-detail-pair section').length === 2")
        assert browser.js("document.querySelector('dialog').innerText.includes('Additional notes')")
        browser.js("document.querySelector('dialog button[aria-label=\"Close dialog\"]').click()")
        browser.wait("!document.querySelector('dialog[open]')")
        browser.click("Approve Further Investigation & Notify")
        browser.wait("document.querySelector('dialog[open]')?.innerText.includes('No real messages are sent')")
        browser.click("Confirm Approval & Notify")
        assert browser.js("document.querySelector('dialog textarea:invalid') !== null")
        fill(browser, "dialog [name=note]", "Fictional descriptions reviewed manually.")
        browser.click("Confirm Approval & Notify")
        browser.wait("document.querySelector('main').innerText.includes('Review approved. Both reporters')")
        browser.wait("document.querySelectorAll('.review-connection').length === 0")
        browser.click("Reviewed connections (1)")
        browser.wait("document.querySelector('.review-connection .case-badge')?.innerText === 'Approved for investigation'")
        browser.js("document.querySelector('.review-secondary summary').click()")
        browser.wait("document.querySelectorAll('.review-secondary .case-notice-row').length === 2")
        assert browser.js("document.querySelector('main').innerText.split('Simulated only').length === 3")

        browser.js("""(async () => {
          for (const kind of ['missing','found']) {
            const response = await fetch('/api/cases', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
              kind, name:kind==='missing'?'Fictional second pair':null, age:28, location:'Maple Plaza',
              occurred:kind==='missing'?'2024-03-08':'2024-03-08T12:30:00+05:00',
              clothing:'Orange jacket', distinguishing:'Blue bag', notes:'Fictional', contact:'fake@example.test', consent:true
            })});
            if(!response.ok) throw Error('Fixture creation failed');
          }
        })()""")
        browser.click("Pending reviews (1)")
        browser.wait("document.querySelector('.review-connection')?.innerText.includes('Maple Plaza')")
        assert browser.js("location.hash === '#cases'")
        assert browser.js("document.querySelectorAll('.review-photo-placeholder').length === 2")
        browser.click("Dismiss Connection")
        browser.click("Confirm Dismissal")
        browser.wait("document.querySelector('main').innerText.includes('Connection dismissed.')")
        browser.click("Reviewed connections (2)")
        browser.wait("document.querySelectorAll('.review-connection').length === 2")
        assert browser.js("document.querySelector('.review-connection .case-badge')?.innerText === 'Dismissed'")
        assert browser.js("document.querySelectorAll('.review-secondary .case-notice-row').length === 2")
        browser.route("case/" + found_id, "Case details")
        browser.wait("document.querySelector('.case-facts') !== null")
        fill(browser, "select[name=status]", "Resolved", change=True)
        browser.click("Save status")
        browser.wait("document.querySelector('.case-history')?.innerText.includes('Status changed')")
        browser.click("Back to reviewer dashboard")
        browser.wait("""document.querySelector('a[href="#cases/resolved"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/resolved"]').click()""")
        browser.wait("document.querySelectorAll('.directory-card').length === 1")
        assert browser.js("document.querySelector('.directory-card').innerText.includes(" + json.dumps(found_id) + ")")
        browser.click("Back to Dashboard")
        browser.wait("""document.querySelector('a[href="#cases/found"]') !== null""")
        browser.js("""document.querySelector('a[href="#cases/found"]').click()""")
        browser.wait("document.querySelector('.directory-filters input[type=search]') !== null")
        fill(browser, ".directory-filters input[type=search]", unrelated_id)
        browser.wait("document.querySelector('.directory-card')?.innerText.includes(" + json.dumps(unrelated_id) + ")")
        browser.click("Delete")
        browser.wait("document.querySelector('dialog[open]') !== null")
        assert browser.js("document.querySelector('dialog button[type=submit]').disabled")
        browser.click("Cancel")
        browser.wait("!document.querySelector('dialog[open]')")
        browser.click("Delete")
        fill(browser, "dialog input", unrelated_id)
        browser.click("Delete permanently")
        browser.wait("document.querySelector('main').innerText.includes('Report deleted.') && document.querySelector('main').innerText.includes('No reports match these filters')")
        browser.click("Leave reviewer workspace")
        browser.wait("document.querySelector('main').innerText.includes('Enter Reviewer Workspace')")
        browser.route("track", "Track My Report")
        fill(browser, "[name=case-id]", found_id)
        fill(browser, "[name=tracking-token]", token)
        browser.click("Check report status")
        browser.wait("document.querySelector('main')?.innerText.includes('Current status: Resolved')")
        assert browser.js("!document.body.innerText.includes('Fictional descriptions reviewed manually.')")
        browser.wait("document.querySelector('main').innerText.includes('An authorized reviewer marked your report')")
        browser.click("Mark as read")
        browser.wait("document.querySelector('main').innerText.includes('0 unread')")
        browser.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=True)
        browser.route("report-found", "I Found Someone")
        browser.wait("getComputedStyle(document.querySelector('aside')).visibility === 'hidden'")
        assert browser.js("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        screenshot(browser, screenshots, "findkin-review-mobile-report.png")
    assert not browser.errors, browser.errors
    failed = [result for result in browser.failed_responses
              if research_ready or result != (503, base + "/api/model")]
    assert not failed, failed
    assert not [url for url in browser.requests if url.startswith("http") and not url.startswith(base + "/")]
    print("Passed in Edge: public filing, photo preview and removal, drag-and-drop, full server restart, token tracking, demo entry, authenticated equal-size photos in paired cards, live discovery, direct approval and dismissal dialogs, full details, deduplicated SMS, status tracking and responsive layout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--edge", type=Path, default=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"))
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="findkin-case-browser-") as directory:
        scratch = Path(directory)
        profile = scratch / "edge"
        edge = subprocess.Popen([str(args.edge), "--headless=new", "--disable-gpu", "--no-first-run",
                                 "--disable-background-networking", "--remote-debugging-port=0",
                                 f"--user-data-dir={profile}", "about:blank"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            port_path = profile / "DevToolsActivePort"
            until(port_path.is_file, 15, "Edge debugger")
            port = int(port_path.read_text().splitlines()[0])
            tabs = until(lambda: debug_tabs(port), 15, "Edge page target")
            page = next(tab for tab in tabs if tab["type"] == "page")
            with closing(websocket.create_connection(page["webSocketDebuggerUrl"], suppress_origin=True, timeout=10)) as connection:
                smoke(Browser(connection), scratch, args.screenshots)
        finally:
            edge.terminate()
            edge.wait(timeout=10)


if __name__ == "__main__":
    main()
