"""Capture major local FindKin screens using only an isolated fictional workspace."""
import argparse
from base64 import b64decode
from contextlib import closing
from pathlib import Path
import subprocess
import tempfile

import websocket

from scripts.seed_case_demo import synthetic_attachment
from scripts.smoke_case_browser import free_port, open_reviewer, report, server
from scripts.smoke_findkin_browser import Browser, choose_example, debug_tabs, drop_file, set_file, smoke, until

PAGES = {
    'home': 'h1', 'report-found': '.case-form', 'report-missing': '.case-form',
    'track': '[name=tracking-token]', 'cases': '.review-monitor',
    'cases/found': '.directory-filters', 'search': '.query-form', 'gallery': '.image-card',
    'analytics': '.recharts-wrapper', 'robustness': 'select', 'model': '.architecture',
    'about': 'h1',
}
EDGE = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('before','after'))
    parser.add_argument('--verify-facial', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dest', type=Path, default=Path('docs/screenshots/product-redesign'))
    args=parser.parse_args()
    folder=args.dest/args.phase
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='findkin-design-') as temp:
        scratch=Path(temp)
        profile=scratch/'edge'
        attachment=scratch/'fictional.png'
        attachment.write_bytes(b64decode(synthetic_attachment('#88b4a0')))
        edge=subprocess.Popen([str(EDGE),'--headless=new','--disable-gpu','--no-first-run','--disable-background-networking',
                               '--remote-debugging-port=0','--remote-allow-origins=*',
                               f'--user-data-dir={profile}','about:blank'],
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            url_file=profile/'DevToolsActivePort'
            until(url_file.exists,20,'Edge DevTools')
            port=int(url_file.read_text().splitlines()[0])
            tabs=until(lambda:debug_tabs(port),20,'Edge page')
            with closing(websocket.create_connection(next(tab for tab in tabs if tab['type']=='page')['webSocketDebuggerUrl'],timeout=30,suppress_origin=True)) as connection:
                b=Browser(connection)
                with server(scratch/'cases',free_port()) as base:
                    for domain in ('Page','Runtime','DOM','Network'):b.call(domain+'.enable')
                    b.call('Emulation.setEmulatedMedia',features=[{'name':'prefers-color-scheme','value':'light'}])
                    b.call('Page.bringToFront')
                    b.call('Page.navigate',url=base+'/')
                    try:
                        b.wait("document.querySelector('h1') !== null",40)
                    except RuntimeError as error:
                        raise RuntimeError((b.js("location.href"), b.js("document.body?.innerText?.slice(0,240)"), b.errors, b.failed_responses)) from error
                    if args.verify_facial:
                        smoke(b, base, scratch, None)
                        b.errors.clear()
                        b.failed_responses.clear()
                    b.route('report-found','I Found Someone')
                    report(b,'found','Cedarbridge Library Courtyard',attachment)
                    b.route('report-missing','Someone Is Missing')
                    report(b,'missing','Cedarbridge Library Courtyard',attachment)
                    open_reviewer(b)
                    b.wait("document.querySelector('.review-connection') !== null")
                    pages=dict(PAGES)
                    if args.phase=='after':
                        pages.update({'quality-assessment':'.assessment-form','quality-research':'.research-controls'})
                    for mode,w,h in [('desktop',1440,1000),('mobile',390,844)]:
                        b.call('Emulation.setDeviceMetricsOverride',width=w,height=h,deviceScaleFactor=1,mobile=mode=='mobile')
                        for route,selector in pages.items():
                            shot = folder / f"{mode}-{route.replace('/', '-')}.png"
                            if args.resume and shot.is_file():
                                continue
                            b.js('location.hash='+repr(route))
                            b.wait(f"location.hash === '#{route}' && document.querySelector('main {selector}') !== null", 22)
                            if route=='cases':
                                b.wait("document.querySelectorAll('.review-connection img').length === 2")
                            if route == 'quality-assessment':
                                if mode == 'desktop':
                                    set_file(b, attachment)
                                else:
                                    drop_file(b, attachment.read_bytes(), 'generated-sample.png')
                                b.wait("document.querySelector('.assessment-preview')?.naturalWidth > 0")
                                b.click('Assess image')
                                b.wait("document.querySelectorAll('.condition-scores li').length === 5")
                                assert 'calibrated confidence' in b.js("document.querySelector('.assessment-verdict').textContent")
                            b.js('document.fonts.ready.then(() => true)')
                            if mode == 'mobile':
                                b.wait("document.querySelector('.sidebar').getBoundingClientRect().right <= 0")
                            b.js("new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
                            b.screenshot(shot)
                            assert b.js('document.documentElement.scrollWidth <= innerWidth + 2'),(mode,route)
                            if route == 'quality-research':
                                for tab, heading in [('Training', 'Macro F1'), ('Errors', 'Confusion matrix'),
                                                     ('Calibration', 'Reliability'), ('Efficiency', 'Model cost')]:
                                    b.click(tab)
                                    b.wait(f"Array.from(document.querySelectorAll('main h2')).some(h => h.textContent === {heading!r})")
                                    if tab == 'Errors':
                                        b.call('Runtime.evaluate', expression="document.querySelector('.quality-figure').loading='eager'")
                                        b.wait("document.querySelector('.quality-figure')?.naturalWidth > 0")
                                    b.screenshot(folder/f'{mode}-quality-{tab.lower()}.png')
                                    assert b.js('document.documentElement.scrollWidth <= innerWidth + 2'), (mode, tab)
                                b.click('Comparison')
                                for label, choice in [('Model', 'R1'), ('Seed', '123'), ('Corruption', 'subtle'), ('Metric', 'accuracy')]:
                                    b.js(f"""(() => {{const field = [...document.querySelectorAll('.research-controls label')].find(e => e.firstChild.textContent === {label!r}); const select = field.querySelector('select'); select.value = {choice!r}; select.dispatchEvent(new Event('change', {{bubbles:true}})); }})()""")
                                b.click('Training')
                                b.wait("Array.from(document.querySelectorAll('main h2')).some(h => h.textContent === 'Accuracy')")
                        if args.resume and (folder / f'{mode}-explain.png').is_file():
                            continue
                        b.js("location.hash='gallery'")
                        b.wait("document.querySelector('.image-card') !== null")
                        b.js("location.hash='search'")
                        b.wait("document.querySelector('.query-form') !== null")
                        choose_example(b,'FK-022')
                        b.click('Search photo')
                        b.wait("document.querySelector('.ranking button') !== null")
                        b.js("document.querySelector('.ranking button').click()")
                        b.wait("document.querySelectorAll('.visual-grid figure img').length === 3")
                        b.screenshot(folder/f'{mode}-explain.png')
                    if args.phase == 'after':
                        b.js("location.hash='cases'")
                        b.wait("document.querySelectorAll('.review-connection img').length === 2")
                        b.js("document.querySelector('.review-connection').scrollIntoView({block:'start'})")
                        b.screenshot(folder/'mobile-connection-detail.png')
                        b.js("document.querySelector('.mobile-menu').click()")
                        b.wait("document.querySelector('.sidebar.open')?.getBoundingClientRect().left === 0")
                        b.screenshot(folder/'mobile-navigation.png')
                    assert not b.errors, b.errors
                    assert not b.failed_responses, b.failed_responses
        finally:
            if edge.poll() is None:
                edge.terminate()
                edge.wait(timeout=15)
    print(args.phase, len(list(folder.glob('*.png'))), 'screenshots')
if __name__=='__main__':main()
