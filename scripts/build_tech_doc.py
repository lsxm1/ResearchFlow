"""把 `docs/技术文档.md` 渲染成 `docs/技术文档.html` 与 `docs/ResearchFlow技术文档.pdf`。

PDF 由无头 Edge 通过 CDP `Page.printToPDF` 生成：只有它支持 `footerTemplate`
（页脚「第 N / M 页」），而 CSS `@page @bottom-center` 在 Chromium 里并不生效，
两者同时用还会叠成竖排乱码——所以页脚只走 CDP。

用法：
    .venv/Scripts/python.exe scripts/build_tech_doc.py
"""
import base64
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import markdown
import websocket

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
SOURCE = DOCS / '技术文档.md'
HTML_OUT = DOCS / '技术文档.html'
PDF_OUT = DOCS / 'ResearchFlow技术文档.pdf'

EDGE_CANDIDATES = [
    Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'),
    Path(r'C:\Program Files\Microsoft\Edge\Application\msedge.exe'),
    Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe'),
]

CSS = """
body { font-family: "Source Han Serif SC","Noto Serif CJK SC","SimSun",serif;
       font-size: 10.5pt; line-height: 1.75; color: #1e1e1e; margin: 0; }
h1 { font-size: 20pt; text-align: center; margin: 0 0 8mm; letter-spacing: 1px; }
h2 { font-size: 14pt; margin: 8mm 0 3mm; padding-bottom: 1.5mm;
     border-bottom: 1px solid #c9d3c4; page-break-after: avoid; color: #2c3a2b; }
h3 { font-size: 11.5pt; margin: 5mm 0 2mm; page-break-after: avoid; color: #3a4a38; }
h4 { font-size: 10.5pt; margin: 4mm 0 1.5mm; page-break-after: avoid; color: #4a5a48; }
p { margin: 0 0 2.4mm; text-align: justify; }
table { width: 100%; border-collapse: collapse; margin: 3mm 0 4mm; font-size: 9pt;
        page-break-inside: avoid; }
th { background: #eef2ea; border: 1px solid #c9d3c4; padding: 1.6mm 2mm;
     text-align: left; font-weight: 600; }
td { border: 1px solid #d9dfd4; padding: 1.4mm 2mm; vertical-align: top; }
tr:nth-child(even) td { background: #fafbf8; }
code { font-family: "Cascadia Mono","Consolas",monospace; font-size: 8.8pt;
       background: #f3f5f0; padding: 0.4mm 1.2mm; border-radius: 2px; }
pre { background: #f5f7f2; border: 1px solid #e0e6da; border-radius: 3px;
      padding: 2.5mm 3mm; font-size: 8.6pt; line-height: 1.55; white-space: pre-wrap;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; }
blockquote { margin: 3mm 0; padding: 2mm 3mm; border-left: 3px solid #8fa885;
             background: #f7f9f4; color: #3a4a38; }
blockquote p { margin: 0; }
ul, ol { margin: 0 0 2.6mm; padding-left: 6mm; }
li { margin: 0.8mm 0; }
hr { border: none; border-top: 1px solid #dde3d8; margin: 5mm 0; }
strong { color: #1a2a19; }
a { color: #31573e; text-decoration: none; }
figure { margin: 3mm 0 4mm; page-break-inside: avoid; text-align: center; }
figure img { width: 100%; max-width: 100%; border: 1px solid #d9dfd4;
             border-radius: 3px; display: block; }
figcaption { margin-top: 1.5mm; font-size: 8.8pt; line-height: 1.5; color: #5a6558;
             text-align: center; }
figcaption em { font-style: normal; }
"""

FIGURE_RE = re.compile(
    r'<p>\s*<img alt="([^"]*)" src="([^"]+)"\s*/?>\s*</p>\s*<p>\s*<em>([^<]+)</em>\s*</p>')


def render_html(md_text: str) -> str:
    body = markdown.markdown(
        md_text,
        extensions=['tables', 'fenced_code', 'toc', 'sane_lists'],
        output_format='html5',
    )

    def to_figure(match):
        alt, src, caption = match.groups()
        return (f'<figure><img alt="{alt}" src="{src}">'
                f'<figcaption><em>{caption}</em></figcaption></figure>')

    body, count = FIGURE_RE.subn(to_figure, body)
    print(f'figures wrapped: {count}')
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            f'<style>{CSS}</style></head><body>{body}</body></html>')


def find_edge():
    for path in EDGE_CANDIDATES:
        if path.exists():
            return path
    raise SystemExit('Edge/Chrome not found')


class CDP:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self.next_id = 0

    def send(self, method, **params):
        self.next_id += 1
        mid = self.next_id
        self.ws.send(json.dumps({'id': mid, 'method': method, 'params': params}))
        while True:
            message = json.loads(self.ws.recv())
            if message.get('id') == mid:
                if 'error' in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message.get('result', {})

    def wait_event(self, method, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.ws.settimeout(max(0.5, deadline - time.time()))
            try:
                message = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                break
            if message.get('method') == method:
                return message.get('params', {})
        raise TimeoutError(f'did not receive {method}')

    def close(self):
        try:
            self.ws.close()
        except OSError:
            pass


def print_pdf(html_path: Path, pdf_path: Path):
    edge = find_edge()
    port = 9322
    profile = tempfile.mkdtemp(prefix='rf-doc-edge-')
    proc = subprocess.Popen(
        [str(edge), '--headless=new', '--disable-gpu', '--no-first-run',
         '--disable-extensions', '--no-default-browser-check',
         f'--remote-debugging-port={port}', '--remote-allow-origins=*',
         f'--user-data-dir={profile}', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        ws_url = None
        for _ in range(60):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/version', timeout=1) as r:
                    ws_url = json.load(r)['webSocketDebuggerUrl']
                break
            except Exception:
                time.sleep(0.25)
        if not ws_url:
            raise RuntimeError('Edge CDP endpoint not ready')
        client = CDP(ws_url)
        try:
            target = client.send('Target.createTarget', url='about:blank')['targetId']
            session = client.send('Target.attachToTarget', targetId=target, flatten=True)['sessionId']

            def send(method, **params):
                client.next_id += 1
                mid = client.next_id
                client.ws.send(json.dumps(
                    {'id': mid, 'method': method, 'params': params, 'sessionId': session}))
                while True:
                    message = json.loads(client.ws.recv())
                    if message.get('id') == mid:
                        if 'error' in message:
                            raise RuntimeError(f"{method}: {message['error']}")
                        return message.get('result', {})

            send('Page.enable')
            url = html_path.resolve().as_uri()
            send('Page.navigate', url=url)
            time.sleep(3.5)
            result = send(
                'Page.printToPDF',
                printBackground=True,
                paperWidth=8.27, paperHeight=11.69,
                marginTop=0.7, marginBottom=0.75, marginLeft=0.72, marginRight=0.72,
                displayHeaderFooter=True,
                headerTemplate='<span></span>',
                footerTemplate=('<div style="width:100%;font-size:8px;color:#888;'
                                'text-align:center;font-family:serif;">'
                                'ResearchFlow 技术文档 v1.1　第 '
                                '<span class="pageNumber"></span> / '
                                '<span class="totalPages"></span> 页</div>'),
            )
            pdf_path.write_bytes(base64.b64decode(result['data']))
        finally:
            client.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main():
    md_text = SOURCE.read_text(encoding='utf-8')
    html = render_html(md_text)
    HTML_OUT.write_text(html, encoding='utf-8')
    print(f'html: {HTML_OUT} ({len(html)} chars)')
    print_pdf(HTML_OUT, PDF_OUT)
    print(f'pdf: {PDF_OUT} ({PDF_OUT.stat().st_size} bytes)')


if __name__ == '__main__':
    sys.exit(main())
