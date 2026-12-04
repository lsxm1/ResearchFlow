"""用 Edge 无头模式 + CDP 验证前端渲染，并截图。

为什么不用 Playwright：本项目没装，装一次几十 MB；CDP 直连够用，
而且能精确控制"等任务渲染完再截"。
"""
import base64
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9333
URL = 'http://127.0.0.1:8000/'


def wait_port(timeout=25):
    for _ in range(int(timeout / 0.4)):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json/version', timeout=1)
            return True
        except Exception:
            time.sleep(.4)
    return False


class Tab:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=30)
        self.seq = 0

    def call(self, method, params=None):
        self.seq += 1
        self.ws.send(json.dumps({'id': self.seq, 'method': method, 'params': params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get('id') == self.seq:
                if 'error' in msg:
                    raise RuntimeError(msg['error'])
                return msg.get('result', {})

    def eval(self, expr):
        r = self.call('Runtime.evaluate', {'expression': expr, 'returnByValue': True, 'awaitPromise': True})
        return r.get('result', {}).get('value')


def main(task_id):
    proc = subprocess.Popen(
        [EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
         f'--remote-debugging-port={PORT}', '--window-size=1400,2600', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_port():
            raise SystemExit('Edge 调试端口未就绪')
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/json/new?{URL}', method='PUT')
        tab_info = json.loads(urllib.request.urlopen(req, timeout=5).read())
        tab = Tab(tab_info['webSocketDebuggerUrl'])
        tab.call('Page.enable')
        tab.call('Runtime.enable')
        time.sleep(4)

        # 等 React 挂载出任务下拉框
        for _ in range(25):
            n = tab.eval("document.querySelectorAll('#history option').length")
            if n and n > 1:
                break
            time.sleep(.5)
        print('历史任务选项数:', tab.eval("document.querySelectorAll('#history option').length"))

        # 选中目标任务（通过 React 兼容方式触发 change）
        ok = tab.eval(f"""
        (() => {{
          const sel = document.querySelector('#history');
          if (!sel) return 'no select';
          const opt = Array.from(sel.options).find(o => o.value === '{task_id}');
          if (!opt) return 'option missing';
          sel.value = '{task_id}';
          sel.dispatchEvent(new Event('change', {{bubbles: true}}));
          return 'selected';
        }})()
        """)
        print('选择结果:', ok)
        time.sleep(2.5)

        # 检查关键元素
        checks = tab.eval("""
        (() => {
          const trace = document.querySelector('.agent-trace');
          const summary = trace ? trace.querySelector('summary')?.innerText : null;
          const steps = trace ? Array.from(trace.querySelectorAll('li')).map(li => li.innerText.replace(/\\n/g,' | ')) : [];
          const claims = Array.from(document.querySelectorAll('.claim')).map(a => a.innerText.slice(0, 120));
          const timeline = Array.from(document.querySelectorAll('.timeline li')).map(li => li.innerText.replace(/\\n/g,' | ').slice(0,100));
          return JSON.stringify({traceFound: !!trace, summary, steps, claims, timeline}, null, 1);
        })()
        """)
        print('--- 页面渲染检查 ---')
        print(checks)

        # 截整页
        metrics = tab.call('Page.getLayoutMetrics')
        height = int(metrics['cssContentSize']['height'])
        tab.call('Emulation.setDeviceMetricsOverride',
                 {'width': 1400, 'height': min(height, 4000), 'deviceScaleFactor': 1, 'mobile': False})
        shot = tab.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': True})
        out = str(Path(tempfile.gettempdir()) / 'shots' / 'task_trace.png')
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'wb') as fh:
            fh.write(base64.b64decode(shot['data']))
        print('截图:', out, '高度', min(height, 4000))
        tab.ws.close()
    finally:
        proc.terminate()
        time.sleep(.5)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '')
