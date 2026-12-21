"""用 Edge 无头 + CDP 验证 Token 级流式在界面上真的可见。

官方 e 组原文是「支持 Token 级流式输出、Agent 思考过程可视化」。后端早就在推
`phase='token'` 的增量，但前端一直用 1.8 秒轮询，把增量全丢了——所以"有流式"和
"用户看得见流式"是两件事，这条脚本验后者。

判据不是"页面上有个框"，而是**字符数在增长**：两次采样必须是不同值，
且最终值大于 0。固定截图证明不了流式，只能证明有个结果框。

跑法：先起服务（RF_DATA_DIR=data_test，端口 8016），再
  ./.venv/Scripts/python.exe scripts/check_stream.py
"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9339
BASE = os.getenv('RF_BASE', 'http://127.0.0.1:8016').rstrip('/')
DOCS = Path(__file__).resolve().parents[1] / 'docs'
QUESTION = 'What hardware and training schedule were used?'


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
        self.ws = websocket.create_connection(ws_url, timeout=90)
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

    def js(self, expression):
        result = self.call('Runtime.evaluate', {'expression': expression, 'awaitPromise': True,
                                                'returnByValue': True})
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'].get('text'))
        return result['result'].get('value')

    def wait_for(self, expression, timeout=25):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self.js(expression):
                    return True
            except RuntimeError:
                pass
            time.sleep(.2)
        return False

    def shot(self, name):
        data = self.call('Page.captureScreenshot', {'format': 'png'})['data']
        (DOCS / name).write_bytes(base64.b64decode(data))
        print(f'  截图 -> {name}')


def launch():
    subprocess.Popen([EDGE, '--headless=new', f'--remote-debugging-port={PORT}',
                      '--user-data-dir=' + str(Path.home() / '.cache' / 'rf-stream-edge'),
                      '--no-first-run', '--disable-gpu', 'about:blank'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_port():
        raise SystemExit(f'Edge 没能在 {PORT} 上开调试端口')
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json/list') as response:
        targets = json.load(response)
    page = next(t for t in targets if t['type'] == 'page')
    return Tab(page['webSocketDebuggerUrl'])


def main():
    tab = launch()
    tab.call('Page.enable')
    tab.call('Runtime.enable')
    tab.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 900,
                                                    'deviceScaleFactor': 1, 'mobile': False})
    tab.call('Page.navigate', {'url': BASE + '/'})
    if not tab.wait_for("!!document.querySelector('.task-compose textarea')", 30):
        raise SystemExit('页面没渲染出提问框')

    checks, passed = [], 0

    def check(name, condition, detail=''):
        nonlocal passed
        ok = bool(condition)
        passed += int(ok)
        checks.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  → ' + detail if detail and not ok else ''}")

    # 先勾选一篇文献：不选的话提交按钮是 disabled，点击等于什么都没发生。
    picked = tab.js("""(() => {
      const box = [...document.querySelectorAll('.paper-top input[type=checkbox]')].find(b => !b.disabled);
      if (!box) return false;
      if (!box.checked) box.click();
      return true;
    })()""")
    check('能勾选文献', picked)
    time.sleep(.4)

    # 用示例按钮填问题：直接设 textarea.value 不会触发 React 的 onChange。
    filled = tab.js("""(() => {
      const b = [...document.querySelectorAll('.examples button')].find(x => x.innerText.includes('训练硬件'));
      if (!b) return false; b.click(); return true;
    })()""")
    check('能填入示例问题', filled)
    time.sleep(.5)
    submitted = tab.js("""(() => {
      const b = [...document.querySelectorAll('button.primary')].find(x => x.innerText.includes('研究任务') || x.innerText.includes('检索原文'));
      if (!b || b.disabled) return false; b.click(); return true;
    })()""")
    check('能提交任务', submitted)

    if not tab.wait_for("!!document.querySelector('.live-trace')", 20):
        raise SystemExit('没有出现实时思考区——前端可能还在用轮询')

    check('出现实时思考区', True)
    # 关键判据：字符数必须增长。抓两次，间隔 1.2 秒。
    samples = []
    for _ in range(6):
        samples.append(tab.js("document.querySelector('.live-count')?.innerText || ''") or '')
        if len(samples) >= 3 and len(set(samples)) >= 2:
            break
        time.sleep(1.2)
    counts = [int(''.join(ch for ch in s if ch.isdigit()) or 0) for s in samples]
    check('字符数在增长（不是一次性刷出）', len(set(counts)) >= 2, f'采样序列 {samples}')
    check('最终字符数大于 0', max(counts) > 0, f'采样序列 {samples}')
    action = tab.js("document.querySelector('.live-action')?.innerText || ''")
    check('能解析出正在做什么动作', bool(action) and ('正在' in action), action)
    # 滚到实时区再截：截图是给别人看的证据，拍不到就等于没做。
    tab.js("document.querySelector('.live-trace')?.scrollIntoView({block:'center'}); 'ok'")
    time.sleep(.4)
    tab.shot('C8_Token级流式.png')

    has_raw = tab.js("!!document.querySelector('.live-raw pre')")
    check('原始输出可展开备查', has_raw)

    print(f'\n{passed}/{len(checks)} 项通过')
    if passed != len(checks):
        for name, ok, detail in checks:
            if not ok:
                print(f'  - {name} {detail}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
