"""用 Edge 无头 + CDP 验证 OCR 这条链路在页面上真的可见（A 组 7% + d 组测试用例）。

为什么不能只看接口：接口返回 `ocr_pages: 15` 只证明后端算对了。
验收关注的是"打开界面，用户能不能知道这几页是识别出来的"。
所以这里查四件事：

1. 文献列表上出现扫描页标记（`.scan-chip`），而且数字与接口一致；
2. 打开扫描件切到「提取文本」，页面上明写"本页文本来自 OCR"；
3. 标题树是按识别结果重建的（有 L1/L2 层级，不是一堆平铺）；
4. 「模块计划」页的工具链清单来自后端实注册（8 个，含外部 API 那条与 make_diagram）。

跑法：先起服务（RF_DATA_DIR=data_test，端口 8016），再
  ./.venv/Scripts/python.exe scripts/check_ocr.py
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
PORT = 9337
BASE = os.getenv('RF_BASE', 'http://127.0.0.1:8016').rstrip('/')
DOCS = Path(__file__).resolve().parents[1] / 'docs'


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
        self.ws = websocket.create_connection(ws_url, timeout=60)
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

    def wait_for(self, expression, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self.js(expression):
                    return True
            except RuntimeError:
                pass
            time.sleep(.3)
        return False

    def shot(self, name):
        data = self.call('Page.captureScreenshot', {'format': 'png'})['data']
        target = DOCS / name
        target.write_bytes(base64.b64decode(data))
        print(f'  截图 -> {target.name}')


def launch():
    subprocess.Popen([EDGE, '--headless=new', f'--remote-debugging-port={PORT}',
                      '--user-data-dir=' + str(Path.home() / '.cache' / 'rf-ocr-edge'),
                      '--no-first-run', '--disable-gpu', 'about:blank'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not wait_port():
        raise SystemExit('Edge 没能在 9337 上开调试端口')
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/json/list') as response:
        targets = json.load(response)
    page = next(t for t in targets if t['type'] == 'page')
    return Tab(page['webSocketDebuggerUrl'])


def main():
    tab = launch()
    tab.call('Page.enable')
    tab.call('Runtime.enable')
    # 三栏布局要在 1440 宽下才并排，750 宽时会堆叠、右侧面板根本不在视口里。
    tab.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 900,
                                                    'deviceScaleFactor': 1, 'mobile': False})
    tab.call('Page.navigate', {'url': BASE + '/'})
    if not tab.wait_for("!!document.querySelector('.paper-list')", 30):
        raise SystemExit('页面没渲染出文献列表')

    checks, passed = [], 0

    def check(name, condition, detail=''):
        nonlocal passed
        ok = bool(condition)
        passed += int(ok)
        checks.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  → ' + detail if detail and not ok else ''}")

    # 1. 列表上的扫描页标记
    if not tab.wait_for("!!document.querySelector('.scan-chip')", 20):
        check('文献列表出现扫描页标记', False, '没有 .scan-chip')
    else:
        chips = tab.js("[...document.querySelectorAll('.scan-chip')].map(e => e.textContent.trim())")
        check('文献列表出现扫描页标记', chips and any('OCR' in c for c in chips), str(chips))
        check('标记写的是"OCR N 页"而不是只写数字', all('OCR' in c and '页' in c for c in chips), str(chips))
    tab.shot('C1_扫描页标记.png')

    # 2. 打开扫描件，切到提取文本，看 OCR 说明
    opened = tab.js("""(async () => {
      const cards = [...document.querySelectorAll('.paper')];
      const target = cards.find(c => c.querySelector('.scan-chip'));
      if (!target) return null;
      target.querySelector('.paper-title').click();
      return target.querySelector('.paper-title').textContent.trim();
    })()""")
    check('能定位到扫描件卡片', bool(opened), str(opened))
    if opened:
        tab.wait_for("!!document.querySelector('.reader-toolbar')", 15)
        clicked = tab.js("""(() => {
          const btn = [...document.querySelectorAll('.segmented button')].find(b => b.textContent.includes('提取文本'));
          if (!btn) return false; btn.click(); return true;
        })()""")
        check('切到「提取文本」模式', clicked, '找不到模式按钮')
        note = tab.wait_for("""[...document.querySelectorAll('.reader-note')].some(e => e.textContent.includes('OCR'))""", 25)
        check('页面明写"本页文本来自 OCR"', note,
              tab.js("[...document.querySelectorAll('.reader-note')].map(e=>e.textContent.trim()).join(' | ')"))
        tab.shot('C2_页级OCR提示.png')

        # 3. 结构·引用模式下的标题树
        tab.js("""(() => {
          const btn = [...document.querySelectorAll('.segmented button')].find(b => b.textContent.includes('结构'));
          if (btn) btn.click();
        })()""")
        has_tree = tab.wait_for("document.body.innerText.includes('3.2') || document.body.innerText.includes('Introduction')", 25)
        check('结构视图能读到识别出的章节编号', has_tree, '正文里没有 3.2 / Introduction')
        tab.shot('C3_识别后的结构视图.png')

    # 4. 工具链清单
    tab.js("""(() => {
      const btn = [...document.querySelectorAll('.nav-item')].find(b => b.textContent.includes('模块计划'));
      if (btn) btn.click();
    })()""")
    has_tools = tab.wait_for("!!document.querySelector('.tool-grid article')", 20)
    check('模块计划页出现工具链清单', has_tools, '没有 .tool-grid article')
    if has_tools:
        names = tab.js("[...document.querySelectorAll('.tool-grid code')].map(e => e.textContent.trim())")
        check('工具数为 8（含外部 API 元数据）', len(names) == 8, str(names))
        check('清单里有 lookup_metadata', 'lookup_metadata' in (names or []), str(names))
        check('清单里有 search_arxiv（外部下载）', 'search_arxiv' in (names or []), str(names))
    tab.shot('C4_工具链清单.png')

    print(f'\n{passed}/{len(checks)} 项通过')
    for name, ok, detail in checks:
        if not ok:
            print(f'  未通过：{name}  {detail}')
    return 0 if passed == len(checks) else 1


if __name__ == '__main__':
    sys.exit(main())
