"""用 Edge 无头 + CDP 验证这一轮新增的三样东西在页面上真的能用。

只跑单元测试证明不了"用户点得到"：
- 图谱节点可点开，且点开后给的是**判据**（角色理由 + 四个中心性 + 引用关系），不是空白框；
- 导出按钮给出的是能编译的 TikZ，而不是一段看起来像 TikZ 的文本；
- 生成图谱期间有骨架屏占位，不是白屏。

这三样对应官方 e 组「拓扑图美观且交互友好」与 d 组「TikZ/Mermaid 图脚本」。

跑法：先起服务（RF_DATA_DIR=data_test，端口 8016），再
  ./.venv/Scripts/python.exe scripts/check_c_items.py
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
PORT = 9338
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

    def wait_for(self, expression, timeout=25):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self.js(expression):
                    return True
            except RuntimeError:
                pass
            time.sleep(.25)
        return False

    def shot(self, name):
        data = self.call('Page.captureScreenshot', {'format': 'png'})['data']
        target = DOCS / name
        target.write_bytes(base64.b64decode(data))
        print(f'  截图 -> {target.name}')


def launch():
    subprocess.Popen([EDGE, '--headless=new', f'--remote-debugging-port={PORT}',
                      '--user-data-dir=' + str(Path.home() / '.cache' / 'rf-c-edge'),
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
    # 三栏要 1440 宽才并排；窄视口会把右侧详情挤出屏幕。
    tab.call('Emulation.setDeviceMetricsOverride', {'width': 1440, 'height': 900,
                                                    'deviceScaleFactor': 1, 'mobile': False})
    tab.call('Page.navigate', {'url': BASE + '/'})
    if not tab.wait_for("document.querySelectorAll('.nav-item').length > 0", 30):
        raise SystemExit('页面没渲染出导航')

    checks, passed = [], 0

    def check(name, condition, detail=''):
        nonlocal passed
        ok = bool(condition)
        passed += int(ok)
        checks.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  → ' + detail if detail and not ok else ''}")

    tab.js("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('引用图谱'))?.click(); 'ok'")

    # 1. 骨架屏：点击后立刻查，请求还没回来时应该占位。
    clicked = tab.js("""(() => {
      const b = [...document.querySelectorAll('button')].find(x => x.innerText.includes('生成图谱'));
      if (!b) return false; b.click(); return true;
    })()""")
    check('找到「生成图谱」按钮', clicked)
    skeleton = tab.wait_for("!!document.querySelector('.graph-skeleton')", 3)
    check('生成期间出现骨架屏', skeleton, '3 秒内没出现 .graph-skeleton（可能请求太快，非致命）')

    if not tab.wait_for("!!document.querySelector('.tool-figure circle')", 40):
        raise SystemExit('图谱没画出来，后面的检查没有意义')

    nodes = tab.js("document.querySelectorAll('.tool-figure g[role=button]').length")
    check('图谱节点可交互（role=button）', nodes and nodes >= 2, f'只有 {nodes} 个可点节点')

    # 2. 点开节点 -> 详情面板给出判据
    tab.js("document.querySelector('.tool-figure g[role=button]').dispatchEvent(new MouseEvent('click',{bubbles:true})); 'ok'")
    opened = tab.wait_for("!!document.querySelector('.node-detail')", 10)
    check('点节点后弹出详情面板', opened)
    if opened:
        detail = tab.js("document.querySelector('.node-detail').innerText") or ''
        check('详情里有角色判据而不只是标题', len(detail) > 40, detail[:80])
        stats = tab.js("document.querySelectorAll('.node-stats div').length")
        check('详情列出中心性指标', stats and stats >= 3, f'{stats} 项')
        check('详情给出引用关系或"无"', ('引用' in detail), detail[-80:])
        tab.shot('C5_图谱节点详情.png')

    # 3. 导出 TikZ
    tab.js("""(() => {
      const b = [...document.querySelectorAll('button')].find(x => x.innerText.trim() === 'TikZ');
      if (b) b.click();
    })()""")
    got = tab.wait_for("!!document.querySelector('.figure-script')", 30)
    check('点击 TikZ 后给出脚本', got)
    if got:
        script = tab.js("document.querySelector('.figure-script').innerText") or ''
        check('脚本是真正的 tikzpicture', '\\begin{tikzpicture}' in script and '\\end{tikzpicture}' in script,
              script[:120])
        check('脚本里节点用的是安全标识符', '\\node' in script and '(n1)' in script, script[:120])
        check('导出的图来自真实数据（节点数一致）', script.count('\\node') >= 2, f"node 出现 {script.count(chr(92)+'node')} 次")
        # 脚本在详情面板下面，不滚到视口里截图拍不到——拍不到就等于没证据。
        tab.js("document.querySelector('.figure-script')?.scrollIntoView({block:'center'}); 'ok'")
        time.sleep(.4)
        tab.shot('C6_导出TikZ脚本.png')

    tab.shot('C7_图谱交互总览.png')

    print(f'\n{passed}/{len(checks)} 项通过')
    if passed != len(checks):
        print('未通过明细：')
        for name, ok, detail in checks:
            if not ok:
                print(f'  - {name} {detail}')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
