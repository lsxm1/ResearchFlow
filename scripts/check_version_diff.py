"""用 Edge 无头 + CDP 验证「版本对比」面板。

要验的不是"页面渲染出来了"，而是四件可证伪的事：
1. 自动选中同一篇论文的两个不同版本（不是随便挑两篇）；
2. 面板上的数字与 API 返回一致（界面不是自己算的，也不是写死的）；
3. 「改写」条目真的标到了词级——<del> 与 <ins> 同时存在，且删/插的词不同；
4. 点小节筛选 → 片段真的变少且都属于该小节；点页码 → 两版原版页面都加载成功。
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9335
BASE = os.getenv('RF_BASE', 'http://127.0.0.1:8016').rstrip('/')
URL = BASE + '/'
OLD, NEW = '407f47ad340d4cfa9f06beae47baf8a9', 'testtrans'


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

    def eval(self, expr):
        result = self.call('Runtime.evaluate', {'expression': expr, 'returnByValue': True,
                                                'awaitPromise': True})
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'])
        return result.get('result', {}).get('value')


def api(path):
    with urllib.request.urlopen(f'{BASE}/api{path}', timeout=120) as response:
        return json.load(response)


def main():
    expected = api(f'/documents/{OLD}/diff/{NEW}?threshold=0.6')
    proc = subprocess.Popen(
        [EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
         f'--remote-debugging-port={PORT}', '--window-size=1440,1400', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_port():
            raise SystemExit('Edge 调试端口未就绪')
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/json/new?{URL}', method='PUT')
        info = json.loads(urllib.request.urlopen(req, timeout=5).read())
        tab = Tab(info['webSocketDebuggerUrl'])
        tab.call('Page.enable')
        tab.call('Runtime.enable')
        time.sleep(3.5)

        for _ in range(30):
            if tab.eval("document.querySelectorAll('.nav-item').length"):
                break
            time.sleep(.4)
        print('导航项:', tab.eval("Array.from(document.querySelectorAll('.nav-item')).map(b=>b.innerText).join(' / ')"))

        _opened = tab.eval("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('版本对比'))?.click(); 'ok'")
        for _ in range(40):
            if tab.eval("document.querySelectorAll('.diff-chunk').length"):
                break
            time.sleep(.4)
        time.sleep(.6)

        picked = tab.eval("""(() => {
          const [oldSel, newSel] = document.querySelectorAll('.diff-bar select');
          if (!oldSel || !newSel) return 'no select';
          const text = (sel) => [...sel.options].find(o => o.value === sel.value)?.text ?? '';
          return JSON.stringify({old: text(oldSel), new: text(newSel),
            samePaper: text(oldSel).includes('Attention') && text(newSel).includes('Attention')});
        })()""")
        print('自动选中:', picked)

        shown = json.loads(tab.eval("""(() => {
          const stats = [...document.querySelectorAll('.diff-stat')]
            .map(el => el.innerText.replace(/\\s+/g, ' ').trim());
          return JSON.stringify({stats, chunks: document.querySelectorAll('.diff-chunk').length,
            sections: document.querySelectorAll('.diff-section').length});
        })()"""))
        stats = shown['stats']
        ok_ratio = str(round(expected['stats']['same_ratio'] * 100)) + '%' in stats[0]
        ok_changed = stats[1].startswith(str(expected['stats']['changed']))
        ok_added = stats[2].startswith(str(expected['stats']['added']))
        print(f"面板统计: {stats}")
        print(f"与接口一致: 一致率 {ok_ratio}｜改写 {ok_changed}｜新增 {ok_added}"
              f"｜片段 {shown['chunks']}（接口 {min(expected['stats']['chunks'], 60)}）")

        marks = json.loads(tab.eval("""(() => {
          const chunk = [...document.querySelectorAll('.diff-chunk.changed')]
            .find(c => c.querySelector('del') && c.querySelector('ins'));
          if (!chunk) return JSON.stringify({found: false});
          const del = [...chunk.querySelectorAll('del')].map(el => el.innerText);
          const ins = [...chunk.querySelectorAll('ins')].map(el => el.innerText);
          const line = chunk.querySelector('.diff-line.new');
          return JSON.stringify({found: true, del, ins,
            restored: line ? line.innerText.trim().length > 40 : false,
            score: chunk.querySelector('.diff-score')?.innerText ?? ''});
        })()"""))
        print('词级标记:', marks)

        filtered = json.loads(tab.eval("""(() => {
          const rows = [...document.querySelectorAll('.diff-section')];
          const target = rows.find(b => /\\d/.test(b.innerText) && !b.classList.contains('active'));
          if (!target) return JSON.stringify({found: false});
          const section = target.innerText.replace(/\\d+\\s*$/, '').trim();
          target.click();
          return JSON.stringify({found: true, section, before: rows.length});
        })()"""))
        time.sleep(1.2)
        after = json.loads(tab.eval("""(() => {
          const chunks = [...document.querySelectorAll('.diff-chunk')];
          const headers = chunks.map(c => c.querySelector('header')?.innerText ?? '');
          const active = document.querySelector('.diff-section.active')?.innerText ?? '';
          return JSON.stringify({chunks: chunks.length, active,
            allInSection: headers.every(h => h.includes(active.replace(/\\d+\\s*$/, '').trim())),
            headerSample: headers[0]?.replace(/\\s+/g, ' ').slice(0, 80)});
        })()"""))
        print('小节筛选:', filtered, '→', after)

        tab.eval("document.querySelector('.diff-section')?.click()")
        time.sleep(1)
        # 必须挑「改写」片段：新增/删除只在一侧有页，单侧显示才是对的。
        # 先验单侧，再验双侧，两个都不能塌成"永远两栏"或"永远一栏"。
        one_side = tab.eval("""(() => {
          const chunk = [...document.querySelectorAll('.diff-chunk')]
            .find(c => !c.classList.contains('changed') && c.querySelector('.diff-pages button'));
          if (!chunk) return 'no single-side chunk';
          chunk.querySelector('.diff-pages button').click();
          return chunk.className.replace('diff-chunk ', '');
        })()""")
        for _ in range(20):
            single = json.loads(tab.eval("""(() => {
              const imgs = [...document.querySelectorAll('.diff-preview img')];
              return JSON.stringify({count: imgs.length,
                ready: imgs.every(i => i.complete && i.naturalWidth > 0)});
            })()"""))
            if single['count'] and single['ready']:
                break
            time.sleep(.4)
        print('单侧片段原版页:', one_side, '→', single)

        opened_pages = tab.eval("""(() => {
          const chunk = [...document.querySelectorAll('.diff-chunk.changed')]
            .find(c => c.querySelectorAll('.diff-pages button').length >= 2);
          if (!chunk) return 'no two-sided chunk';
          const buttons = chunk.querySelectorAll('.diff-pages button');
          buttons[0].click();
          return [...buttons].map(b => b.innerText).join(' / ');
        })()""")
        for _ in range(30):
            loaded = tab.eval("""(() => {
              const imgs = [...document.querySelectorAll('.diff-preview img')];
              return JSON.stringify({count: imgs.length,
                ready: imgs.every(i => i.complete && i.naturalWidth > 0),
                sizes: imgs.map(i => i.naturalWidth + 'x' + i.naturalHeight)});
            })()""")
            if json.loads(loaded)['count'] >= 2 and json.loads(loaded)['ready']:
                break
            time.sleep(.5)
        print('改写片段原版页对照:', opened_pages, '→', loaded)

        tab.eval("document.querySelector('.diff-section')?.click()")
        time.sleep(.6)
        height = tab.eval("document.documentElement.scrollHeight")
        shot = tab.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': True})
        out = Path(tempfile.gettempdir()) / 'shots' / 'version_diff.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(shot['data']))
        print('截图:', out, '高度', min(height, 3200))
        tab.ws.close()
    finally:
        proc.terminate()
        time.sleep(.5)


if __name__ == '__main__':
    sys.exit(main())
