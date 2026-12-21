"""用 Edge 无头 + CDP 验证中英对照阅读的双向同步滚动。

要验的不是"页面上有没有两个框"，而是三件可证伪的事：
1. 两侧结构块数量相等，且 data-bid 序列逐项相同（对齐是恒等映射）；
2. 滚动左栏后右栏真的跟着动，且位置符合锚点换算（不是按整页百分比）；
3. 反向滚动同样成立——同步是双向的，不是"左栏驱动、右栏被动"。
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
PORT = 9334
BASE = os.getenv('RF_BASE', 'http://127.0.0.1:8016').rstrip('/')
URL = BASE + '/'
DOC_TITLE = 'Attention'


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
        result = self.call('Runtime.evaluate', {'expression': expr, 'returnByValue': True, 'awaitPromise': True})
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'])
        return result.get('result', {}).get('value')


def main():
    global DOC_TITLE
    for arg in sys.argv[1:]:
        if arg.startswith('--doc='):
            DOC_TITLE = arg.split('=', 1)[1]
    proc = subprocess.Popen(
        [EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
         f'--remote-debugging-port={PORT}', '--window-size=1440,1200', 'about:blank'],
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

        tab.eval("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('联动阅读'))?.click()")
        time.sleep(1.2)

        picked = tab.eval(f"""
        (() => {{
          const sel = document.querySelector('select[aria-label="阅读文献"]');
          if (!sel) return 'no select';
          const opt = [...sel.options].find(o => o.text.includes('{DOC_TITLE}'));
          if (!opt) return 'option missing: ' + [...sel.options].map(o => o.text.slice(0, 30)).join('|');
          sel.value = opt.value;
          sel.dispatchEvent(new Event('change', {{bubbles: true}}));
          return 'picked ' + opt.text.slice(0, 40);
        }})()
        """)
        print('选择文献:', picked)

        for _ in range(40):
            if tab.eval("document.querySelectorAll('.bi-block').length"):
                break
            time.sleep(.4)

        # 选文献会触发一次 fetch：等两侧的 data-bid 前缀都换成选中文献，再开始测量，
        # 否则测到的还是上一篇文章的 DOM（会得出"点击没反应"这种假结论）。
        chosen = tab.eval("""(() => {
          const sel = document.querySelector('select[aria-label="阅读文献"]');
          return sel ? sel.value : '';
        })()""")
        for _ in range(40):
            prefix = tab.eval("document.querySelector('.bi-pane [data-bid]')?.dataset.bid?.split(':')[0] || ''")
            if prefix == chosen:
                break
            time.sleep(.3)
        time.sleep(.8)

        if '--next' in sys.argv:
            tab.eval("[...document.querySelectorAll('.tool-actions button')].find(b => b.innerText.includes('下一页'))?.click()")
            for _ in range(40):
                if '第 2 页' in (tab.eval("document.querySelector('.bi-bar')?.innerText || ''") or ''):
                    break
                time.sleep(.4)
            time.sleep(.8)
            print('翻到第 2 页:', tab.eval("document.querySelector('.bi-bar')?.innerText.replace(/\\s+/g,' ')"))

        shape = tab.eval("""
        (() => {
          const panes = [...document.querySelectorAll('.bi-pane')];
          if (panes.length < 2) return JSON.stringify({panes: panes.length});
          const ids = panes.map(p => [...p.querySelectorAll('[data-bid]')].map(e => e.dataset.bid));
          return JSON.stringify({
            panes: panes.length,
            counts: ids.map(list => list.length),
            identical: JSON.stringify(ids[0]) === JSON.stringify(ids[1]),
            bar: document.querySelector('.bi-bar')?.innerText.replace(/\\s+/g, ' '),
            scrollable: panes.map(p => p.scrollHeight - p.clientHeight),
          });
        })()
        """)
        print('对齐结构:', shape)

        # 算法承诺的是「锚点块内已读的比例在两栏相等」：块顶都到视口顶时严格齐平，
        # 块被滚掉一半时两栏也各滚掉一半。不是像素级同偏移——英文段 286px、中文段 180px 时
        # 同样的"读了 20%"在两侧分别是 57px 和 36px，像素差是设计结果，比例差才是错误。
        agreement = tab.eval("""
        (async () => {
          const [left, right] = document.querySelectorAll('.bi-pane');
          const rAF = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          const originOf = (pane) => pane.getBoundingClientRect().top + pane.clientTop - pane.scrollTop;
          const blocksOf = (pane) => [...pane.querySelectorAll('[data-bid]')];
          const anchorIndex = (pane) => {
            const origin = originOf(pane);
            const focus = pane.scrollTop + pane.clientHeight * 0.25;
            let found = 0;
            blocksOf(pane).forEach((el, i) => {
              if (el.getBoundingClientRect().top - origin <= focus) found = i;
            });
            return found;
          };
          const boxOf = (pane, index) => {
            const el = blocksOf(pane)[index];
            const rect = el.getBoundingClientRect();
            return {top: rect.top - originOf(pane), height: Math.max(1, rect.height)};
          };
          const rows = [];
          for (const ratio of [0.1, 0.3, 0.5, 0.7, 0.9]) {
            left.scrollTop = (left.scrollHeight - left.clientHeight) * ratio;
            left.dispatchEvent(new Event('scroll', {bubbles: true}));
            await rAF();
            const k = anchorIndex(left);
            const lb = boxOf(left, k);
            const rb = boxOf(right, k);
            const lf = (left.scrollTop - lb.top) / lb.height;
            const rf = (right.scrollTop - rb.top) / rb.height;
            rows.push({ratio, block: blocksOf(left)[k].dataset.bid.split(':').slice(1).join(':'),
                       readLeft: +lf.toFixed(3), readRight: +rf.toFixed(3),
                       fracDrift: +Math.abs(lf - rf).toFixed(3)});
          }
          return JSON.stringify({rows, maxFracDrift: Math.max(...rows.map(row => row.fracDrift)),
                                 scrollable: [left.scrollHeight - left.clientHeight, right.scrollHeight - right.clientHeight]});
        })()
        """)
        print('块内进度一致:', agreement)

        # 左栏驱动：滚到 60%，看右栏是否按锚点跟进
        forward = tab.eval("""
        (async () => {
          const [left, right] = document.querySelectorAll('.bi-pane');
          const rAF = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          left.scrollTop = (left.scrollHeight - left.clientHeight) * 0.6;
          left.dispatchEvent(new Event('scroll', {bubbles: true}));
          await rAF();
          const anchorIndex = (pane) => {
            const origin = pane.getBoundingClientRect().top + pane.clientTop - pane.scrollTop;
            const blocks = [...pane.querySelectorAll('[data-bid]')];
            const focus = pane.scrollTop + pane.clientHeight * 0.25;
            let found = 0;
            blocks.forEach((el, i) => { if (el.getBoundingClientRect().top - origin <= focus) found = i; });
            return found;
          };
          const leftRatio = left.scrollTop / (left.scrollHeight - left.clientHeight);
          return JSON.stringify({
            leftTop: Math.round(left.scrollTop), rightTop: Math.round(right.scrollTop),
            leftAnchor: anchorIndex(left), rightAnchor: anchorIndex(right),
            rightRatio: +(right.scrollTop / Math.max(1, right.scrollHeight - right.clientHeight)).toFixed(3),
            leftRatio: +leftRatio.toFixed(3),
          });
        })()
        """)
        print('左栏驱动:', forward)

        # 右栏驱动：反向，验证同步是双向的
        backward = tab.eval("""
        (async () => {
          const [left, right] = document.querySelectorAll('.bi-pane');
          const rAF = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          right.scrollTop = (right.scrollHeight - right.clientHeight) * 0.2;
          right.dispatchEvent(new Event('scroll', {bubbles: true}));
          await rAF();
          return JSON.stringify({
            leftTop: Math.round(left.scrollTop), rightTop: Math.round(right.scrollTop),
            rightRatio: +(right.scrollTop / Math.max(1, right.scrollHeight - right.clientHeight)).toFixed(3),
            leftRatio: +(left.scrollTop / Math.max(1, left.scrollHeight - left.clientHeight)).toFixed(3),
          });
        })()
        """)
        print('右栏驱动:', backward)

        # 点左栏某段，两侧同时定位到该段。比的是「块顶在视口里的位置」，
        # 不是块在内容里的绝对坐标——绝对坐标天然不同（前面块高不同）。
        click = tab.eval("""
        (async () => {
          const rAF = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
          const pane = document.querySelectorAll('.bi-pane')[0];
          const blocks = [...pane.querySelectorAll('[data-bid]')];
          const target = blocks[Math.min(3, blocks.length - 1)];
          const id = target.dataset.bid;
          target.click();
          await rAF();
          const [left, right] = document.querySelectorAll('.bi-pane');
          const viewTop = (node) => node.getBoundingClientRect().top + node.clientTop;
          const offsetOf = (node) => {
            const el = node.querySelector(`[data-bid="${id}"]`);
            return el ? Math.round(el.getBoundingClientRect().top - viewTop(node)) : null;
          };
          return JSON.stringify({id, leftViewportOffset: offsetOf(left), rightViewportOffset: offsetOf(right),
            activeLeft: left.querySelectorAll('.bi-block.active').length,
            activeRight: right.querySelectorAll('.bi-block.active').length,
            rightHasChinese: /[\\u4e00-\\u9fff]/.test(right.innerText)});
        })()
        """)
        print('点击定位:', click)

        if '--translate' in sys.argv:
            # 走一遍真实交互：点"翻译这 N 段"，等按钮变成"译文已齐"，再核对右栏是否真有中文。
            print('翻译前:', tab.eval("document.querySelector('.bi-bar')?.innerText.replace(/\\s+/g,' ')"))
            tab.eval("""[...document.querySelectorAll('.bi-bar button')].find(b => b.innerText.includes('翻译'))?.click()""")
            for _ in range(60):
                if tab.eval("document.querySelector('.bi-bar button')?.innerText.includes('译文已齐')"):
                    break
                time.sleep(1)
            print('翻译后:', tab.eval("""
            (() => {
              const bar = document.querySelector('.bi-bar').innerText.replace(/\\s+/g, ' ');
              const right = document.querySelectorAll('.bi-pane')[1];
              const blocks = [...right.querySelectorAll('[data-bid]')];
              const withChinese = blocks.filter(el => /[\\u4e00-\\u9fff]/.test(el.innerText)).length;
              const warnings = [...right.querySelectorAll('.bi-warn')].map(el => el.innerText);
              return JSON.stringify({bar, blocks: blocks.length, withChinese, warnings});
            })()
            """))

        metrics = tab.call('Page.getLayoutMetrics')
        height = int(metrics['cssContentSize']['height'])
        tab.call('Emulation.setDeviceMetricsOverride',
                 {'width': 1440, 'height': min(height, 3000), 'deviceScaleFactor': 1, 'mobile': False})
        shot = tab.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': True})
        out = Path(tempfile.gettempdir()) / 'shots' / 'bilingual.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(shot['data']))
        print('截图:', out, '高度', min(height, 3000))
        tab.ws.close()
    finally:
        proc.terminate()
        time.sleep(.5)


if __name__ == '__main__':
    main()
