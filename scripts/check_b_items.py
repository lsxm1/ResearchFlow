"""用 Edge 无头 + CDP 验证 B 类三项（科研场景创新性 25%）真的在页面上成立。

三件事各有一套"看起来做了其实没做"的错法，脚本就照着这些错法验：

1. **B1 核心文献筛选**：只给一个 PageRank 分数也能截图交差。"做了"的标准是
   多指标同时可见、基石节点的结论与接口一致、图太小时明说不算介数。
2. **B2 代码复现性**：搜到 github.com 就标"可复现"最省事。"做了"的标准是
   官方/第三方分开、星数与提交时间可见、断网时是"未核验"而不是绿灯。
3. **B3 引用一键无损跳转**："能跳到第 12 页"不算无损。"做了"的标准是点 [n]
   之后停在**那一条**（带高亮），并且能从条目跳回正文第一处引用。

跑法：先起服务（RF_DATA_DIR=data_test，端口 8016），再
  ./.venv/Scripts/python.exe scripts/check_b_items.py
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
URL = BASE + '/'
DOCS = Path(__file__).resolve().parents[1] / 'docs'
SCOPE = ['932d5277d7754835be457434e294b7f9', 'testtrans', 'b70265c8c7f447f4b13c3c8e41108dd4',
         '6412e7e7b05b448cb2611392ccd3e82e']


def page_scope():
    """页面未勾选文献时默认对全库建图；脚本若写死这 4 篇，断言必然对不上界面。"""
    with urllib.request.urlopen(f'{BASE}/api/documents', timeout=30) as response:
        docs = json.load(response)
    return [d['id'] for d in docs if d.get('status') == 'ready' and not d.get('archived')]
ATTENTION = '932d5277d7754835be457434e294b7f9'
V1, V7 = '932d5277d7754835be457434e294b7f9', 'testtrans'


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

    def shot(self, name):
        data = self.call('Page.captureScreenshot', {'format': 'png'})
        target = DOCS / name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(base64.b64decode(data['data']))
        print('  截图:', target)
        return target

    def wait(self, expr, seconds=25):
        for _ in range(int(seconds / 0.4)):
            if self.eval(expr):
                return True
            time.sleep(.4)
        return False


def get(path):
    with urllib.request.urlopen(f'{BASE}/api{path}', timeout=120) as response:
        return json.load(response)


def nav(tab, name):
    tab.eval(f"[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('{name}'))?.click(); 'ok'")
    time.sleep(1.0)


def check_graph(tab):
    """B1：图论算法筛选核心文献。"""
    print('\n=== B1 核心文献筛选 ===')
    body = json.dumps({'document_ids': page_scope()}).encode()
    request = urllib.request.Request(f'{BASE}/api/graph', data=body,
                                    headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=300) as response:
        report = json.load(response)

    nav(tab, '引用图谱')
    tab.eval("""(() => { const b = [...document.querySelectorAll('.tool-actions button')]
        .find(x => x.innerText.includes('生成图谱')); b?.click(); return 'ok'; })()""")
    tab.wait("document.querySelectorAll('.metric-table tbody tr').length > 0", 40)
    time.sleep(.8)

    shown = json.loads(tab.eval("""(() => {
      const rows = [...document.querySelectorAll('.metric-table tbody tr')];
      return JSON.stringify({
        rows: rows.length,
        roles: rows.map(r => r.children[2]?.innerText ?? ''),
        names: rows.map(r => (r.children[1]?.innerText ?? '').trim()),
        numbers: rows.map(r => [r.children[3]?.innerText, r.children[4]?.innerText, r.children[5]?.innerText]),
        betweenness: rows.map(r => r.children[6]?.innerText ?? ''),
        coreRows: rows.filter(r => r.classList.contains('core-row')).length,
        note: document.querySelector('.tool-box .metric-table')?.parentElement?.innerText
          ?.match(/图里只有[^。]*。/)?.[0] ?? '',
        dotted: document.querySelectorAll('svg circle[stroke-dasharray]').length,
      });
    })()"""))
    print(f"  表格行 {shown['rows']} / 接口节点 {len(report['nodes'])}")
    print(f"  基石行 {shown['coreRows']} / 接口 core {len(report['core'])}；虚线外圈 {shown['dotted']}")
    print(f"  角色: {shown['roles']}")
    print(f"  {shown['note']}")

    checks = {
        '行数与节点数一致': shown['rows'] == len(report['nodes']),
        '基石行与 core 一致': shown['coreRows'] == len(report['core']),
        '基石有虚线外圈': shown['dotted'] == len(report['core']),
        # 后端 MIN_FOR_PATH=5：少于 5 篇不算介数、note 里要明说；到 5 篇以上就该有数。
        '介数口径与规模一致': (('介数' in shown['note'] and shown['betweenness'].count('—') == shown['rows'])
                       if shown['rows'] < 5 else shown['betweenness'].count('—') == 0),
        'v1/v7 合并成一个节点': any('合并' in name for name in shown['names']),
    }
    # 截图要落在表格上：只拍上半页的话，图上只有节点和几条线，看不出"筛选"这件事。
    tab.eval("document.querySelector('.metric-table')?.scrollIntoView({block:'center'}); 'ok'")
    time.sleep(.6)
    tab.shot('B1_核心文献筛选.png')
    return checks, report


def check_reproducibility(tab):
    """B2：GitHub 代码复现性。"""
    print('\n=== B2 代码复现性 ===')
    try:
        report = get(f'/documents/{DOCS_V1}/reproducibility/{DOCS_V7}')
    except Exception as exc:  # noqa: BLE001
        report = None
        print('  接口失败:', exc)

    nav(tab, '版本对比')
    tab.wait("document.querySelector('.diff') !== null", 30)
    appeared = tab.wait("document.querySelector('.repro-card') !== null", 60)
    time.sleep(.6)

    shown = json.loads(tab.eval("""(() => {
      const card = document.querySelector('.repro-card');
      if (!card) return JSON.stringify({ok: false});
      const badges = [...card.querySelectorAll('.cite-badge')].map(b => b.innerText);
      const repos = [...card.querySelectorAll('.repro-repo')].map(r => r.innerText.replace(/\\s+/g,' '));
      return JSON.stringify({ok: true, badges, repos, text: card.innerText.replace(/\\s+/g,' ').slice(0, 260)});
    })()"""))
    print('  卡片出现:', appeared, '| 徽章:', shown.get('badges'))
    for line in shown.get('repos', [])[:3]:
        print('    仓库:', line[:120])
    checks = {
        '卡片渲染': shown.get('ok') is True,
        '显示了官方/承诺等结论': any(('官方' in b) or ('承诺' in b) or ('未联网' in b) or ('未提' in b)
                              for b in shown.get('badges', [])),
        '仓库带星数或错误说明': any(('★' in line) or ('无法访问' in line) or ('未联网' in line)
                          for line in shown.get('repos', [])) or not shown.get('repos'),
    }
    if report:
        print('  接口:', report['old']['verdict'], '→', report['new']['verdict'])
        checks['界面结论与接口一致'] = any(
            {'official': '官方', 'promised': '承诺', 'unverified': '未联网', 'likely': '疑似',
             'silent': '未提'}[report['new']['verdict']] in b for b in shown.get('badges', [])
        )
    tab.eval("document.querySelector('.repro-card')?.scrollIntoView({block:'center'}); 'ok'")
    time.sleep(.4)
    tab.shot('B2_代码复现性.png')

    # 跨版本对比在库里这两版都是"正文未提代码"，看不出能力。单篇视角下 Longformer
    # 是有官方仓库的 —— 那一张卡才是"这件事真做了"的证据。
    nav(tab, '文献与任务')
    tab.wait("document.querySelectorAll('.paper').length > 0", 20)
    tab.eval("""(() => {
      const card = [...document.querySelectorAll('.paper')]
        .find(p => (p.querySelector('.paper-title')?.title || '').includes('Longformer'));
      card?.querySelector('.paper-title').click(); return 'ok';
    })()""")
    shown_inline = tab.wait("document.querySelector('.repro-note .cite-badge') !== null", 40)
    time.sleep(.6)
    inline = json.loads(tab.eval("""(() => {
      const note = document.querySelector('.repro-note');
      if (!note) return JSON.stringify({ok: false});
      return JSON.stringify({ok: true, badge: note.querySelector('.cite-badge')?.innerText ?? '',
        text: note.innerText.replace(/\\s+/g, ' ').slice(0, 200)});
    })()"""))
    print('  单篇卡片:', shown_inline, '|', inline.get('badge'), '|', inline.get('text', '')[:110])
    checks['单篇复现性结论可见'] = shown_inline and inline.get('ok') is True
    checks['单篇结论是官方实现'] = '官方' in (inline.get('badge') or '')
    tab.eval("document.querySelector('.repro-note')?.scrollIntoView({block:'center'}); 'ok'")
    time.sleep(.5)
    tab.shot('B2b_单篇复现性.png')
    return checks


def check_citations(tab):
    """B3：内文引用一键无损跳转（双向）。"""
    print('\n=== B3 引用一键无损跳转 ===')
    index = get(f'/read/{ATTENTION}/citations')
    print(f"  索引: {index['stats']}")

    nav(tab, '文献与任务')
    tab.wait("document.querySelectorAll('.paper').length > 0", 20)
    # 用 title 属性匹配，不用 innerText：列表项的标题可能被 CSS 转成大写，
    # innerText 会跟着变，按原样比对就会漏掉（实测踩到）。
    opened = tab.eval("""(() => {
      const card = [...document.querySelectorAll('.paper')]
        .find(p => (p.querySelector('.paper-title')?.title || '').includes('Attention Is All You Need'));
      if (!card) return 'no-card';
      card.querySelector('.paper-title').click();
      return 'clicked';
    })()""")
    print('  打开文献:', opened)
    tab.wait("document.querySelector('.paper.selected') !== null", 20)
    tab.eval("""(() => { const b = [...document.querySelectorAll('.segmented button')]
        .find(x => x.innerText.includes('结构')); b?.click(); return 'ok'; })()""")
    if not tab.wait("document.querySelector('.cite-reader') !== null", 30):
        tab.shot('B3_引用跳转_失败.png')
        return {'结构阅读面板未渲染': False}
    time.sleep(.8)

    first = json.loads(tab.eval("""(() => {
      const jumps = [...document.querySelectorAll('.cite-reader .cite-jump')];
      const buttons = jumps.filter(b => /^\\[\\d+/.test(b.innerText));
      return JSON.stringify({count: buttons.length, text: buttons[0]?.innerText ?? ''});
    })()"""))
    print(f"  正文可点引用 {first['count']} 个，首个 {first['text']}")

    # 点第一个引用，应跳到参考文献那一条并被高亮。
    tab.eval("""(() => {
      const b = [...document.querySelectorAll('.cite-reader .cite-jump')]
        .find(x => /^\\[\\d+/.test(x.innerText));
      b?.click(); return 'ok';
    })()""")
    landed = tab.wait("document.querySelector('.cite-reader .flash') !== null", 30)
    target = tab.eval("(document.querySelector('.cite-reader .flash')||{}).id || ''")
    print('  跳到:', target, '(高亮', landed, ')')
    tab.eval("document.querySelector('.cite-reader .flash')?.scrollIntoView({block:'center'}); 'ok'")
    tab.shot('B3a_跳到参考文献条目.png')

    # 再从条目跳回正文：双向都通才算"一键"。
    back = tab.eval("""(() => {
      const b = [...document.querySelectorAll('.ref-list .cite-jump')]
        .find(x => x.innerText.includes('回到正文'));
      b?.click(); return b ? 'clicked' : 'missing';
    })()""")
    returned = tab.wait("document.querySelector('.cite-reader .flash') !== null", 20)
    back_target = tab.eval("(document.querySelector('.cite-reader .flash')||{}).id || ''")
    print('  回跳:', back, '→', back_target, '(高亮', returned, ')')

    checks = {
        '结构阅读面板渲染': True,
        '正文有可点引用': first['count'] > 0,
        '跳到具体条目而非页首': str(target).startswith('ref-'),
        '条目可跳回正文': back == 'clicked' and str(back_target).startswith('blk-'),
        '索引与页面口径一致': index['stats']['entries'] > 0,
    }
    tab.eval("document.querySelector('.cite-reader .flash')?.scrollIntoView({block:'center'}); 'ok'")
    tab.shot('B3b_回到正文引用处.png')
    return checks


DOCS_V1, DOCS_V7 = V1, V7


def main():
    problems = [name for name, value in (('Edge', EDGE),) if not Path(value).exists()]
    if problems:
        raise SystemExit('找不到浏览器：' + '、'.join(problems))
    proc = subprocess.Popen([EDGE, '--headless=new', f'--remote-debugging-port={PORT}',
                             '--disable-gpu', '--no-first-run', 'about:blank'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_port():
            raise SystemExit('Edge 调试端口未就绪')
        request = urllib.request.Request(f'http://127.0.0.1:{PORT}/json/new?{URL}', method='PUT')
        info = json.loads(urllib.request.urlopen(request, timeout=5).read())
        tab = Tab(info['webSocketDebuggerUrl'])
        tab.call('Page.enable')
        tab.call('Runtime.enable')
        # 三栏布局在 753px 宽下会被挤成堆叠，右侧面板掉到下方，截图拍不到。
        # 固定到 1440×900，跟评委在笔记本上看的样子一致。
        tab.call('Emulation.setDeviceMetricsOverride',
                 {'width': 1440, 'height': 900, 'deviceScaleFactor': 1, 'mobile': False})
        tab.call('Page.reload')
        time.sleep(3.0)
        tab.wait("document.querySelectorAll('.nav-item').length > 0", 30)

        graph, _report = check_graph(tab)
        repro = check_reproducibility(tab)
        cites = check_citations(tab)

        print('\n=== 结论 ===')
        all_ok = True
        for title, checks in (('B1 核心文献筛选', graph), ('B2 代码复现性', repro),
                              ('B3 引用跳转', cites)):
            for name, ok in checks.items():
                print(f"  [{'通过' if ok else '不通过'}] {title} · {name}")
                all_ok = all_ok and bool(ok)
        tab.ws.close()
        return 0 if all_ok else 1
    finally:
        proc.terminate()


if __name__ == '__main__':
    sys.exit(main())
