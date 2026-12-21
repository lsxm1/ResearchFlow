"""用 Edge 无头 + CDP 验证「Future Work 去重与已解决判定」。

要验的四件事，每件都对应一个会静默出错的地方：
1. 面板上的数字来自接口，不是前端自己算的（对账逐项比对）；
2. 去重在真实文献上真的发生了（同一篇 v1/v7 说同一件事，只能出一条）；
3. 每条"已解决"都挂着成果句与页码，没有证据的宁可写"无法判定"；
4. 判不了的条目必须留在面板上，不能被过滤掉。

跑法：先起服务（RF_DATA_DIR=data_test，端口 8016），再
  ./.venv/Scripts/python.exe scripts/check_future_work.py
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT = 9336
BASE = os.getenv('RF_BASE', 'http://127.0.0.1:8016').rstrip('/')
URL = BASE + '/'
# 收进 Longformer（arXiv:2004.05150，2020-04）是有意的：它是 Transformer 那两条未来工作
# 的真实后继，也是这三个状态能否被区分开的关键——
#   · "把自注意力限制在局部窗口"：Longformer 真的做了，但它写的是 fixed-size window
#     attention，词面对不上，只能靠模型复核认出来 → solved；
#   · "把模型用到图像/音频/视频"：原文同时提了"局部受限注意力"，Longformer 只做了那半边，
#     多模态一个都没碰 → partial（做了一部分，不能说做完）；
#   · BERT 那条：确实没做 → unchecked。
# 三种状态各出一条，才算把"时间线消歧"这件事做成了可证伪的。
SCOPE = ['932d5277d7754835be457434e294b7f9', 'testtrans', 'b70265c8c7f447f4b13c3c8e41108dd4',
         '6412e7e7b05b448cb2611392ccd3e82e']


def page_scope():
    """页面未勾选文献时默认对全库建图；脚本若写死这 4 篇，对账必然对不上界面。"""
    with urllib.request.urlopen(f'{BASE}/api/documents', timeout=30) as response:
        docs = json.load(response)
    return [d['id'] for d in docs if d.get('status') == 'ready' and not d.get('archived')]
SHOT = Path(__file__).resolve().parents[1] / 'docs' / '未来工作判定.png'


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


def post(path, body):
    request = urllib.request.Request(f'{BASE}/api{path}', data=json.dumps(body).encode(),
                                    headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def audit(report):
    """接口自检：结论必须自带证据，没有证据的不许叫"已解决"。"""
    problems = []
    ideas = report['ideas']
    for idea in ideas:
        if idea['verdict'] == 'solved':
            if not idea['solved_by']:
                problems.append(f"已解决但没有成果句：{idea['quote'][:40]}")
            for hit in idea['solved_by']:
                if not hit.get('quote') or not hit.get('page') or not hit.get('timeline'):
                    problems.append(f"成果句缺页码/时间：{hit['title'][:24]}")
                if not (hit.get('shared_phrases') or hit.get('shared_terms')):
                    problems.append(f"成果句没有共用词：{hit['title'][:24]}")
        if len(idea['sources']) != idea['duplicates'] + 1:
            problems.append(f"去重计数不符：{idea['quote'][:30]}")
        if not idea['why']:
            problems.append(f"缺判定说明：{idea['quote'][:30]}")
        if idea['verdict'] == 'unchecked' and not idea['examined'] and '没有' not in idea['why']:
            problems.append(f"判不了却没说明查过谁：{idea['quote'][:30]}")
    if report['summary']['deduped'] != len(ideas):
        problems.append('summary.deduped 与列表长度不一致')
    if report['summary']['raw'] - report['summary']['deduped'] != report['summary']['merged']:
        problems.append('合并数 = 原始数 - 去重后数 不成立')
    return problems


def main():
    report = post('/graph', {'document_ids': page_scope()})
    print('接口返回:', json.dumps(report['summary'], ensure_ascii=False))
    print('判定方法:', report['method'])
    for idea in report['ideas']:
        print(f"  [{idea['verdict']}] {idea['timeline']} 重复 {idea['duplicates']} "
              f"| {idea['quote'][:58]}")
        for hit in idea['solved_by']:
            print(f"      证据 {hit['title'][:26]} {hit['timeline']} 第 {hit['page']} 页 "
                  f"共用 {hit.get('shared_phrases') or hit.get('shared_terms')}")
    flaws = audit(report)
    print('接口自检:', '通过' if not flaws else flaws)
    if flaws:
        raise SystemExit('接口自检未通过：' + '；'.join(flaws))

    proc = subprocess.Popen(
        [EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
         f'--remote-debugging-port={PORT}', '--window-size=1440,1600', 'about:blank'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_port():
            raise SystemExit('Edge 调试端口未就绪')
        request = urllib.request.Request(f'http://127.0.0.1:{PORT}/json/new?{URL}', method='PUT')
        info = json.loads(urllib.request.urlopen(request, timeout=5).read())
        tab = Tab(info['webSocketDebuggerUrl'])
        tab.call('Page.enable')
        tab.call('Runtime.enable')
        time.sleep(3.0)
        for _ in range(30):
            if tab.eval("document.querySelectorAll('.nav-item').length"):
                break
            time.sleep(.4)
        tab.eval("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('引用图谱'))?.click(); 'ok'")
        time.sleep(1.2)
        tab.eval("""(() => { const b = [...document.querySelectorAll('.tool-actions button')]
            .find(x => x.innerText.includes('生成图谱')); b?.click(); return 'clicked'; })()""")
        for _ in range(60):
            if tab.eval("document.querySelectorAll('.idea').length"):
                break
            time.sleep(.5)
        time.sleep(.8)

        shown = json.loads(tab.eval("""(() => {
          const note = document.querySelector('.tool-box')?.innerText.match(/原文共\\s*(\\d+)\\s*条自述方向[\\s\\S]{0,80}/)?.[0] ?? '';
          const cards = [...document.querySelectorAll('.idea')];
          return JSON.stringify({note: note.replace(/\\s+/g,' '), cards: cards.length,
            badges: cards.map(c => c.querySelector('.cite-badge')?.innerText ?? ''),
            quotes: cards.map(c => (c.querySelector('blockquote')?.innerText ?? '').slice(0, 40))});
        })()"""))
        print('面板文案:', shown['note'])
        print('卡片数:', shown['cards'], '徽章:', shown['badges'])

        summary = report['summary']
        ok = (f"{summary['raw']} 条" in shown['note']
              and f"去重后 {summary['deduped']} 条" in shown['note']
              and f"{summary['solved']} 条已被" in shown['note']
              and (not summary.get('partial') or f"{summary['partial']} 条部分解决" in shown['note']))
        print('与接口一致:', ok)
        print('去重生效:', summary['merged'] > 0 and shown['cards'] == summary['deduped'])
        print('无证据不判:', all(idea['verdict'] not in ('solved', 'partial') or idea['solved_by']
                             for idea in report['ideas']))
        print('三态可分:', summary['solved'] > 0 and summary['partial'] > 0 and summary['unchecked'] > 0)
        print('徽章与判定一致:', sorted(shown['badges']) == sorted(
            {'solved': '已被解决', 'partial': '部分已解决', 'open': '仍开放', 'unchecked': '无法判定'}[i['verdict']]
            for i in report['ideas']))

        tab.eval("""(() => { const h = [...document.querySelectorAll('h3')]
            .find(x => x.innerText.includes('Future Work')); h?.scrollIntoView({block:'start'});
            return 'ok'; })()""")
        time.sleep(.8)
        shot = tab.call('Page.captureScreenshot', {'format': 'png'})
        SHOT.parent.mkdir(exist_ok=True)
        SHOT.write_bytes(__import__('base64').b64decode(shot['data']))
        print('截图:', SHOT)
        tab.ws.close()
    finally:
        proc.terminate()


if __name__ == '__main__':
    sys.exit(main())
