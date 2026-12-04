"""受控用例：证明「已被后续论文解决」这条判定真的会触发，并且带得出成果句。

为什么要有这个脚本：真实验收库里（Transformer v1/v7 + BERT + Longformer）五条自述方向
全部落在「无法判定」——这本身是正确结论，Longformer 并没有把那两条做掉。但如果只有
"全都判不了"，就无法区分"机制很保守"和"机制根本没在工作"。

于是造一对最小论文：A（2019-01）说"打算把稀疏注意力用到语音识别上"，B（2020-05）
引用了 A，并且正文里有一句"我们把稀疏注意力用到语音识别上，词错率降了 12%"。
系统应当判 A 那条为已解决，并把 B 的第 1 页那句作为证据贴出来。

跑法：./.venv/Scripts/python.exe scripts/demo_future_work.py
产物：docs/未来工作判定_受控用例.png
"""
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.cache' / 'future_work_demo'
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
PORT, HTTP = 9337, 8017
URL = f'http://127.0.0.1:{HTTP}/'
SHOT = ROOT / 'docs' / '未来工作判定_受控用例.png'

A, B = 'demo-a', 'demo-b'
A_TITLE = 'Sparse Attention for Long Documents'
B_TITLE = 'Speech Transformer'

A_BODY = ('We plan to extend sparse attention to the speech recognition domain so that long audio '
          'sequences are processed without chunking them into windows.')
B_CLAIM = ('We apply sparse attention to speech recognition and reduce the word error rate by '
           'twelve percent over the recurrent baseline.')


def seed():
    if DATA.exists():
        shutil.rmtree(DATA)
    DATA.mkdir(parents=True)
    os.environ['RF_DATA_DIR'] = str(DATA)
    sys.path.insert(0, str(ROOT / 'backend'))
    from app.db import connect, init_db
    init_db()
    papers = [(A, 'sparse_attention.pdf', 'a' * 64, A_TITLE, '1901.00001', 1,
               f'{A_TITLE}\n\nAbstract\nWe study sparse attention over long documents.\n\n'
               f'References\n[1] Some Earlier Work. 2018.'),
              (B, 'speech_transformer.pdf', 'b' * 64, B_TITLE, '2005.00002', 1,
               f'{B_TITLE}\n\nAbstract\n{B_CLAIM}\n\n'
               f'References\n[1] {A_TITLE}. 2019.')]
    with connect() as con:
        con.executemany('INSERT INTO documents(id,filename,sha256,title,arxiv_id,version,'
                        'status,page_count,processed_pages,text_pages) VALUES (?,?,?,?,?,?,?,?,?,?)',
                        [(row[0], row[1], row[2], row[3], row[4], row[5], 'ready', 1, 1, 1)
                         for row in papers])
        con.executemany('INSERT INTO pages(document_id,page,text,width,height) VALUES (?,1,?,612,792)',
                        [(A, papers[0][6]), (B, papers[1][6])])
        con.executemany('INSERT INTO chunks(id,document_id,page,text,bbox,kind,section) '
                        'VALUES (?,?,1,?,?,?,?)',
                        [(f'{A}-c1', A, A_BODY, '[]', 'paragraph', '6'),
                         (f'{B}-c1', B, B_CLAIM, '[]', 'paragraph', '1'),
                         (f'{B}-r1', B, '[1] ' + A_TITLE + '. 2019.', '[]', 'reference', 'references')])


def wait_http(url, timeout=40):
    for _ in range(int(timeout / 0.4)):
        try:
            urllib.request.urlopen(url, timeout=1)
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


def main():
    seed()
    env = {**os.environ, 'RF_DATA_DIR': str(DATA)}
    server = subprocess.Popen([str(ROOT / '.venv' / 'Scripts' / 'python.exe'), '-m', 'uvicorn',
                               'app.main:app', '--app-dir', 'backend', '--host', '127.0.0.1',
                               '--port', str(HTTP), '--log-level', 'warning'],
                              cwd=str(ROOT), env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    edge = None
    try:
        if not wait_http(f'http://127.0.0.1:{HTTP}/api/documents'):
            raise SystemExit('演示服务未就绪')
        request = urllib.request.Request(f'http://127.0.0.1:{HTTP}/api/graph',
                                         data=json.dumps({'document_ids': [A, B]}).encode(),
                                         headers={'Content-Type': 'application/json'}, method='POST')
        report = json.loads(urllib.request.urlopen(request, timeout=120).read())
        idea = next(item for item in report['ideas'] if item['document_id'] == A)
        print('判定:', idea['verdict'], '|', json.dumps(report['summary'], ensure_ascii=False))
        print('说明:', idea['why'])
        for hit in idea['solved_by']:
            print(f"证据: {hit['title']} {hit['timeline']} 第 {hit['page']} 页 "
                  f"共用 {hit.get('shared_phrases') or hit.get('shared_terms')}")
            print('  ', hit['quote'][:120])
        if idea['verdict'] != 'solved' or not idea['solved_by']:
            raise SystemExit('受控用例未判为已解决：' + json.dumps(idea, ensure_ascii=False)[:400])

        edge = subprocess.Popen(
            [EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
             f'--remote-debugging-port={PORT}', '--window-size=1440,1500', 'about:blank'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_http(f'http://127.0.0.1:{PORT}/json/version'):
            raise SystemExit('Edge 调试端口未就绪')
        new_tab = urllib.request.Request(f'http://127.0.0.1:{PORT}/json/new?{URL}', method='PUT')
        info = json.loads(urllib.request.urlopen(new_tab, timeout=5).read())
        tab = Tab(info['webSocketDebuggerUrl'])
        tab.call('Page.enable')
        tab.call('Runtime.enable')
        time.sleep(3.0)
        tab.eval("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('引用图谱'))?.click(); 'ok'")
        time.sleep(1.0)
        tab.eval("""(() => { const b = [...document.querySelectorAll('.tool-actions button')]
            .find(x => x.innerText.includes('生成图谱')); b?.click(); return 'clicked'; })()""")
        for _ in range(60):
            if tab.eval("document.querySelectorAll('.idea').length"):
                break
            time.sleep(.5)
        time.sleep(.6)
        shown = json.loads(tab.eval("""(() => {
          const card = document.querySelector('.idea');
          return JSON.stringify({badge: card?.querySelector('.cite-badge')?.innerText ?? '',
            text: (card?.innerText ?? '').replace(/\\s+/g, ' ').slice(0, 320)});
        })()"""))
        print('面板:', shown['badge'], '|', shown['text'])
        tab.eval("""(() => { const h = [...document.querySelectorAll('h3')]
            .find(x => x.innerText.includes('Future Work')); h?.scrollIntoView({block:'start'}); return 'ok'; })()""")
        time.sleep(.6)
        shot = tab.call('Page.captureScreenshot', {'format': 'png'})
        SHOT.write_bytes(base64.b64decode(shot['data']))
        print('截图:', SHOT)
        tab.ws.close()
    finally:
        if edge:
            edge.terminate()
        server.terminate()


if __name__ == '__main__':
    main()
