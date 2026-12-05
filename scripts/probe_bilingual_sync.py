"""临时诊断：打印两栏块的绝对位置与一次滚动前后的状态。"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bilingual import EDGE, PORT, URL, Tab, wait_port  # noqa: E402

PROBE = """
(async () => {
  const rAF = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const [left, right] = document.querySelectorAll('.bi-pane');
  const tops = (pane) => {
    const origin = pane.getBoundingClientRect().top + pane.clientTop - pane.scrollTop;
    return [...pane.querySelectorAll('[data-bid]')].map(el => {
      const r = el.getBoundingClientRect();
      return [el.dataset.bid.split(':').slice(1).join(':'), Math.round(r.top - origin), Math.round(r.height)];
    });
  };
  const snapshot = (label) => ({
    label, leftTop: Math.round(left.scrollTop), rightTop: Math.round(right.scrollTop),
    leftH: left.clientHeight, rightH: right.clientHeight,
    leftMax: left.scrollHeight - left.clientHeight, rightMax: right.scrollHeight - right.clientHeight,
    leftTops: tops(left), rightTops: tops(right),
  });
  const before = snapshot('before');
  left.scrollTop = (left.scrollHeight - left.clientHeight) * 0.3;
  await rAF(); await rAF(); await rAF();
  const after = snapshot('after');
  return JSON.stringify({before, after}, null, 1);
})()
"""


def main(doc_title='Attention'):
    proc = subprocess.Popen([EDGE, '--headless=new', '--disable-gpu', '--no-sandbox', '--hide-scrollbars',
                             f'--remote-debugging-port={PORT}', '--window-size=1440,1200', 'about:blank'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_port()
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
        tab.eval("[...document.querySelectorAll('.nav-item')].find(b=>b.innerText.includes('联动阅读'))?.click()")
        time.sleep(1)
        tab.eval(f"""(() => {{
          const sel = document.querySelector('select[aria-label="阅读文献"]');
          const opt = [...sel.options].find(o => o.text.includes('{doc_title}'));
          sel.value = opt.value; sel.dispatchEvent(new Event('change', {{bubbles: true}}));
        }})()""")
        chosen = tab.eval("document.querySelector('select[aria-label=\"阅读文献\"]').value")
        for _ in range(40):
            if tab.eval("document.querySelector('.bi-pane [data-bid]')?.dataset.bid?.split(':')[0] || ''") == chosen:
                break
            time.sleep(.3)
        time.sleep(1)
        print(tab.eval(PROBE))
        tab.ws.close()
    finally:
        proc.terminate()
        time.sleep(.3)


if __name__ == '__main__':
    main()
