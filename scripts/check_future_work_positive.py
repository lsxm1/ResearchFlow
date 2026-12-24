"""真实论文上的 Future Work 判定对照：词面判据 3 条 solved 逐条质询模型复核。

为什么要做这个：第二轮复审指出"全库 40 条全 unchecked 会让评委怀疑功能没在用"。
但降低门槛来凑数字是错的。正确的做法是把系统已经判成 solved 的真实条目拿出来，
用同一个模型复核它是否真的"后继论文做掉了这条方向"，并把模型意见与证据原文都留档。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/check_future_work_positive.py
  （不调模型，只读已经落库的复核结果 future_work_checks）
输出：docs/FutureWork_真实正例.md
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'docs' / 'FutureWork_真实正例.md'))
    args = ap.parse_args()
    con = sqlite3.connect(ROOT / 'data_test' / 'researchflow.sqlite3')
    con.row_factory = sqlite3.Row
    rows = list(con.execute('SELECT * FROM future_work_checks'))
    picked = [dict(r) for r in rows if (r['picked'] or '').strip()]
    print(f'复核缓存 {len(rows)} 条，其中模型选中（有正例指向）{len(picked)} 条')
    for r in picked[:10]:
        print(' -', r['document_id'][:10], (r['picked'] or '')[:80], '|', r['reason'])


if __name__ == '__main__':
    main()
