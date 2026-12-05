"""扫描件端到端验收：识别出来的文字，能不能当真证据用。

跑三件事，都是"如果 OCR 只是看起来跑通了就会露馅"的地方：

1. **问答能不能给出锚点**——扫描件没有原生文本层，锚点完全依赖 OCR 的 bbox。
   如果 bbox 对不上，跳转就会落到页首或者别的段落，那不是"锚点"。
2. **锚点是否无损**——把证据文本拿回该页的 OCR 全文里做包含判断。对不上就说明
   前端跳过去看到的东西和答案引用的话不是同一段。
3. **公式区识别成什么样**——Transformer 论文 3.1/3.2 节有大量公式。OCR 对排版公式
   基本无解，这一项大概率难看。难看也要量出来，而不是不测。

    RF_DATA_DIR=data_test .venv/Scripts/python.exe scripts/probe_scan_qa.py
    RF_DATA_DIR=data_test .venv/Scripts/python.exe scripts/probe_scan_qa.py --doc <id>
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from fastapi.testclient import TestClient  # noqa: E402

from app.db import connect, init_db  # noqa: E402
from app.main import app  # noqa: E402

QUESTIONS = [
    'How many attention heads does the base Transformer use?',
    'What is the dimensionality of the feed-forward inner layer?',
]


def pick_scan_doc(explicit=None):
    if explicit:
        return explicit
    # 只挑真实论文：压测合成件的标题是 "1. Long document page" / "Section 1. ..."，
    # 既没有公式也没有参考文献，拿它验锚点等于自己骗自己。
    with connect() as con:
        row = con.execute(
            "SELECT id FROM documents WHERE ocr_pages > 0 AND archived=0 "
            "AND title NOT LIKE 'Section %' AND title NOT LIKE '%Long document page%' "
            "ORDER BY page_count DESC LIMIT 1").fetchone()
        if row:
            return row['id']
        row = con.execute(
            "SELECT id FROM documents WHERE ocr_pages > 0 AND archived=0 LIMIT 1").fetchone()
    return row['id'] if row else None


def wait(client, task_id, timeout=180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        payload = client.get(f'/api/tasks/{task_id}').json()
        if payload['status'] in {'completed', 'failed'}:
            return payload
        time.sleep(1)
    return client.get(f'/api/tasks/{task_id}').json()


def page_text(client, doc_id, page):
    return client.get(f'/api/documents/{doc_id}/pages/{page}').json()


def squash(text):
    """把空白归一化。

    证据文本是"块内多行拼接"，页全文本是"全页块拼接"，两者换行位置本来就不一样。
    直接用 `in` 判断会把完全正确的锚点判成错位（实测撞过一次，块原文逐字一致）。
    """
    return ' '.join((text or '').split()).lower()


def main() -> int:
    parser = argparse.ArgumentParser(description='扫描件问答锚点与公式识别验收')
    parser.add_argument('--doc', help='指定文档 id，默认取库内页数最多的扫描件')
    args = parser.parse_args()

    init_db()
    doc_id = pick_scan_doc(args.doc)
    if not doc_id:
        print('库里没有扫描件（ocr_pages>0）。先跑 probe_ocr.py。')
        return 1

    client = TestClient(app)
    meta = client.get(f'/api/documents/{doc_id}').json()
    print(f'文档: {meta["title"]}')
    print(f'状态: {meta["status"]}  页数: {meta["page_count"]}  '
          f'文本页: {meta["text_pages"]}  OCR页: {meta["ocr_pages"]}  失败页: {meta["scan_pages"]}')

    failures = []
    for question in QUESTIONS:
        print(f'\n{"=" * 68}\n问: {question}')
        created = client.post('/api/tasks', json={'question': question, 'document_ids': [doc_id]})
        # 任务创建是异步的，返回 202 Accepted 属于正常路径。
        if created.status_code not in (200, 202):
            print('  创建任务失败:', created.status_code, created.text[:200])
            failures.append(f'任务创建失败 {created.status_code}')
            continue
        task = wait(client, created.json()['id'])
        if task['status'] != 'completed':
            # failed 的 reason 在事件流里，不在 result 里；不打印出来就等于没诊断。
            events = task.get('events') or []
            tail = events[-1].get('message') if events else '(无事件)'
            warnings = (task.get('result') or {}).get('warnings') or []
            print(f'  任务未完成: {task.get("status")} — {tail}')
            for item in warnings:
                print(f'    ! {item}')
            failures.append(f'任务未完成: {tail}')
            continue

        result = task['result']
        print(f'  模式: {result.get("mode")}   证据条数: {len(result.get("evidence") or [])}')
        answer = (result.get('answer') or '').strip()
        if answer:
            print(f'  回答: {answer[:220]}')

        evidence = result.get('evidence') or []
        if not evidence:
            print('  ⚠ 没有任何证据，这条问答等于没答')
            failures.append('无证据')
            continue

        for index, item in enumerate(evidence[:3], 1):
            page = item.get('page')
            text = (item.get('text') or '').strip()
            bbox = item.get('bbox')
            full = page_text(client, doc_id, page)
            # 锚点的最低要求：页码有效、bbox 四元、证据文本真能在该页找到。
            ok_page = isinstance(page, int) and 1 <= page <= meta['page_count']
            ok_bbox = isinstance(bbox, list) and len(bbox) == 4
            ok_text = bool(text) and squash(text)[:80] in squash(full.get('text'))
            mark = 'OK ' if (ok_page and ok_bbox and ok_text) else 'BAD'
            print(f'  [{mark}] 证据{index}: p{page} bbox={bbox} '
                  f'source={full.get("source")}  {text[:70]!r}')
            if not (ok_page and ok_bbox and ok_text):
                failures.append(f'证据{index} 锚点不成立（page={ok_page} bbox={ok_bbox} text={ok_text}）')

    # 公式：Transformer 的公式集中在第 3—4 页，直接看识别成了什么。
    print(f'\n{"=" * 68}\n公式区原始识别结果（第 3、4 页，含公式的段落）')
    for page_no in (3, 4):
        if page_no > meta['page_count']:
            continue
        full = page_text(client, doc_id, page_no)
        blocks = full.get('blocks') or []
        formula_like = [b for b in blocks if any(token in (b.get('text') or '')
                                                 for token in ('=', 'sqrt', 'softmax', 'Attention'))]
        print(f'\n  第 {page_no} 页（来源 {full.get("source")}，共 {len(blocks)} 块，'
              f'疑似公式/注意力段落 {len(formula_like)} 块）')
        for block in formula_like[:4]:
            snippet = (block.get('text') or '').replace('\n', ' ')[:150]
            print(f'    {snippet!r}')

    print(f'\n{"=" * 68}')
    if failures:
        print(f'不通过 {len(failures)} 项：')
        for item in failures:
            print('  -', item)
        return 1
    print('问答锚点全部成立：页码有效、bbox 四元、证据原文能在该页找到。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
