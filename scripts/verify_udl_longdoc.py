"""真实 541 页教材（Understanding Deep Learning, v5.0.3）端到端验证。

官方 3.2 用例指定的是真实长文档，而不是合成件。这个脚本把原件导入 data_test，
完整走解析链路，记录：
  - 总页数 / 文本页 / OCR 页 / 扫描页 / 耗时 / 进程内存峰值
  - 标题树（章级标题抽样）
  - 跨章节检索（关键词 → 命中页）
  - 指定页面问答（模型答 + 证据锚点；--with-model 才调用模型）
  - 原文证据跳转接口能否取到该页

跑法（先备好 pdf/UnderstandingDeepLearning_02_09_26_C.pdf）：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/verify_udl_longdoc.py
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/verify_udl_longdoc.py --with-model
"""
import argparse
import hashlib
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app import documents, retrieval  # noqa: E402
from app.config import UPLOADS  # noqa: E402
from app.db import connect, init_db  # noqa: E402

SRC = ROOT / 'pdf' / 'UnderstandingDeepLearning_02_09_26_C.pdf'
FILENAME = SRC.name

# 教科书里的固定主题（用于核对检索与问答，不依赖答案猜测）。
PROBES = [
    ('shallow network', 'shallow neural network'),
    ('backpropagation', 'backpropagation'),
    ('dropout', 'dropout'),
    ('batch normalization', 'batch normalization'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-model', action='store_true', help='用模型跑指定的页级问答')
    ap.add_argument('--timeout', type=int, default=900)
    args = ap.parse_args()

    if not SRC.is_file():
        raise SystemExit(f'缺少 {SRC}；先从 udlbook release 下载同名 PDF 放到 pdf/ 下')

    init_db()
    checksum = hashlib.sha256(SRC.read_bytes()).hexdigest()
    out = UPLOADS / FILENAME
    if not out.exists():
        out.write_bytes(SRC.read_bytes())

    with connect() as con:
        row = con.execute('SELECT id,status,page_count FROM documents WHERE sha256=?', (checksum,)).fetchone()
        if row is not None:
            has_blocks = con.execute('SELECT count(*) FROM blocks WHERE document_id=?', (row['id'],)).fetchone()[0]
    tracemalloc.start()
    if row is None:
        # register_pdf 返回 (row, duplicate) 元组 —— 不是 row 本身。
        # 第三轮复审：空数据目录首次运行时把元组当 id 绑定，报 sqlite3.ProgrammingError。
        registered, _duplicate = documents.register_pdf(out, FILENAME, checksum,
                                                         title='Understanding Deep Learning')
        doc_id = registered['id']
        print(f'注册 {doc_id}，开始后台解析…')
    else:
        doc_id = row['id']
        print(f'已存在 {doc_id} status={row["status"]} page_count={row["page_count"]} blocks={has_blocks}')
        if has_blocks == 0:
            # 解析完成但结构重建没跑完/被中断（build_structure 异常时只记日志）：
            # 补跑一次，保证标题树与证据锚点可用。
            print('结构块为空，补跑 build_structure()…')
            t_b = time.time()
            n = documents.build_structure(doc_id)
            print(f'  重建完成：{n} 块，{time.time() - t_b:.1f}s')

    t0 = time.time()
    while True:
        with connect() as con:
            row = dict(con.execute(
                'SELECT id,status,page_count,processed_pages,text_pages,ocr_pages,scan_pages,error '
                'FROM documents WHERE id=?', (doc_id,)).fetchone())
        if row['status'] in ('ready', 'partial', 'failed'):
            break
        if time.time() - t0 > args.timeout:
            raise SystemExit('解析超时')
        time.sleep(1)
    elapsed = time.time() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f'\n=== 解析结果（本次等待 {elapsed:.1f}s）===')
    for k in ('id', 'status', 'page_count', 'processed_pages', 'text_pages', 'ocr_pages', 'scan_pages', 'error'):
        print(f'  {k}: {row.get(k)}')
    print(f'  python 分配峰值: {peak / 1e6:.1f} MB')

    with connect() as con:
        n_blocks = con.execute('SELECT count(*) FROM blocks WHERE document_id=?', (doc_id,)).fetchone()[0]
        n_chunks = con.execute('SELECT count(*) FROM chunks WHERE document_id=?', (doc_id,)).fetchone()[0]
        heads = con.execute(
            "SELECT page,text FROM blocks WHERE document_id=? AND kind='heading' ORDER BY page,seq LIMIT 12",
            (doc_id,)).fetchall()
        last = con.execute('SELECT max(page) FROM blocks WHERE document_id=?', (doc_id,)).fetchone()[0]
    if not n_blocks:
        # 首次解析时结构重建在解析线程里异步进行（表格/公式重的长文档可能要数分钟），
        # 这里等它落库再报标题树；等不到就如实标注。
        t_s = time.time()
        while time.time() - t_s < 600:
            with connect() as con:
                n_blocks = con.execute('SELECT count(*) FROM blocks WHERE document_id=?', (doc_id,)).fetchone()[0]
            if n_blocks:
                break
            time.sleep(5)
        if n_blocks:
            with connect() as con:
                n_chunks = con.execute('SELECT count(*) FROM chunks WHERE document_id=?', (doc_id,)).fetchone()[0]
                heads = con.execute(
                    "SELECT page,text FROM blocks WHERE document_id=? AND kind='heading' ORDER BY page,seq LIMIT 12",
                    (doc_id,)).fetchall()
                last = con.execute('SELECT max(page) FROM blocks WHERE document_id=?', (doc_id,)).fetchone()[0]
    print(f'  blocks {n_blocks} / chunks {n_chunks} / 最大页索引 {last}')
    print('  标题树抽样：', [(h['page'], (h['text'] or '')[:34]) for h in heads[:8]])

    print('\n=== 跨章节检索（BM25 单路即可命中）===')
    for label, kw in PROBES:
        hits = retrieval.retrieve(kw, [doc_id], limit=3)
        pages = sorted({h['page'] for h in hits})
        print(f'  {label:22s} → {len(hits)} 条，命中页 {pages[:5]}')

    print('\n=== 指定页读取 ===')
    for p in (1, 60, 300, 541):
        with connect() as con:
            txt = con.execute(
                "SELECT text FROM blocks WHERE document_id=? AND page=? AND kind='paragraph' ORDER BY seq LIMIT 1",
                (doc_id, p)).fetchone()
        print(f'  p{p}: {(txt["text"][:80] if txt else "（无段落块）")!r}')

    if args.with_model:
        from app.main import app
        from fastapi.testclient import TestClient
        client = TestClient(app)
        q = 'What is the main idea of batch normalization in this book?'
        r = client.post('/api/tasks', json={'question': q, 'document_ids': [doc_id]})
        tid = r.json()['id']
        deadline = time.time() + 180
        task = {}
        while time.time() < deadline:
            task = client.get(f'/api/tasks/{tid}').json()
            if task['status'] in ('completed', 'failed'):
                break
            time.sleep(1)
        res = task.get('result') or {}
        claims = res.get('claims') or []
        print('\n=== 页级问答（模型）===')
        print('  status', task['status'], 'claims', len(claims), 'evidence', len(res.get('evidence') or []))
        for c in claims[:2]:
            print('  -', (c.get('text') or '')[:160])
            for s in (c.get('sources') or [])[:2]:
                print('    来源:', s.get('source_id'))
    print('\n完成。')


if __name__ == '__main__':
    main()
