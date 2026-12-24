"""修正历史导入的论文身份错配（ALBERT / Funnel-Transformer / Fastformer）。

## 问题

`import_corpus.py` 早期版本把手写简称直接当 title 传给 `download_pdf`，而三个
arXiv 编号写错了，于是库里出现「标题是 A、PDF 正文是 B」的文档：

| 库里显示 | 实际下载到的论文 | 正确编号 |
|---|---|---|
| ALBERT: A Lite BERT | 1801.10198 Generating Wikipedia by Summarizing Long Sequences | 1909.11942 |
| Funnel-Transformer | 2002.05202 GLU Variants Improve Transformer | 2006.03236 |
| Fastformer | 2110.07602 P-Tuning v2 | 2108.09084 |

后果不只是显示错：`library_tools` 按题名或编号任一匹配建引用边，两篇不同论文被
并成同一个节点（标作 ALBERT 的节点 5 条入边里 4 条其实指向 Wikipedia 那篇），
检索证据、图谱中心性、Future Work、对照实验全部跟着受影响。

## 做什么

1. 对库中仍带旧编号的文档，按正确编号重新下载 PDF，覆盖 `uploads/{doc_id}.pdf`；
2. 用 arXiv 官方标题重写 `title`（不再信手写简称），同步 filename / sha256 / arxiv_id，
   版本号留给解析阶段从 PDF 首页的 `arXiv:...vN` 重新读；
3. 重新解析该文档（pages / blocks / chunks / 结构）；
4. 清掉依赖旧内容的派生数据：旧任务、Future Work 复核缓存、翻译块、向量缓存文件。

只改脚本不会修复已有库，所以修复必须跑这个脚本（或重建整个库）。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/repair_corpus.py --dry-run
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/repair_corpus.py
"""
import argparse
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

import httpx  # noqa: E402
import pymupdf  # noqa: E402
from app import arxiv, documents  # noqa: E402
from app.config import UPLOADS, VERIFY  # noqa: E402
from app.db import connect, write_guard  # noqa: E402
from app.vectors import EMBED_DIR  # noqa: E402

# 旧编号 -> (正确编号, 人工简称；官方标题取不到时的兜底)
WRONG = [
    ('1801.10198', '1909.11942', 'ALBERT: A Lite BERT'),
    ('2002.05202', '2006.03236', 'Funnel-Transformer'),
    ('2110.07602', '2108.09084', 'Fastformer'),
]


def official_title(client, ident):
    """按编号取 arXiv 官方标题；取不到返回 None（调用方退回首页标题/人工简称）。"""
    try:
        entries = arxiv.fetch_entries(client, {'id_list': ident, 'max_results': 1})
    except Exception:  # noqa: BLE001
        return None
    for entry in entries:
        title = ' '.join(entry.findtext(f'{arxiv.ATOM}title', '').split())
        if title:
            return title
    return None


def pick_title(api_title, page_title, alias):
    """官方标题与首页版式标题二选一。

    实测踩到过：arXiv 元数据把 Fastformer 的标题截成 "Fastformer"，首页却是
    "Fastformer: Additive Attention Can Be All You Need"——API 标题明显更短时
    以首页为准；两者词数相当（含大小写/连字差别）时用 API 的（排版更干净）。
    """
    api_words = len((api_title or '').split())
    page_words = len((page_title or '').split())
    if api_title and api_words >= max(1, int(page_words * 0.8)):
        return api_title
    if page_title and page_words >= 3:
        return page_title
    return api_title or alias


def affected():
    """查出库里还带旧编号的文档。"""
    rows = []
    with connect() as con:
        for old_id, new_id, alias in WRONG:
            row = con.execute(
                "SELECT id, title, arxiv_id, filename, page_count, status FROM documents "
                "WHERE arxiv_id=? AND archived=0", (old_id,)).fetchone()
            if row:
                rows.append((row, old_id, new_id, alias))
    return rows


def clean_derived():
    """删掉依赖旧内容的派生数据：旧任务、复核缓存、翻译、向量缓存文件。"""
    removed = {}
    with write_guard(), connect() as con:
        for table in ('tasks', 'future_work_checks', 'translations', 'block_translations'):
            removed[table] = con.execute(f'DELETE FROM {table}').rowcount
    files = list(EMBED_DIR.glob('*.npz')) if EMBED_DIR.is_dir() else []
    for path in files:
        path.unlink(missing_ok=True)
    removed['embedding_files'] = len(files)
    return removed


def main():
    parser = argparse.ArgumentParser(description='修复历史导入的论文身份错配')
    parser.add_argument('--dry-run', action='store_true', help='只列出将修复的文档')
    args = parser.parse_args()

    rows = affected()
    if not rows:
        print('没有发现带旧编号的文档，无需修复。')
        return 0
    for row, _old_id, new_id, _alias in rows:
        print(f"待修复: {row['id']}  旧编号 {_old_id} -> {new_id}  "
              f"当前标题《{row['title']}》 {row['page_count']} 页 {row['status']}")
    if args.dry_run:
        return 0

    with httpx.Client(timeout=180, verify=VERIFY, follow_redirects=True,
                      headers={'User-Agent': 'ResearchFlow-corpus-repair/1.0'}) as client:
        for row, _old_id, new_id, alias in rows:
            doc_id = row['id']
            print(f'\n下载 {new_id} -> {doc_id}', flush=True)
            target = UPLOADS / f'{doc_id}.pdf'
            staging = target.with_suffix('.pdf.new')
            checksum = hashlib.sha256()
            length = 0
            with client.stream('GET', f'https://arxiv.org/pdf/{new_id}') as response:
                response.raise_for_status()
                with staging.open('wb') as handle:
                    for block in response.iter_bytes(64 * 1024):
                        length += len(block)
                        checksum.update(block)
                        handle.write(block)
            if length < 10_000 or staging.read_bytes()[:5] != b'%PDF-':
                staging.unlink(missing_ok=True)
                raise SystemExit(f'{new_id} 下载内容不是有效 PDF（{length} 字节）')
            staging.replace(target)
            with pymupdf.open(target) as pdf:
                page_title = documents.arxiv_page_title(pdf[0]) if len(pdf) else ''
            title = pick_title(official_title(client, new_id), page_title, alias)
            with write_guard(), connect() as con:
                con.execute(
                    "UPDATE documents SET filename=?, sha256=?, title=?, arxiv_id=?, version=NULL, "
                    "status='queued', error=NULL, processed_pages=0, text_pages=0, ocr_pages=0, "
                    "scan_pages=0 WHERE id=?",
                    (f'{new_id}.pdf', checksum.hexdigest(), title, new_id, doc_id))
            documents.parse_document(doc_id)
            with connect() as con:
                fresh = con.execute(
                    'SELECT title, arxiv_id, version, page_count, status FROM documents WHERE id=?',
                    (doc_id,)).fetchone()
            print(f"  -> {fresh['status']}, {fresh['page_count']} 页, v{fresh['version']}, "
                  f"《{fresh['title']}》", flush=True)
            if fresh['status'] not in ('ready', 'partial'):
                raise SystemExit(f'{doc_id} 解析失败：{fresh["status"]}')
            time.sleep(3)  # arXiv 要求请求间隔

    removed = clean_derived()
    print('\n已清理派生数据:', removed)
    return 0


if __name__ == '__main__':
    sys.exit(main())
