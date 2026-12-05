"""扫描件端到端探测：上传 → OCR 解析 → 结构重建 → 逐页/逐块质量报告。

用法（默认库 data_test）：
    RF_DATA_DIR=data_test .venv/Scripts/python.exe scripts/probe_ocr.py [pdf路径]

它回答四个问题，缺一个就说明 OCR 这条路没跑通：
  1. 状态是不是 partial/ready（而不是 needs_ocr）
  2. 每页 source 是 native / ocr / scan，各有几页
  3. 识别出来的文本够不够撑结构（标题树有没有出来）
  4. 块级 ocr 标记是否落库（锚点要能追溯到"这段来自识别"）
"""
import hashlib
import shutil
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app import documents  # noqa: E402
from app.config import UPLOADS  # noqa: E402
from app.db import connect, init_db  # noqa: E402

init_db()  # 迁移必须在这里跑一次：脚本不走 main.py 的启动钩子

source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'pdf' / '1706.03762v1_img.pdf'
digest = hashlib.sha256(source.read_bytes()).hexdigest()

with connect() as con:
    previous = con.execute('SELECT id FROM documents WHERE sha256=?', (digest,)).fetchone()
    if previous:
        con.execute('DELETE FROM documents WHERE id=?', (previous['id'],))

target = UPLOADS / f'{uuid.uuid4().hex}.pdf'
shutil.copy2(source, target)
started = time.time()
row, duplicate = documents.register_pdf(target, source.name, digest)
documents.PDF_POOL.shutdown(wait=True)
elapsed = time.time() - started

with connect() as con:
    doc = con.execute('SELECT * FROM documents WHERE id=?', (row['id'],)).fetchone()
    pages = con.execute('SELECT page,source,length(text) AS chars FROM pages WHERE document_id=? ORDER BY page',
                        (doc['id'],)).fetchall()
    blocks = con.execute('SELECT kind,count(*) AS n FROM blocks WHERE document_id=? GROUP BY kind', (doc['id'],)).fetchall()
    kinds = {b['kind']: b['n'] for b in blocks}
    titles = con.execute("SELECT count(*) AS n FROM blocks WHERE document_id=? AND kind='title'", (doc['id'],)).fetchall()
    ocr_blocks = con.execute('SELECT count(*) AS n FROM blocks WHERE document_id=? AND ocr=1', (doc['id'],)).fetchone()
    refs = con.execute("SELECT count(*) AS n FROM blocks WHERE document_id=? AND kind='reference'", (doc['id'],)).fetchone()

print(f'文档: {doc["id"]}  {doc["filename"]}')
print(f'状态: {doc["status"]}  页数: {doc["page_count"]}  耗时: {elapsed:.1f}s')
print(f'计数: text_pages={doc["text_pages"]} ocr_pages={doc["ocr_pages"]} scan_pages={doc["scan_pages"]}')
print(f'标题: {doc["title"]!r}  arXiv: {doc["arxiv_id"]} v{doc["version"]}')
print(f'块类型: {kinds}')
print(f'标题块: {titles[0]["n"]}  OCR 块: {ocr_blocks["n"]}  参考文献块: {refs["n"]}')
print('逐页:')
for p in pages:
    print(f'  第{p["page"]:>2}页  {p["source"]:<7} {p["chars"]:>6} 字符')

outline = con_rows = None
with connect() as con:
    outline = con.execute(
        "SELECT page,level,section,substr(text,1,70) AS text FROM blocks "
        "WHERE document_id=? AND kind IN ('title','heading') ORDER BY page,seq", (doc['id'],)).fetchall()
print('\n标题树:')
for row in outline[:28]:
    indent = '  ' * int(row['level'] or 0)
    print(f'  p{row["page"]:<2} L{row["level"]} {indent}{row["text"]}')
