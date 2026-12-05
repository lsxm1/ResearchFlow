import json
import sqlite3
import threading
from contextlib import contextmanager

from .config import DB

TRANSLATION_SCHEMA = '''CREATE TABLE IF NOT EXISTS translations (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, language TEXT NOT NULL, source_hash TEXT NOT NULL, text TEXT NOT NULL,
    PRIMARY KEY(document_id, page, language)
)'''

# 块级译文：中英对照阅读要按块对齐，所以译文也必须按块存。
# source_hash 记的是翻译时原文的指纹——文献换了版本（v1→v7）后原文会变，
# 旧译文不能继续冒充新版本的译文，按 hash 判定为 stale 重新翻译。
BLOCK_TRANSLATION_SCHEMA = '''CREATE TABLE IF NOT EXISTS block_translations (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    block_id TEXT NOT NULL, language TEXT NOT NULL,
    source_hash TEXT NOT NULL, text TEXT NOT NULL,
    warning TEXT, model TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY(document_id, block_id, language)
)'''


# 模型复核结论落库：同一个问题不该在两次刷新之间给出不同答案。
# 这不是为了"藏抖动"，而是把"复核"变成一次可追溯的判断记录 —— 什么时候、用哪个模型、
# 选了哪一句、理由是什么，都在表里，可查可推翻。
FUTURE_WORK_CHECK_SCHEMA = '''CREATE TABLE IF NOT EXISTS future_work_checks (
    cache_key TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    idea TEXT NOT NULL,
    picked TEXT,
    picked_page INTEGER,
    reason TEXT,
    model TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
)'''


# 解析线程（PDF_POOL）与请求线程会同时写同一个 SQLite 文件。WAL 允许一个写者和多个
# 读者，但两个写者撞车时会抛 "attempt to write a readonly database"（Windows 上尤其
# 容易出现，因为 -shm 是独占的）。实测在测试套件里偶发把一篇刚上传的文献判成 failed。
# 这里给"成批写入"一条专用锁：粒度只覆盖解析写库，不拖慢普通读写。
_WRITE_LOCK = threading.Lock()


@contextmanager
def write_guard():
    with _WRITE_LOCK:
        yield


@contextmanager
def connect():
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db():
    with connect() as con:
        con.execute('PRAGMA journal_mode=WAL')
        con.executescript('''
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL,
            title TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
            page_count INTEGER NOT NULL DEFAULT 0, processed_pages INTEGER NOT NULL DEFAULT 0,
            text_pages INTEGER NOT NULL DEFAULT 0, ocr_pages INTEGER NOT NULL DEFAULT 0, arxiv_id TEXT, version INTEGER,
            signature TEXT NOT NULL DEFAULT '[]', error TEXT,
            archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0,1)),
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        CREATE TABLE IF NOT EXISTS pages (
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, text TEXT NOT NULL, width REAL NOT NULL, height REAL NOT NULL,
            source TEXT NOT NULL DEFAULT 'native',
            PRIMARY KEY(document_id, page)
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, text TEXT NOT NULL, bbox TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
        -- 结构层：每页拆分出的有类型块（标题/正文/公式/表格/参考文献等）。
        -- 见 docs/契约.md。kind=title 时 level 为 0，标题树靠 path 表达层级。
        CREATE TABLE IF NOT EXISTS blocks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, seq INTEGER NOT NULL,
            kind TEXT NOT NULL, text TEXT, html TEXT, latex TEXT,
            level INTEGER, section TEXT, path TEXT NOT NULL DEFAULT '[]',
            column_no INTEGER NOT NULL DEFAULT -1,
            bbox TEXT NOT NULL, font_size REAL NOT NULL DEFAULT 0,
            is_bold INTEGER NOT NULL DEFAULT 0,
            ref_markers TEXT NOT NULL DEFAULT '[]', ref_target INTEGER,
            ocr INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS blocks_document_page ON blocks(document_id, page, seq);
        CREATE INDEX IF NOT EXISTS blocks_section ON blocks(document_id, section);
        CREATE TABLE IF NOT EXISTS table_anchors (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page INTEGER NOT NULL, bbox TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY, question TEXT NOT NULL, document_ids TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued', events TEXT NOT NULL DEFAULT '[]',
            result TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        );
        CREATE TABLE IF NOT EXISTS tracked_topics (
            id TEXT PRIMARY KEY, query TEXT NOT NULL UNIQUE, interval_minutes INTEGER NOT NULL,
            next_at REAL NOT NULL, updated_at REAL, results TEXT NOT NULL DEFAULT '[]', error TEXT
        );
        CREATE TABLE IF NOT EXISTS topic_feedback (
            topic_id TEXT NOT NULL REFERENCES tracked_topics(id) ON DELETE CASCADE,
            paper_id TEXT NOT NULL, rating INTEGER NOT NULL,
            PRIMARY KEY(topic_id, paper_id)
        );
        ''')
        con.execute('BEGIN IMMEDIATE')
        columns = {column['name'] for column in con.execute('PRAGMA table_info(documents)')}
        if 'archived' not in columns:
            con.execute('ALTER TABLE documents ADD COLUMN archived INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0,1))')
        columns = {column['name'] for column in con.execute('PRAGMA table_info(pages)')}
        if 'source' not in columns:
            con.execute("ALTER TABLE pages ADD COLUMN source TEXT NOT NULL DEFAULT 'native'")
        # 扫描页数：与 ocr_pages（识别成功的页）分开记，才能说清"3 页扫描、2 页识别成功"。
        columns = {column['name'] for column in con.execute('PRAGMA table_info(documents)')}
        if 'scan_pages' not in columns:
            con.execute('ALTER TABLE documents ADD COLUMN scan_pages INTEGER NOT NULL DEFAULT 0')
        # 旧库的 chunks 没有结构关联列。旧数据留空即可，检索按无结构路径降级。
        columns = {column['name'] for column in con.execute('PRAGMA table_info(chunks)')}
        if 'block_id' not in columns:
            con.execute('ALTER TABLE chunks ADD COLUMN block_id TEXT')
            con.execute('ALTER TABLE chunks ADD COLUMN section TEXT')
            con.execute('ALTER TABLE chunks ADD COLUMN kind TEXT')
        columns = {column['name'] for column in con.execute('PRAGMA table_info(translations)')}
        if columns and 'language' not in columns:
            con.execute('ALTER TABLE translations RENAME TO translations_legacy')
            con.execute(TRANSLATION_SCHEMA)
            con.execute("INSERT INTO translations SELECT document_id,page,'Chinese',source_hash,text FROM translations_legacy")
            con.execute('DROP TABLE translations_legacy')
        else:
            con.execute(TRANSLATION_SCHEMA)
        con.execute(BLOCK_TRANSLATION_SCHEMA)
        con.execute(FUTURE_WORK_CHECK_SCHEMA)


def document(row):
    if row is None:
        return None
    data = dict(row)
    data.pop('signature', None)
    data.pop('sha256', None)
    data['archived'] = bool(data['archived'])
    data['file_url'] = f"/api/documents/{data['id']}/file"
    return data


def task(row):
    data = dict(row)
    for key in ('document_ids', 'events', 'result'):
        data[key] = json.loads(data[key]) if data[key] else None
    return data
