"""表格结构块与行级锚点的回归测试。

两条线上已复现的错法：
1. 同一张 Table 3 被拆成 4 个内容相同的 table 块（整表 html 复制给每个重叠文本块，
   坐标各留各的），检索到含 params=65 的块，高亮却落在 big 那行；
2. 表格块只有一个整表 bbox，点 65M 与 213M 的引用高亮同一整张表，分不清哪一行。
"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))
os.environ['RF_MODEL_MODE'] = 'disabled'

import pymupdf  # noqa: E402
from app import db, documents, structure  # noqa: E402

HTML = (
    '<table><thead><tr><th></th><th>PPL BLEU params (dev) (dev) ×106</th></tr></thead>'
    '<tbody>'
    '<tr><td>base</td><td>4.92 25.8 65</td></tr>'
    '<tr><td>big</td><td>4.33 26.4 213</td></tr>'
    '</tbody></table>'
)
TABLE_BBOX = [60.0, 80.0, 300.0, 140.0]
ROW_BBOXES = [[60.0, 100.0, 300.0, 120.0], [60.0, 120.0, 300.0, 140.0]]


def table_fixture():
    return {
        'bbox': TABLE_BBOX,
        'rows': [['', 'PPL BLEU params (dev) (dev) ×106'], ['base', '4.92 25.8 65'], ['big', '4.33 26.4 213']],
        'html': HTML,
        'row_bboxes': ROW_BBOXES,
    }


class TableBlockTest(unittest.TestCase):
    def test_overlapping_blocks_become_one_table_block_with_table_bbox(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((70, 100), 'base 4.92 25.8 65', fontsize=8)
            page.insert_text((70, 130), 'big 4.33 26.4 213', fontsize=8)
            with patch.object(structure, 'extract_tables', return_value=[table_fixture()]):
                blocks, _ = structure.build_blocks(page, 0, 8.0)
        tables = [block for block in blocks if block['kind'] == 'table']
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]['bbox'], TABLE_BBOX)
        self.assertEqual(tables[0]['row_bboxes'], ROW_BBOXES)
        # seq 连续编号，不留空洞
        self.assertEqual([block['seq'] for block in blocks], list(range(1, len(blocks) + 1)))

    def test_two_tables_on_one_page_each_get_one_block(self):
        second = {'bbox': [60.0, 200.0, 300.0, 240.0], 'rows': [['', 'x'], ['a', '1']],
                  'html': '<table><thead><tr><th></th><th>x</th></tr></thead>'
                          '<tbody><tr><td>a</td><td>1</td></tr></tbody></table>',
                  'row_bboxes': [[60.0, 220.0, 300.0, 240.0]]}
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((70, 100), 'base 4.92 25.8 65', fontsize=8)
            page.insert_text((70, 130), 'big 4.33 26.4 213', fontsize=8)
            page.insert_text((70, 220), 'a 1', fontsize=8)
            with patch.object(structure, 'extract_tables', return_value=[table_fixture(), second]):
                blocks, _ = structure.build_blocks(page, 0, 8.0)
        tables = [block for block in blocks if block['kind'] == 'table']
        self.assertEqual([block['bbox'] for block in tables], [TABLE_BBOX, second['bbox']])

    def test_table_chunks_anchor_to_rows(self):
        db.init_db()
        doc_id = 'tbl-doc'
        with db.connect() as con:
            con.execute("INSERT OR REPLACE INTO documents(id,filename,sha256,title,status) "
                        "VALUES (?,?,?,?,?)", (doc_id, 'tbl.pdf', 'sha-tbl', 'Table Test', 'ready'))
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.save(documents.UPLOADS / f'{doc_id}.pdf')
        block = {
            'page': 1, 'seq': 1, 'kind': 'table',
            'text': 'base | PPL=4.92 BLEU=25.8 params=65\nbig | PPL=4.33 BLEU=26.4 params=213',
            'html': HTML, 'bbox': TABLE_BBOX, 'row_bboxes': ROW_BBOXES,
            'section': None, 'column': 0, 'ocr': False,
        }
        with patch.object(structure, 'build_document_blocks', return_value=([block], 10.0)):
            self.assertEqual(documents.build_structure(doc_id), 1)
        with db.connect() as con:
            rows = con.execute('SELECT id, bbox, text FROM chunks WHERE document_id=? ORDER BY id',
                               (doc_id,)).fetchall()
        self.assertEqual([row['id'] for row in rows], ['tbl-doc:1:1#r0', 'tbl-doc:1:1#r1'])
        self.assertEqual(json.loads(rows[0]['bbox']), ROW_BBOXES[0])
        self.assertEqual(json.loads(rows[1]['bbox']), ROW_BBOXES[1])
        self.assertIn('params=65', rows[0]['text'])
        self.assertIn('params=213', rows[1]['text'])


if __name__ == '__main__':
    unittest.main()
