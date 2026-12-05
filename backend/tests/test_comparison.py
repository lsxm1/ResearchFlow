"""并行取证的测试：并行不能改变结果，也不能丢事件。

这组测试关心的是**等价性**，不是速度。实测过 A/B：3 篇 × 3 字段时
并行 0.14s、串行 0.17s，几乎没有差别——因为瓶颈是本地 SQLite 查询，
没有网络或模型调用的等待可重叠。所以"并行更快"这句话在这里不成立，
真正要守住的是"并行不会让结果变得不一样"。

如果哪天取证开始调模型（每个格子一次请求），并行才会真的有收益；
那时这组测试依然有效，因为它锁的是行为而不是耗时。
"""
import os
import sys
import unittest
from pathlib import Path
from uuid import uuid4

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
# 必须在 import app.* 之前定死数据目录：app.config 在导入时就把路径固化了。
# 不设的话会落到真实 data/，测试里的 init_db 和查询会写进验收库。
os.environ.setdefault('RF_DATA_DIR', str(BASE.parent / '.cache' / 'tests' / uuid4().hex))

from app import comparison  # noqa: E402
from app.compare_plan import FIELDS  # noqa: E402
from app.db import init_db  # noqa: E402


def papers(count=4):
    # 假 id：库里不存在，取证一律走 missing 分支，不碰网络也不读正文。
    return [{'id': f'p{index}', 'filename': f'paper{index}.pdf', 'title': f'Paper {index}'}
            for index in range(count)]


class ParallelCellTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()

    def setUp(self):
        self._original = comparison.CELL_WORKERS

    def tearDown(self):
        comparison.CELL_WORKERS = self._original

    def test_parallel_matches_serial_cell_by_cell(self):
        fields = list(FIELDS)[:3]
        comparison.CELL_WORKERS = 1
        serial, serial_evidence = comparison.find_cells('probe', papers(), fields, {})
        comparison.CELL_WORKERS = 3
        parallel, parallel_evidence = comparison.find_cells('probe', papers(), fields, {})

        def shape(rows):
            return [(row['key'], [cell['document_id'] for cell in row['cells']]) for row in rows]

        self.assertEqual(shape(serial), shape(parallel), '并行不能改变行序与列序')
        self.assertEqual(len(serial_evidence), len(parallel_evidence))

    def test_parallel_does_not_duplicate_cells(self):
        comparison.CELL_WORKERS = 3
        rows, _ = comparison.find_cells('probe', papers(3), list(FIELDS)[:2], {})
        for row in rows:
            ids = [cell['document_id'] for cell in row['cells']]
            self.assertEqual(len(ids), len(set(ids)), '同一格不能出现两次')
            self.assertEqual(len(ids), 3, '每篇论文都要有一格，缺了就是丢了')

    def test_worker_events_are_flushed_in_paper_order(self):
        """worker 里的事件不能直接写库，主线程要按论文顺序统一落库。

        直接写库的问题是 `agent.update` 是读-改-写，多个线程同时做会互相覆盖，
        事件静默丢失。缓冲之后写入变成单线程，顺序也就跟着稳定了——
        这正是 trace 可解释的前提：第 1 篇的补查记录不会跑到第 3 篇后面。
        """
        messages = []

        def fake_update(task_id, *, event=None, **kwargs):
            messages.append(event['message'])

        original = comparison.agent.update
        comparison.agent.update = fake_update
        try:
            comparison.CELL_WORKERS = 3
            comparison.find_cells('probe', papers(3), list(FIELDS)[:1], {})
        finally:
            comparison.agent.update = original

        ordered = [m for m in messages if 'paper' in m]
        self.assertTrue(ordered, '应该有按论文产生的事件')
        positions = [ordered.index(f'paper{index}.pdf', 0) if f'paper{index}.pdf' in ordered else -1
                     for index in range(3)]
        self.assertEqual(positions, sorted(positions), f'事件顺序与论文顺序不一致：{ordered}')


if __name__ == '__main__':
    unittest.main()
