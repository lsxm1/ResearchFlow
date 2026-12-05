"""清理孤儿 PDF 与旧测试目录。

孤儿是怎么堆起来的：
1. 删除文献时，Windows 上文件若正被 MuPDF 打开，`unlink` 抛 PermissionError，
   代码只记一条 warning 就把文件留下了；
2. 测试的 setUp 只清数据库表，从不碰 uploads，于是每跑一轮测试就多几个 PDF。

实测某个验收库：库里 5 篇，uploads 里 720 个文件，527 MB 全是孤儿。
它不影响功能，但会把镜像和备份撑爆，也会让人误以为"库里有几百篇"。

默认 dry-run，只报告不删。确认后加 --apply。

用法：
  ./.venv/Scripts/python.exe scripts/cleanup_orphans.py                 # 看现在的 data/
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/cleanup_orphans.py
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/cleanup_orphans.py --apply
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app.config import DATA, UPLOADS  # noqa: E402
from app.db import connect, init_db  # noqa: E402


def human(size):
    return f'{size / 1024 / 1024:.1f} MB'


def scan_orphans():
    init_db()
    with connect() as con:
        ids = {row['id'] for row in con.execute('SELECT id FROM documents')}
    files = list(UPLOADS.glob('*.pdf'))
    referenced = [item for item in files if item.stem in ids]
    orphans = [item for item in files if item.stem not in ids]
    return ids, referenced, orphans


def scan_stale_test_dirs(max_age_hours=6):
    """测试临时目录只增不减。超过 max_age_hours 的基本不会再有进程在用。"""
    base = ROOT / '.cache' / 'tests'
    if not base.exists():
        return []
    cutoff = time.time() - max_age_hours * 3600
    return [item for item in base.iterdir()
            if item.is_dir() and item.stat().st_mtime < cutoff]


def main():
    parser = argparse.ArgumentParser(description='清理孤儿 PDF 与旧测试目录')
    parser.add_argument('--apply', action='store_true', help='真的删除（默认只报告）')
    parser.add_argument('--age', type=int, default=6, help='测试目录保留小时数，默认 6')
    args = parser.parse_args()

    ids, referenced, orphans = scan_orphans()
    orphan_size = sum(item.stat().st_size for item in orphans)
    keep_size = sum(item.stat().st_size for item in referenced)

    print(f'数据目录: {DATA}')
    print(f'  库里文献      {len(ids)} 篇')
    print(f'  被引用 PDF    {len(referenced)} 个，{human(keep_size)}')
    print(f'  孤儿 PDF      {len(orphans)} 个，{human(orphan_size)}')

    stale = scan_stale_test_dirs(args.age)
    stale_size = 0
    for item in stale:
        stale_size += sum(f.stat().st_size for f in item.rglob('*') if f.is_file())
    print(f'  旧测试目录    {len(stale)} 个，{human(stale_size)}（>{args.age} 小时未动）')

    if not orphans and not stale:
        print('\n没有需要清理的东西。')
        return 0

    print(f'\n合计可回收 {human(orphan_size + stale_size)}。')
    if not args.apply:
        print('这是 dry-run，什么都没有删。确认无误后加 --apply。')
        if orphans:
            print('前 5 个孤儿示例：')
            for item in orphans[:5]:
                print(f'  {item.name}  {human(item.stat().st_size)}')
        return 0

    removed = 0
    for item in orphans:
        try:
            item.unlink()
            removed += 1
        except PermissionError:
            print(f'  跳过（文件被占用）: {item.name}')
    for item in stale:
        shutil.rmtree(item, ignore_errors=True)
    print(f'\n已删除 {removed} 个孤儿 PDF、{len(stale)} 个旧测试目录。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
