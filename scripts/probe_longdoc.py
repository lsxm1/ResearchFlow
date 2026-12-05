"""长文档压力测试：合成 N 页 PDF，跑完整解析，记录耗时与内存峰值。

为什么要合成而不是抓 `Understanding Deep Learning`：
1. 官方那份 541 页要联网下载几十 MB，评审环境不一定拿得到；
2. 更重要的是可控——页数、每页字数、是否走 OCR 都能指定，
   "541 页要多久、内存涨到多少"才有可复现的数字，而不是"跑过一次感觉还行"。

它验证的是设计里那句"逐页流式处理，不把整本载入内存"到底成不成立。

    RF_DATA_DIR=data_test .venv/Scripts/python.exe scripts/probe_longdoc.py
    RF_DATA_DIR=data_test .venv/Scripts/python.exe scripts/probe_longdoc.py --pages 200 --ocr
"""
import argparse
import hashlib
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app import documents  # noqa: E402
from app.config import UPLOADS  # noqa: E402
from app.db import connect, init_db  # noqa: E402

BODY = (
    'Long documents stress the parser in a way short papers never do. '
    'Each page carries a text layer, so extraction stays on the native path. '
    'The question is whether page-at-a-time processing actually bounds memory, '
    'or whether some cache quietly accumulates every block we have ever seen. '
    'We keep the paragraph deliberately repetitive so the fingerprint set fills up '
    'and the 4096-hash ceiling gets exercised instead of staying theoretical. '
)


def build_pdf(path: Path, pages: int, ocr: bool = False):
    """生成 pages 页 PDF。ocr=True 时每页只放一张图，强制走识别路径。"""
    doc = pymupdf.open()
    for index in range(pages):
        page = doc.new_page(width=595, height=842)
        if ocr:
            pix = pymupdf.open()
            inner = pix.new_page(width=595, height=842)
            inner.insert_text((60, 120), f'{index + 1}. Long document page', fontsize=14)
            inner.insert_textbox(pymupdf.Rect(60, 140, 535, 400), BODY * 3, fontsize=10)
            image = inner.get_pixmap(dpi=110).tobytes('png')
            pix.close()
            page.insert_image(pymupdf.Rect(0, 0, 595, 842), stream=image)
            continue
        if index % 50 == 0:
            page.insert_text((60, 90), f'{index // 50 + 1}. Section heading', fontsize=15)
            cursor = 120
        else:
            cursor = 80
        page.insert_textbox(pymupdf.Rect(60, cursor, 535, 800), BODY * 4, fontsize=10)
    doc.save(path)
    doc.close()


def rss_mb(handle) -> float:
    """从 /proc 或 Win32 取当前进程常驻内存（MB）。取不到就返回 0，不假装有数据。"""
    try:
        if Path('/proc/self/status').is_file():
            for line in Path('/proc/self/status').read_text().splitlines():
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
        else:
            import ctypes
            import ctypes.wintypes as wt

            class Counters(ctypes.Structure):
                _fields_ = [('cb', wt.DWORD), ('PageFaultCount', wt.DWORD),
                            ('PeakWorkingSetSize', ctypes.c_size_t),
                            ('WorkingSetSize', ctypes.c_size_t),
                            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                            ('PagefileUsage', ctypes.c_size_t),
                            ('PeakPagefileUsage', ctypes.c_size_t)]
            # 必须显式声明签名：64 位下 GetCurrentProcess 返回的句柄是 64 位指针，
            # 不声明 restype 会被截成 32 位 int，GetProcessMemoryInfo 直接返回 0。
            # 第一版就是这么静默失败的——采样全 0，而脚本还以为"内存没涨"。
            kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel32.GetCurrentProcess.restype = wt.HANDLE
            psapi = ctypes.WinDLL('psapi', use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(Counters), wt.DWORD]
            psapi.GetProcessMemoryInfo.restype = wt.BOOL
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                              ctypes.byref(counters), counters.cb):
                raise OSError('GetProcessMemoryInfo 失败')
            return counters.WorkingSetSize / (1024 * 1024)
    except Exception:  # noqa: BLE001 - 采样失败不影响主测
        return 0.0
    return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description='长文档解析压力测试')
    parser.add_argument('--pages', type=int, default=541, help='页数，默认 541（对齐官方长文档用例）')
    parser.add_argument('--ocr', action='store_true', help='每页只放图片，强制走 OCR')
    parser.add_argument('--keep', action='store_true',
                        help='跑完把合成文档留在库里。默认删除——它在引用图谱里是一个孤立节点，'
                             '会和真实论文一起出现在验收截图里。')
    args = parser.parse_args()

    init_db()
    workspace = ROOT / '.cache' / 'longdoc'
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / f'synth{args.pages}{"ocr" if args.ocr else ""}.pdf'
    if source.is_file() and source.stat().st_size > 0:
        print(f'复用已有合成文件：{source.name}（{source.stat().st_size // 1024} KB）')
    else:
        started = time.time()
        build_pdf(source, args.pages, ocr=args.ocr)
        print(f'合成 {args.pages} 页：{time.time() - started:.1f}s，{source.stat().st_size // 1024} KB')

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    with connect() as con:
        old = con.execute('SELECT id FROM documents WHERE sha256=?', (digest,)).fetchone()
        if old:
            con.execute('DELETE FROM documents WHERE id=?', (old['id'],))
    target = UPLOADS / f'{uuid.uuid4().hex}.pdf'
    shutil.copy2(source, target)

    # 基线必须在 register_pdf 之前采：register_pdf 会立刻把解析任务丢进线程池，
    # 之后再采就已经把开头的解析开销算进"起始内存"里了，增长量会被低估。
    baseline = rss_mb(None)
    peak = [baseline]

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], rss_mb(None))
            time.sleep(.25)

    stop = threading.Event()
    watcher = threading.Thread(target=sample, daemon=True)
    watcher.start()

    row, _ = documents.register_pdf(target, source.name, digest)
    doc_id = row['id']
    started = time.time()
    # 走真实路径：register_pdf 已经把解析任务提交给 PDF_POOL，这里等它跑完即可。
    # 直接再调一次 parse_document 会和线程池里的那次争抢同一份文档（实测撞 UNIQUE）。
    documents.PDF_POOL.shutdown(wait=True)
    elapsed = time.time() - started
    stop.set()
    watcher.join(timeout=2)

    with connect() as con:
        doc = con.execute('SELECT * FROM documents WHERE id=?', (doc_id,)).fetchone()
        blocks = con.execute('SELECT count(*) c FROM blocks WHERE document_id=?', (doc_id,)).fetchone()['c']
        chunks = con.execute('SELECT count(*) c FROM chunks WHERE document_id=?', (doc_id,)).fetchone()['c']
        headings = con.execute("SELECT count(*) c FROM blocks WHERE document_id=? AND kind='heading'",
                               (doc_id,)).fetchone()['c']

    print(f'\n状态: {doc["status"]}   页数: {doc["page_count"]}   耗时: {elapsed:.1f}s'
          f'（{elapsed / max(doc["page_count"], 1):.2f}s/页）')
    print(f'内存: 起始 {baseline:.0f} MB  峰值 {peak[0]:.0f} MB  增长 {peak[0] - baseline:.0f} MB')
    print(f'产物: blocks {blocks}  chunks {chunks}  headings {headings}')
    print(f'识别: text_pages {doc["text_pages"]}  ocr_pages {doc["ocr_pages"]}  scan_pages {doc["scan_pages"]}')
    if not args.keep:
        # 合成文档留在库里会把引用图谱变成一堆孤立节点，验收截图里分不清
        # 哪篇是真实文献。要保留就显式加 --keep。
        with connect() as con:
            con.execute('DELETE FROM documents WHERE id=?', (doc_id,))
        print('已从库中移除该合成文档（要保留请加 --keep）')
    if peak[0] - baseline > 800:
        print('\n注意：单篇解析增长超过 800 MB，说明"逐页处理"没有真正限住内存。')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
