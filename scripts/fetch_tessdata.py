"""准备 OCR 语言包（跨平台版本，Windows 用 setup-ocr.ps1 也行）。

PyMuPDF 的 OCR 走的是它内置的 Tesseract 绑定，不需要单独安装 tesseract.exe，
但需要 `eng.traineddata` 这类语言数据文件。缺文件时 `ocr_available()` 只返回 False，
扫描件会被静默判成"需要 OCR"——所以这一步必须显式做，不能靠运气。

    python scripts/fetch_tessdata.py                 # 只要英文（论文扫描件够用）
    python scripts/fetch_tessdata.py --langs eng,chi_sim

默认写到 `<项目>/data/tessdata`。`RF_TESSDATA_DIR` / `TESSDATA_PREFIX` 可以改路径。
"""
import argparse
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0'
# 语言包大小下限：下载被截断时文件往往只有几 KB，不校验就会留下一个"看起来装好了"的坏文件。
MIN_BYTES = 500_000


def target_dir() -> Path:
    for name in ('RF_TESSDATA_DIR', 'TESSDATA_PREFIX'):
        raw = os.getenv(name)
        if raw:
            path = Path(raw)
            return path if path.is_absolute() else ROOT / path
    return ROOT / 'data' / 'tessdata'


def fetch(language: str, directory: Path) -> bool:
    destination = directory / f'{language}.traineddata'
    if destination.is_file() and destination.stat().st_size >= MIN_BYTES:
        print(f'{language}: 已存在（{destination.stat().st_size // 1024} KB）')
        return True
    print(f'{language}: 下载中 ...')
    temporary = destination.with_suffix('.download')
    try:
        with urllib.request.urlopen(f'{BASE}/{language}.traineddata', timeout=120) as response:
            data = response.read()
        if len(data) < MIN_BYTES:
            print(f'{language}: 下载不完整（{len(data)} 字节），放弃')
            return False
        temporary.write_bytes(data)
        temporary.replace(destination)
        print(f'{language}: 完成（{len(data) // 1024} KB）-> {destination}')
        return True
    except Exception as exc:  # noqa: BLE001 - 网络问题要给出可读原因，而不是堆栈
        print(f'{language}: 下载失败 - {exc}')
        return False
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description='下载 Tesseract 语言包供 PyMuPDF OCR 使用')
    parser.add_argument('--langs', default='eng', help='逗号分隔，如 eng,chi_sim')
    args = parser.parse_args()
    directory = target_dir()
    directory.mkdir(parents=True, exist_ok=True)
    languages = [item.strip() for item in args.langs.split(',') if item.strip()]
    failed = [language for language in languages if not fetch(language, directory)]
    if failed:
        print(f'\n未完成：{", ".join(failed)}。检查网络后重试，或手动把 traineddata 放到 {directory}')
        return 1
    print(f'\n语言包就绪：{directory}\n重启后端后 /api/health 的 ocr.available 应为 true。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
