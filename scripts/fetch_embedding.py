"""下载语义 embedding 模型（bge-small-en-v1.5，ONNX qint8）并校验 sha256。

用法：
    ./.venv/Scripts/python.exe -m pip install -r requirements-embedding.txt
    ./.venv/Scripts/python.exe scripts/fetch_embedding.py
    ./.venv/Scripts/python.exe scripts/fetch_embedding.py --dir data_test/models/bge-small-en-v1.5

下载两个文件（共约 34.7MB）：
    onnx/model_quantized.onnx -> model.onnx
    tokenizer.json
镜像默认 hf-mirror.com（huggingface.co 在部分网络不可达）；--mirror 可改。
已存在且哈希对的文件跳过（幂等）。下载后 /api/health 的 embedding.available 变 true，
检索自动切语义向量；没有模型时自动用 LSA 回退。
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Xenova/bge-small-en-v1.5'
FILES = {
    'model.onnx': ('onnx/model_quantized.onnx',
                   '6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4'),
    'tokenizer.json': ('tokenizer.json',
                       'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    print(f'下载 {url}')
    temp = target.with_suffix(target.suffix + '.part')
    request = urllib.request.Request(url, headers={'User-Agent': 'researchflow-fetch'})
    with urllib.request.urlopen(request, timeout=180) as response, temp.open('wb') as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    temp.replace(target)


def main() -> int:
    parser = argparse.ArgumentParser(description='下载 bge-small-en-v1.5 ONNX 模型')
    parser.add_argument('--mirror', default='https://hf-mirror.com')
    parser.add_argument('--dir', default=str(ROOT / 'data' / 'models' / 'bge-small-en-v1.5'))
    args = parser.parse_args()
    folder = Path(args.dir)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (remote, expected) in FILES.items():
        target = folder / name
        if target.is_file() and sha256(target) == expected:
            print(f'已存在且校验通过：{target}')
            continue
        url = f'{args.mirror.rstrip("/")}/{REPO}/resolve/main/{remote}'
        download(url, target)
        actual = sha256(target)
        if actual != expected:
            target.unlink(missing_ok=True)
            print(f'校验失败：{name} 期望 {expected[:12]}… 实得 {actual[:12]}…（已删除）')
            return 1
        print(f'校验通过：{target}  {actual[:12]}…')
    print('完成。重启后端后 /api/health 的 embedding.available 应为 true。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
