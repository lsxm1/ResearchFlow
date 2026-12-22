"""构建可部署目录 `deploy/`。

为什么不在项目根目录直接发布：根目录挂着 .venv（152M）、.cache（1.2G）、
data_test（546M）和 git 历史，上传工具不一定全排除，一次上传几个 G。

这个脚本只拷运行必需的东西，并且可以重复执行（每次覆盖），避免手工拷贝漏文件。

用法：
  ./.venv/Scripts/python.exe scripts/prepare_deploy.py
  ./.venv/Scripts/python.exe scripts/prepare_deploy.py --source data_test --with-env
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

TARGET = ROOT / 'deploy'


def copy_backend():
    dest = TARGET / 'backend'
    if dest.exists():
        shutil.rmtree(dest)
    src = ROOT / 'backend'
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', 'tests', '.pytest_cache'))
    return dest


def copy_frontend():
    """前端必须有构建产物：云端只跑后端，不会再执行 npm build。

    目标目录**不能叫 dist**：发布沙箱会把它当构建产物剔除，上传后目录不存在，
    表现是 API 正常但首页 404（实测撞过）。所以这里落到 `static/`，
    后端按 frontend/dist → static → frontend/web 的顺序找入口。
    """
    src = ROOT / 'frontend' / 'dist'
    if not (src / 'index.html').is_file():
        raise SystemExit('frontend/dist 不存在，先跑 npm run build')
    dest = TARGET / 'static'
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    return dest


def copy_data(source: str):
    """只带库里真正引用的 PDF。

    直接拷整个 uploads 会把几百个孤儿文件（删文献时没删掉的）一起带上，
    实测某个库 720 个文件里只有 5 个是活的，其余 527MB 全是垃圾。
    """
    import os
    os.environ['RF_DATA_DIR'] = str(ROOT / source)
    from app.config import DB, UPLOADS
    from app.db import connect

    dest = TARGET / 'data'
    if dest.exists():
        shutil.rmtree(dest)
    (dest / 'uploads').mkdir(parents=True)

    with connect() as con:
        ids = [row['id'] for row in con.execute('SELECT id FROM documents')]
    copied = 0
    for doc_id in ids:
        src = UPLOADS / f'{doc_id}.pdf'
        if src.is_file():
            shutil.copy2(src, dest / 'uploads' / src.name)
            copied += 1
    shutil.copy2(DB, dest / DB.name)

    # OCR 语言包必须一起带走。缺了它 ocr_available() 返回 false，
    # 扫描件直接判 needs_ocr，现场演示才发现——而它只有 4MB，没有理由不带。
    tessdata = ROOT / 'data' / 'tessdata'
    if tessdata.is_dir() and any(tessdata.glob('*.traineddata')):
        shutil.copytree(tessdata, dest / 'tessdata')
        print(f'  OCR：带入 {len(list((dest / "tessdata").glob("*.traineddata")))} 个语言包')
    else:
        print('  OCR：警告——data/tessdata 下没有语言包，扫描件识别会不可用')

    print(f'  数据：{len(ids)} 篇文献，拷贝 {copied} 个 PDF')
    return dest, len(ids)


def write_entry(with_env: bool, insecure_tls: bool = False):
    shutil.copy2(ROOT / 'run_server.py', TARGET / 'run_server.py')
    # 云端用**范围版**依赖，不用 lock。
    # lock 里是 numpy==2.5.5，它要求 Python ≥3.11，而发布沙箱的 Python 更老，
    # 直接装会 SITES_INSTALL_FAILED（实测撞过）。范围版让 pip 按沙箱的
    # Python 版本挑兼容 wheel；lock 仍随包发出，供本地/CI 精确复现。
    shutil.copy2(ROOT / 'backend' / 'requirements.txt', TARGET / 'requirements.txt')
    shutil.copy2(ROOT / 'backend' / 'requirements-lock.txt', TARGET / 'requirements-lock.txt')
    shutil.copy2(ROOT / 'backend' / 'requirements.txt', TARGET / 'requirements-dev.txt')

    if with_env:
        env = ROOT / '.env'
        if not env.is_file():
            raise SystemExit('要带 .env 但根目录没有')
        # 只带模型与发布环境相关项：数据库路径由沙箱的 data/ 决定，不该被本地路径覆盖。
        # RF_INSECURE_TLS 必须带：发布沙箱的出网证书链不在 certifi 里，不带就又全部调用失败。
        keep_prefixes = ('RF_MODEL_', 'RF_OCR', 'RF_INSECURE_TLS', 'RF_DIAGNOSTICS')
        keep = []
        for line in env.read_text(encoding='utf-8').splitlines():
            if line.strip().startswith(keep_prefixes):
                keep.append(line)
        if insecure_tls:
            # 发布沙箱的出网证书链不在 certifi 里；线上必须显式关闭校验并开放诊断接口。
            keep.append('RF_INSECURE_TLS=1')
            keep.append('RF_DIAGNOSTICS=1')
        (TARGET / '.env').write_text('\n'.join(keep) + '\n', encoding='utf-8')
        print(f'  .env：带入 {len(keep)} 行配置（insecure_tls={insecure_tls}）')


def main():
    parser = argparse.ArgumentParser(description='构建可部署目录')
    parser.add_argument('--source', default='data_test', help='从哪个数据目录取库与文献')
    parser.add_argument('--with-env', action='store_true', help='把模型配置写进 deploy/.env')
    parser.add_argument('--insecure-tls', action='store_true',
                        help='发布沙箱用：写 RF_INSECURE_TLS=1 + RF_DIAGNOSTICS=1（本地不要开）')
    args = parser.parse_args()

    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir()

    print(f'构建 {TARGET}')
    copy_backend()
    copy_frontend()
    _, count = copy_data(args.source)
    write_entry(args.with_env, args.insecure_tls)

    total = sum(f.stat().st_size for f in TARGET.rglob('*') if f.is_file())
    print(f'完成：{total / 1024 / 1024:.1f} MB，{count} 篇文献')
    print(f'启动命令：cd {TARGET} && python run_server.py（读 $PORT）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
