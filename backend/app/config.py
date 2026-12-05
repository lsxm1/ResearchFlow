"""Local-first configuration. Model keys never go to the browser."""
import os
from pathlib import Path

import certifi
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / '.env')

# 把 certifi 的 CA 包路径交给 OpenSSL。
#
# 为什么需要：容器/发布沙箱里常常没有可用的系统 CA bundle，于是任何 https 调用都抛
# `CERTIFICATE_VERIFY_FAILED: unable to get local issuer certificate`——
# 实测线上第一次跑问答就撞了这个，模型调用全部失败、任务静默降级成证据模式，
# 而健康检查还显示"模型已配置"（配置态和可调用态是两件事）。
#
# 为什么是强制赋值而不是 setdefault：沙箱往往**已经预设**了一个指向空文件的
# SSL_CERT_FILE，setdefault 会恭敬地沿用那个坏值，症状一模一样。所以默认覆盖成
# certifi；部署方确有自建 CA 时，用 RF_CA_BUNDLE 显式指定。
_CA_BUNDLE = os.getenv('RF_CA_BUNDLE') or certifi.where()
os.environ['SSL_CERT_FILE'] = _CA_BUNDLE
os.environ['SSL_CERT_DIR'] = str(Path(_CA_BUNDLE).parent)

# 是否关闭 TLS 证书校验。默认关闭校验（即正常校验），只有部署环境**必须**时用
# RF_INSECURE_TLS=1 显式打开。
#
# 为什么保留这个开关：有的容器/内网出网时会被透明代理替换成自签证书，certifi
# 里没有对应根证书，于是所有 https 都抛 CERTIFICATE_VERIFY_FAILED。实测某个发布
# 沙箱就是这种情况（同一地址 verify=False 能通、返回 401）。这种情况下要么放弃
# 联网演示，要么显式降级——我们选后者，但要求：默认安全、必须显式开启、
# 且在 /api/health 里如实暴露当前状态，不让它变成一个隐藏的后门。
INSECURE_TLS = os.getenv('RF_INSECURE_TLS') == '1'
VERIFY = False if INSECURE_TLS else _CA_BUNDLE
CA_BUNDLE = _CA_BUNDLE

DATA = Path(os.getenv('RF_DATA_DIR', 'data'))
if not DATA.is_absolute():
    DATA = ROOT / DATA
DATA.mkdir(parents=True, exist_ok=True)
UPLOADS = DATA / 'uploads'
UPLOADS.mkdir(exist_ok=True)
DB = DATA / 'researchflow.sqlite3'
MAX_UPLOAD = int(os.getenv('RF_MAX_UPLOAD_MB', '50')) * 1024 * 1024


def _tessdata_dir() -> Path:
    """OCR 语言包目录。

    显式指定（`RF_TESSDATA_DIR` / `TESSDATA_PREFIX`）优先；否则先找当前数据
    目录，再退回仓库内的共享缓存 `data/tessdata`。

    为什么要第二层：`RF_DATA_DIR=data_test` 做验收时不该再存一份 4MB 语言包，
    而缺 `eng.traineddata` 会让 OCR 静默失效——`ocr_available()` 返回 false，
    扫描件直接判 `needs_ocr`，现场演示时才发现，没人会去看那条 warning。
    """
    for raw in (os.getenv('RF_TESSDATA_DIR'), os.getenv('TESSDATA_PREFIX')):
        if raw:
            path = Path(raw)
            return path if path.is_absolute() else ROOT / path
    for candidate in (DATA / 'tessdata', ROOT / 'data' / 'tessdata'):
        if (candidate / 'eng.traineddata').is_file():
            return candidate
    return DATA / 'tessdata'


TESSDATA = _tessdata_dir()
# Tesseract 的 language 参数，中英混排扫描件可用 `eng+chi_sim`（需另装语言包）。
OCR_LANG = os.getenv('RF_OCR_LANG', 'eng').strip() or 'eng'


def model_config() -> dict:
    """模型配置。`mode` 未显式给出时按"三项是否配齐"推断。

    为什么要推断：评委/部署者按 README 填了 base_url、模型名和 key，却漏了
    `RF_MODEL_MODE`，旧实现会静默退回"证据检索模式"——界面上一直显示
    "无模型调用"，看起来像 Agent 功能没做出来。配置漏一项不该让整套能力消失。
    显式写 `RF_MODEL_MODE=disabled` 仍然照办（现场演示需要断网跑也能预设）。
    """
    base_url = os.getenv('RF_MODEL_BASE_URL', '').rstrip('/')
    model = os.getenv('RF_MODEL_NAME', '')
    key = os.getenv('RF_MODEL_API_KEY', '')
    raw_mode = (os.getenv('RF_MODEL_MODE') or '').strip()
    mode = raw_mode or ('openai_compatible' if (base_url and model and key) else 'disabled')
    return {
        'mode': mode,
        'base_url': base_url,
        'model': model,
        'key': key,
    }
