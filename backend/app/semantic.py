"""可选语义向量后端：ONNX 版 bge-small-en-v1.5（384 维，CLS 池化 + 单位归一化）。

为什么做成"可选"而不是硬依赖：
- CI、离线评审机、Docker 镜像里不一定有模型文件；没有时 `vectors.py` 自动退回
  LSA（TF-IDF + 截断 SVD），功能不降级、可复现，只是语义召回弱一些。
- 模型 34MB（qint8 量化）+ 分词器 0.7MB，放 `data/models/bge-small-en-v1.5/`，
  不进 git；`scripts/fetch_embedding.py` 一条命令从 hf-mirror 下载并校验 sha256。
- 推理依赖 onnxruntime + tokenizers，写在 `requirements-embedding.txt`（不进核心锁文件）：
  没装这两个包时 available() 返回 False，不会抛异常。

`vectors.py` 只依赖本模块的三个接口：`available()` / `encode()` / `signature()`。
"""
import os
import threading
from pathlib import Path

import numpy as np

from .config import DATA

MODEL_NAME = 'bge-small-en-v1.5'
DIM = 384
BATCH = 32
MAX_TOKENS = 512
# 模型目录：默认 data/models/bge-small-en-v1.5/，可用 RF_EMBED_DIR 指到别处。
MODEL_DIR = Path(os.getenv('RF_EMBED_DIR', str(DATA / 'models' / MODEL_NAME)))

_STATE = {'checked': False, 'ok': False, 'reason': '', 'session': None, 'tokenizer': None}
_LOCK = threading.Lock()


def _load():
    """第一次调用时探测：开关 → 文件 → 依赖 → 会话；失败只记原因不抛。"""
    if _STATE['checked']:
        return
    with _LOCK:
        if _STATE['checked']:
            return
        _STATE['checked'] = True
        forced = os.getenv('RF_EMBED_BACKEND', '').strip().lower()
        if forced in ('lsa', 'off', '0', 'false'):
            _STATE['reason'] = 'RF_EMBED_BACKEND 指定退回 LSA'
            return
        model, vocab = MODEL_DIR / 'model.onnx', MODEL_DIR / 'tokenizer.json'
        if not model.is_file() or not vocab.is_file():
            _STATE['reason'] = (f'模型文件缺失（{MODEL_DIR}）；'
                                '运行 scripts/fetch_embedding.py 下载，或继续用 LSA')
            return
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except Exception as exc:  # noqa: BLE001 - 依赖可选，缺了只是退回 LSA
            _STATE['reason'] = f'缺少 onnxruntime/tokenizers：{exc}'
            return
        try:
            session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
            tokenizer = Tokenizer.from_file(str(vocab))
            tokenizer.enable_truncation(max_length=MAX_TOKENS)
            tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
            inputs = {item.name for item in session.get_inputs()}
        except Exception as exc:  # noqa: BLE001
            _STATE['reason'] = f'模型加载失败：{exc}'
            return
        _STATE.update(ok=True, session=session, tokenizer=tokenizer, inputs=inputs, reason='')


def available() -> bool:
    _load()
    return bool(_STATE['ok'])


def status() -> dict:
    _load()
    return {'available': bool(_STATE['ok']), 'model': MODEL_NAME if _STATE['ok'] else None,
            'dim': DIM if _STATE['ok'] else None,
            'forced': os.getenv('RF_EMBED_BACKEND', '') or None,
            'reason': _STATE['reason'] or None}


def signature() -> str:
    """写进向量缓存键：换模型/换维度时旧缓存自动作废。"""
    return f'{MODEL_NAME}:qint8:{DIM}'


def encode(texts) -> np.ndarray | None:
    """文本列表 → (n, 384) float32 单位向量；后端不可用或异常返回 None。"""
    _load()
    if not _STATE['ok']:
        return None
    items = [str(text or '') for text in texts]
    if not items:
        return None
    session, tokenizer, inputs = _STATE['session'], _STATE['tokenizer'], _STATE['inputs']
    chunks = []
    try:
        for start in range(0, len(items), BATCH):
            batch = tokenizer.encode_batch(items[start:start + BATCH])
            ids = np.array([row.ids for row in batch], dtype=np.int64)
            mask = np.array([row.attention_mask for row in batch], dtype=np.int64)
            feed = {'input_ids': ids, 'attention_mask': mask}
            if 'token_type_ids' in inputs:
                feed['token_type_ids'] = np.zeros_like(ids)
            output = session.run(None, feed)[0]            # [batch, seq, dim]
            pooled = output[:, 0, :].astype(np.float32)    # bge：CLS 位即句向量
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            chunks.append(pooled / norms)
    except Exception as exc:  # noqa: BLE001 - 推理失败退回 LSA，而不是让问答挂掉
        _STATE['reason'] = f'推理失败：{exc}'
        return None
    if not chunks:
        return None
    return np.vstack(chunks)
