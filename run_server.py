"""部署入口：监听 $PORT，绑定 0.0.0.0。

本地开发仍用 `start-backend.ps1`（127.0.0.1:8000，只给自己用）；
这个文件是给容器/云环境用的——它们只会注入一个 `PORT`，并且从外部访问，
绑 127.0.0.1 的话反向代理根本连不进来。
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'backend'))

# 必须在 numpy 被导入之前设置：OpenBLAS 会按 CPU 核数建线程池，每个线程预留
# 一块内存，云沙箱里可用内存小的时候会直接让整个进程退出（"Memory allocation
# still failed after 10 retries"）。用 setdefault，让运维仍能显式覆盖。
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import uvicorn  # noqa: E402

if __name__ == '__main__':
    uvicorn.run(
        'app.main:app',
        host=os.getenv('RF_HOST', '0.0.0.0'),
        port=int(os.getenv('PORT', '8000')),
        # 云端日志要能进平台面板，不写文件；本地仍然看终端。
        log_level=os.getenv('RF_LOG_LEVEL', 'info'),
        proxy_headers=True,
        forwarded_allow_ips='*',
    )
