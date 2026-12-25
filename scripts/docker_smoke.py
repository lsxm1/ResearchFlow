"""容器冒烟：容器起来之后，验四件"构建成功不等于能跑"的事。

在 CI 的 docker job 里跑（镜像刚 build 完、docker run 之后），也可本地指向任意实例：
    RF_BASE=http://127.0.0.1:8000 ./.venv/Scripts/python.exe scripts/docker_smoke.py

为什么要单独一个脚本：
1. `docker build` 绿只说明层都建出来了。真正会翻车的是运行时——比如 ADD 拉 OCR 语言包
   那一步若静默失败，/api/health 里 ocr_available 会是 false，识别悄悄不可用；
2. 首页 404 是踩过的坑：镜像里前端入口的目录名与后端查找顺序对不上，
   构建不会报错，容器起来打开首页才 404；
3. 提示词目录必须来自镜像里的代码（不是宿主机的），版本号能证明这一点。
"""
import json
import os
import sys
import urllib.error
import urllib.request

BASE = os.environ.get('RF_BASE', 'http://127.0.0.1:8000').rstrip('/')


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=20) as response:
        return response.status, response.read()


def main() -> int:
    failures = []

    status, raw = get('/api/health')
    health = json.loads(raw)
    print('health:', json.dumps({k: health.get(k) for k in
                                 ('status', 'version', 'model_mode', 'ocr_available', 'tls_verify')},
                                ensure_ascii=False))
    if status != 200 or health.get('status') != 'ok':
        failures.append(f'/api/health 不是 ok：{status} {health.get("status")}')

    # OCR 语言包是 Dockerfile 里 ADD 进来的：文件不在时服务仍能起，只是 ocr_available=false。
    if not health.get('ocr_available'):
        failures.append(f'镜像内 OCR 不可用：{health.get("ocr")}')

    status, raw = get('/')
    page = raw.decode('utf-8', 'replace')
    if status != 200 or '<div id="root">' not in page:
        failures.append(f'首页没有渲染入口（status={status}，长度 {len(page)}）')

    status, raw = get('/api/prompts')
    prompts = json.loads(raw)
    if not isinstance(prompts.get('rules'), list) or len(prompts['rules']) < 20:
        failures.append(f'/api/prompts 规则数不对：{len(prompts.get("rules") or [])}')
    if int(prompts.get('version') or 0) < 8:
        failures.append(f'提示词版本过旧：{prompts.get("version")}')

    status, raw = get('/api/tools')
    tools = json.loads(raw)
    if len(tools.get('tools') or []) < 8:
        failures.append(f'工具目录数量不对：{len(tools.get("tools") or [])}')

    status, raw = get('/api/documents')
    if status != 200 or not isinstance(json.loads(raw), list):
        failures.append('/api/documents 未返回数组')

    if failures:
        print('FAIL:' + '；'.join(failures))
        return 1
    print(f'SMOKE OK: 首页 200，提示词 v{prompts["version"]} 共 {len(prompts["rules"])} 条，'
          f'工具 {len(tools.get("tools") or [])} 个，OCR 可用')
    return 0


if __name__ == '__main__':
    sys.exit(main())
