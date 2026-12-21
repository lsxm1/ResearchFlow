$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
# 见 start.ps1：内存吃紧时 OpenBLAS 多线程线程池会直接让进程退出
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) { throw 'Run setup.ps1 first.' }
& '.\.venv\Scripts\python.exe' -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
