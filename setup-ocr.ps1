$ErrorActionPreference = 'Stop'
# 下载 Tesseract 语言包给 PyMuPDF 的 OCR 用。
# PyMuPDF 自带 Tesseract 绑定，不需要装 tesseract.exe；缺的只是 traineddata。
# 缺了它 ocr_available() 恒为 false，扫描件会被静默判成 needs_ocr（只留一条 warning）。

param(
    [string]$Languages = 'eng',         # 多个语言用逗号分隔，例如 eng,chi_sim
    [string]$Directory = ''
)

if (-not $Directory) {
    $Directory = Join-Path $PSScriptRoot 'data\tessdata'
}
New-Item -ItemType Directory -Force -Path $Directory | Out-Null

$base = 'https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0'
$failed = @()

foreach ($language in ($Languages -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })) {
    $target = Join-Path $Directory "$language.traineddata"
    if ((Test-Path -LiteralPath $target) -and ((Get-Item -LiteralPath $target).Length -ge 500000)) {
        Write-Output "$language : 已存在"
        continue
    }
    $temporary = Join-Path $Directory ("$language-" + [Guid]::NewGuid().ToString('N') + '.download')
    try {
        Write-Output "$language : 下载中 ..."
        Invoke-WebRequest -Uri "$base/$language.traineddata" -OutFile $temporary -UseBasicParsing -TimeoutSec 120
        $size = (Get-Item -LiteralPath $temporary).Length
        if ($size -lt 500000) { throw "文件不完整（$size 字节）" }
        Move-Item -LiteralPath $temporary -Destination $target -Force
        Write-Output "$language : 完成（$([math]::Round($size / 1KB)) KB）"
    }
    catch {
        Write-Output "$language : 失败 - $($_.Exception.Message)"
        $failed += $language
    }
    finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    }
}

if ($failed.Count -gt 0) {
    Write-Output "`n未完成：$($failed -join ', ')。检查网络后重试，或手动放置 traineddata 到 $Directory"
    exit 1
}
Write-Output "`n语言包就绪：$Directory"
Write-Output '重启后端后，/api/health 的 ocr.available 应为 true。'
