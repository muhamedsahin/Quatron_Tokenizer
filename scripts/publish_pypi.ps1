<#
.SYNOPSIS
QuatronTokenizer Python wheel + sdist paketlerini oluşturur ve PyPI'ye yükler.
Kullanım:
  1. Yerel paketleme: .\scripts\publish_pypi.ps1 -BuildOnly
  2. PyPI yükleme:    .\scripts\publish_pypi.ps1
#>
param(
    [switch]$BuildOnly,
    [switch]$TestPyPI
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    if (Test-Path "dist") { Remove-Item "dist\*" -Force -ErrorAction SilentlyContinue }
    New-Item -ItemType Directory -Path "dist" -Force | Out-Null

    Write-Host "=== Python abi3 Wheel + Source Tarball (sdist) derleniyor ===" -ForegroundColor Cyan
    maturin build --release -o dist
    maturin sdist -o dist

    Get-ChildItem "dist" | Select-Object Name, @{N="MB";E={[math]::Round($_.Length/1MB, 2)}} | Format-Table -AutoSize

    if (-not $BuildOnly) {
        if ($TestPyPI) {
            Write-Host "=== TestPyPI'ye yükleniyor ===" -ForegroundColor Yellow
            maturin upload --repository testpypi dist/*
        } else {
            Write-Host "=== PyPI'ye yükleniyor ===" -ForegroundColor Green
            maturin upload dist/*
        }
    }
} finally {
    Pop-Location
}
