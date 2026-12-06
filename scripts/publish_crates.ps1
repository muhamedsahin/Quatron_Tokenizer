<#
.SYNOPSIS
QuatronTokenizer alt sandıklarını doğru bağımlılık sırasıyla crates.io'ya yayınlar.
Kullanım:
  1. Önce kuru deneme (önerilen):  .\scripts\publish_crates.ps1 -DryRun
  2. Gerçek yayın (cargo login sonrası): .\scripts\publish_crates.ps1
#>
param(
    [switch]$DryRun,
    [int]$WaitSeconds = 20
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $order = @(
        "quatron-kokten",
        "quatron-codex",
        "quatron-english",
        "quatron-core",
        "quatron-cli"
    )

    foreach ($pkg in $order) {
        Write-Host "`n=== Paket kontrolü: $pkg ===" -ForegroundColor Cyan
        if ($DryRun) {
            if ($pkg -in @("quatron-kokten", "quatron-codex", "quatron-english")) {
                cargo package -p $pkg --allow-dirty
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            } else {
                Write-Host "Not: '$pkg' crates.io üzerinde alt sandıklar ('quatron-kokten', 'quatron-codex', 'quatron-english') yayınlandıktan sonra paketlenebilir; yerel derleme kontrol ediliyor..." -ForegroundColor Yellow
                cargo check -p $pkg --all-targets
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        } else {
            cargo publish -p $pkg
            Write-Host "crates.io indeks güncellemesi için $WaitSeconds sn bekleniyor..." -ForegroundColor Yellow
            Start-Sleep -Seconds $WaitSeconds
        }
    }
    Write-Host "`nTamamlandı!" -ForegroundColor Green
} finally {
    Pop-Location
}
