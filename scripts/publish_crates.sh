#!/usr/bin/env bash
# QuatronTokenizer alt sandıklarını doğru bağımlılık sırasıyla crates.io'ya yayınlar (Linux/macOS).
# Kullanım:
#   ./scripts/publish_crates.sh --dry-run
#   ./scripts/publish_crates.sh
set -euo pipefail

DRY_RUN=0
WAIT_SECONDS=20
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --wait=*) WAIT_SECONDS="${arg#*=}" ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ORDER=(
    "quatron-kokten"
    "quatron-codex"
    "quatron-english"
    "quatron-core"
    "quatron-cli"
)

for pkg in "${ORDER[@]}"; do
    echo ""
    echo "=== Paket kontrolü: $pkg ==="
    if [[ "$DRY_RUN" -eq 1 ]]; then
        if [[ "$pkg" == "quatron-kokten" || "$pkg" == "quatron-codex" || "$pkg" == "quatron-english" ]]; then
            cargo package -p "$pkg" --allow-dirty
        else
            echo "Not: '$pkg' crates.io üzerinde alt sandıklar yayınlandıktan sonra paketlenebilir; yerel derleme kontrol ediliyor..."
            cargo check -p "$pkg" --all-targets
        fi
    else
        cargo publish -p "$pkg"
        echo "crates.io indeks güncellemesi için ${WAIT_SECONDS} sn bekleniyor..."
        sleep "$WAIT_SECONDS"
    fi
done

echo ""
echo "Tamamlandı!"
