#!/usr/bin/env bash
# QuatronTokenizer Python manylinux wheel + sdist paketlerini derler ve PyPI'ye yükler (Linux/macOS).
# Kullanım:
#   ./scripts/publish_pypi.sh --build-only
#   ./scripts/publish_pypi.sh --testpypi
#   ./scripts/publish_pypi.sh
set -euo pipefail

BUILD_ONLY=0
TEST_PYPI=0
for arg in "$@"; do
    case "$arg" in
        --build-only) BUILD_ONLY=1 ;;
        --testpypi) TEST_PYPI=1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p dist_linux
rm -f dist_linux/*

echo "=== Python abi3 Wheel + Source Tarball (sdist) derleniyor (Linux/macOS) ==="
if [[ "$(uname -s)" == "Linux" ]]; then
    maturin build --release --compatibility manylinux2014 -o dist_linux
else
    maturin build --release -o dist_linux
fi
maturin sdist -o dist_linux

ls -lh dist_linux

if [[ "$BUILD_ONLY" -eq 0 ]]; then
    if [[ "$TEST_PYPI" -eq 1 ]]; then
        echo "=== TestPyPI'ye yükleniyor ==="
        maturin upload --repository testpypi dist_linux/*
    else
        echo "=== PyPI'ye yükleniyor ==="
        maturin upload dist_linux/*
    fi
fi
