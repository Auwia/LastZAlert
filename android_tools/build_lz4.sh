#!/usr/bin/env bash
set -euo pipefail

VERSION="v1.10.0"
TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$(mktemp -d)"

trap 'rm -rf "$BUILD_DIR"' EXIT

echo "[LZ4] Downloading source $VERSION..."

git clone --depth 1 --branch "$VERSION" \
    https://github.com/lz4/lz4.git "$BUILD_DIR/lz4"

echo "[LZ4] Building ARM64 executable..."

make -C "$BUILD_DIR/lz4/programs" \
    CC=aarch64-linux-gnu-gcc \
    LDFLAGS="-static" lz4

mkdir -p "$TOOLS_DIR/arm64"

cp "$BUILD_DIR/lz4/programs/lz4" "$TOOLS_DIR/arm64/lz4"
cp "$BUILD_DIR/lz4/programs/COPYING" "$TOOLS_DIR/LICENSE.lz4"
cp "$BUILD_DIR/lz4/lib/LICENSE" "$TOOLS_DIR/LICENSE.lz4.lib"

aarch64-linux-gnu-strip "$TOOLS_DIR/arm64/lz4"
chmod 755 "$TOOLS_DIR/arm64/lz4"

echo "[LZ4] Build completed."
file "$TOOLS_DIR/arm64/lz4"
