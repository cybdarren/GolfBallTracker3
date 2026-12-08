#!/usr/bin/env bash
# build_on_pi.sh - configure and build the C++ tracker on the Raspberry Pi.
# Run from the project directory on the Pi (e.g. ~/golf_ball_tracker):
#   bash scripts/build_on_pi.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

echo "Building in: $HERE"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"

echo
echo "Built: $HERE/build/golf_ball_tracker"
"$HERE/build/golf_ball_tracker" --help || true
