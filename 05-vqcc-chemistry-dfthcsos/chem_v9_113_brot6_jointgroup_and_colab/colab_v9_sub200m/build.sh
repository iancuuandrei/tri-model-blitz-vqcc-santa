#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")"
sha256sum --check SHA256SUMS.txt
g++ -std=c++17 -O3 -fPIC -shared moves.cpp -o moves.so
g++ -std=c++17 -O3 -fPIC -shared trellis96.cpp -o trellis96.so
python -B -c "import ctypes; f=ctypes.CDLL('./moves.so').forge_license; f.restype=ctypes.c_char_p; assert b'Apache-2.0' in f(); assert ctypes.CDLL('./trellis96.so').project"
python -B test113.py
python -B test_cpu.py

