# SPDX-License-Identifier: Apache-2.0
"""Run a script without CUDA and under the commit cap: capped.py <script> [arguments]."""
import guard

import runpy
import sys

sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    print(f"peak commit {guard.peak_gib():.2f} GiB, peak resident {guard.peak_gib.resident:.2f} GiB", flush=True)
