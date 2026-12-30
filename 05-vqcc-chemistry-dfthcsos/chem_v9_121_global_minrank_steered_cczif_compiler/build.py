# SPDX-License-Identifier: Apache-2.0
from guard import ROOT, peak, peak_commit
import time, os, json, subprocess, psutil

cmd = [
    "g++",
    "-std=c++20",
    "-march=native",
    "-O2",
    "-static",
    "-shared",
    "minrank.cpp",
    "-o",
    "minrank.dll",
]
proc = subprocess.Popen(cmd, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW)
rss = 0
while proc.poll() is None:
    try:
        now = psutil.Process()
        rss = max(
            rss,
            sum(
                z.memory_info().peak_wset for z in [now] + now.children(recursive=True)
            ),
        )
    except psutil.NoSuchProcess:
        pass
    time.sleep(0.007)
assert proc.returncode == 0
print(rss, peak_commit())
assert rss < 300_000_000
(ROOT / "build.json").write_text(
    json.dumps(dict(command=cmd, sampled_peak_sum=rss, peak_commit=peak_commit()))
)
