# SPDX-License-Identifier: Apache-2.0
# Compile the unchanged #100 paired-plane kernel locally with a memory receipt.
import os, psutil, time, json, subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(
    TEMP=str(root), TMP=str(root), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"
)
src = "../chem_astra100_certify_gpu98_260m_allgreen/src/planes89.cpp"
cmd = [
    "g++",
    "-std=c++20",
    "-O2",
    "-march=x86-64-v2",
    "-shared",
    "-static",
    src,
    "-o",
    "planes112.dll",
]
p = subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW)
peak = 0
while p.poll() is None:
    try:
        proc = psutil.Process()
        peak = max(
            peak,
            sum(x.memory_info().rss for x in [proc, *proc.children(recursive=True)]),
        )
    except psutil.NoSuchProcess:
        pass
    time.sleep(0.005)
assert p.returncode == 0
print(peak)
Path("build.json").write_text(json.dumps(dict(command=cmd, sampled_rss_tree=peak)))
