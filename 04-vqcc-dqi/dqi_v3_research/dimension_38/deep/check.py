# SPDX-License-Identifier: Apache-2.0
"""Run only via python -I -B guard.py deep/check.py in dimension_38."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import psutil

root = Path(__file__).resolve().parent
assert Path.cwd() == root and __debug__ and sys.flags.isolated
assert os.environ["TMP"] == os.environ["TEMP"] == str(root)
assert len(psutil.Process().cpu_affinity()) == 1
os.environ["TMPDIR"] = str(root)
flags = ["g++", "-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra",
         "-Werror", "-Wl,--no-insert-timestamp"]
target = root / "_deep_check.exe"
resources = []

def run(args):
    with tempfile.TemporaryFile(dir=root) as log, subprocess.Popen(args, stdout=log) as handle:
        child = psutil.Process(handle.pid)
        peak = 0
        start = time.monotonic()
        while handle.poll() is None:
            try:
                for process in [child, *child.children(recursive=True)]:
                    peak = max(peak, process.memory_info().peak_wset)
            except psutil.NoSuchProcess:
                pass
            if time.monotonic()-start > 45:
                handle.kill()
                raise TimeoutError(args[0])
            time.sleep(.025)
        assert peak < 400_000_000
        log.seek(0)
        lines = log.read().decode().splitlines()
        for line in lines:
            if not line.startswith("witness_2607="):
                print(line)
        resources.append(dict(program=Path(args[0]).name, sampled_peak_rss_bytes=peak,
                              time_s=round(time.monotonic()-start, 3)))
        print("guarded", resources[-1], flush=True)
        if handle.wait():
            raise subprocess.CalledProcessError(handle.returncode, args)
        return lines


# Independent Python verification for the actual shared fixture. Pack matrix
# rows and compute all binary spans in arbitrary precision integers.
def basis(values):
    pivots = {}
    for value in values:
        while value:
            bit = value.bit_length()
            if bit not in pivots:
                pivots[bit] = value
                break
            value ^= pivots[bit]
    return list(pivots.values())


def span(columns):
    values = [0]
    for col in columns:
        values += [x ^ col for x in values]
    return values


def profile(terms, z):
    zvals = [t[z] for t in terms]
    xvals = [t[(z+1)%3] for t in terms]
    yvals = [t[(z+2)%3] for t in terms]
    w = max(yvals).bit_length()
    h = max(xvals).bit_length()
    cells = [sum(y << (w*i) for i in range(h) if x >> i & 1)
             for x,y in zip(xvals,yvals)]
    products = span(cells)
    slices = [products[sum(((u >> b) & 1) << i for i,u in enumerate(zvals))]
              for b in range(max(zvals).bit_length())]
    one = []
    def rank(m):
        return len(basis((m >> (w*i)) & ((1<<w)-1) for i in range(h)))
    for mask,mat in enumerate(products):
        if rank(mat) == 1:
            one.append(mask)
    relations = [i for i,u in enumerate(span(zvals)) if i and not u]
    best = max(len(basis(m for m in one if not (m & f).bit_count()%2)) for f in relations)
    s = basis(slices)
    low = basis(mat for mat in span(s) if rank(mat) <= 2)
    return dict(paired_rank=len(basis(cells)), flattening=len(s), low_rank_span=len(low),
                product_rays=len(one), best_old_hyperplane_span=best)


def full_table(terms):
    table = []
    for i in range(24):
        for j in range(24):
            val = 0
            for x,y,z in terms:
                if x >> i & y >> j & 1:
                    val ^= z
            table.append(val)
    return table


def triples(numbers):
    assert len(numbers)%3 == 0
    return [numbers[i:i+3] for i in range(0,len(numbers),3)]


def evidence(lines):
    parents = Path("../common/parents.txt")
    source = parents.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    assert digest == "ee4e27486bf4c8bfe3898fc6a1f31ba1b9bfeb28f01d1369f489b819b70cd984"
    fields = source.splitlines()[2606].decode("ascii").split()
    assert fields[:4] == ["mul12","9","5","43"]
    before = triples(list(map(int,fields[4:])))
    window = before[15:28]
    witness, = (line.split("=",1)[1] for line in lines if line.startswith("witness_2607="))
    replacement = triples(list(map(int,witness.split())))
    assert len(replacement) == 12
    assert all(0 < x < 4096 for t in replacement for x in t)
    after = before[:15]+replacement+before[28:]
    assert len(after) == 42 and full_table(before) == full_table(after)
    assert full_table(window) == full_table(replacement)
    axes = [profile(window,z) for z in range(3)]
    assert all(p["paired_rank"] == 13 and p["best_old_hyperplane_span"] < 12 for p in axes)
    assert all(p["flattening"] == 7 for p in axes)
    assert any(p["low_rank_span"] == 3 for p in axes)
    print("verified row 2607, full 43->42, axes", axes)
    files = ("deep.cpp","check.cpp","check.py","../common/abi.hpp","../common/profile.hpp")
    return dict(license="Apache-2.0", flags=flags+["-DR38_DEEP_TEST"],
                sha256={s:hashlib.sha256(Path(s).read_bytes()).hexdigest() for s in files},
                parents_sha256=digest, resources=resources,
                output=[s for s in lines if not s.startswith("witness_2607=")],
                parent=dict(row_one_based=2607, window_zero_based=[15,28], input=window,
                            output=replacement, axes=axes, full_before=43, full_after=42,
                            note="Local reduction back to the existing mul12 rank."))


try:
    run([*flags, "-DR38_DEEP_TEST", "deep.cpp", "check.cpp", "-o", str(target)])
    lines = run([str(target), *sys.argv[1:]])
    if "--mine" not in sys.argv:
        report = evidence(lines)
        if "--save" in sys.argv:
            Path("EVIDENCE.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
finally:
    target.unlink(missing_ok=True)
