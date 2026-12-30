# SPDX-License-Identifier: Apache-2.0
"""Run only with python -I -B guard.py bound/run.py from dimension_38."""
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
from random import Random
import statistics
import subprocess as sp
import sys
import tempfile
import time

import psutil
from corpus import pool, windows

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert os.environ["TEMP"] == os.environ["TMP"] == str(HERE)
assert len(psutil.Process().cpu_affinity()) == 1
os.environ["TMPDIR"] = str(HERE)
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
FLAGS = ["g++", "-std=c++20", "-O3", "-march=native", "-Wall", "-Wextra",
         "-Werror", "-Wl,--no-insert-timestamp"]
PROOFS = ["unknown", "flatten", "span", "mean", "walsh", "pair", "four", "tight"]


def run(cmd, **kwargs):
    # The guard's Windows job cap applies to descendants too.
    peak = 0
    start = time.monotonic()
    with sp.Popen(cmd, **kwargs) as p:
        job = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                for q in [job, *job.children(recursive=True)]:
                    peak = max(peak, q.memory_info().peak_wset)
                    assert peak < 400_000_000
            except psutil.NoSuchProcess:
                pass
            if time.monotonic() - start > 45:
                for q in job.children(recursive=True):
                    q.kill()
                p.kill()
                raise TimeoutError(cmd)
            time.sleep(.025)
        if p.returncode:
            raise sp.CalledProcessError(p.returncode, cmd)
    return peak


def tiny():
    # BFS in the Cayley graph of all 2 x 2 x 3 binary tensors. Every edge
    # toggles one of the 63 possible nonzero rank-one tensors.
    moves = [sum(z << (3 * (2 * i + j)) for i in range(2) for j in range(2)
                 if (x >> i) & (y >> j) & 1)
             for x in range(1, 4) for y in range(1, 4) for z in range(1, 8)]
    dist = [-1] * 4096
    dist[0] = 0
    queue = deque([0])
    while queue:
        v = queue.popleft()
        for u in moves:
            if dist[v ^ u] < 0:
                dist[v ^ u] = dist[v] + 1
                queue.append(v ^ u)
    assert min(dist) == 0
    for v in range(4096):
        base = [(1 << (i // 2), 1 << (i % 2), (v >> (3*i)) & 7)
                for i in range(4) if (v >> (3*i)) & 7]
        k = 10 + v % 5
        # Each padding column is independent on all three modes.
        pad = [(1 << (23-i), 1 << (23-i), 1 << (59-i)) for i in range(k - len(base))]
        assert len(base) >= dist[v]
        yield "tiny_exact" if len(base) == dist[v] else "tiny_shorter", base + pad


def table(terms):
    out = {}
    for a, b, c in terms:
        while a:
            x, a = a & -a, a & (a - 1)
            y = b
            while y:
                bit, y = y & -y, y & (y - 1)
                out[x, bit] = out.get((x, bit), 0) ^ c
    return {p: v for p, v in out.items() if v}


def shorter():
    # Two equal tensors with all three pair-product spans full on the long side.
    # Their substitutions can give a true flattening k-1 with a shorter witness.
    diag3 = [(1, 3, 1), (3, 2, 2), (1, 2, 3)]
    diag2 = [(1, 1, 1), (2, 2, 2)]
    mm8 = [(1 << (2*i+j), 1 << (2*j+l), 1 << (2*i+l))
           for i in range(2) for j in range(2) for l in range(2)]
    mm7 = [(9, 9, 9), (12, 1, 12), (1, 10, 10), (8, 5, 5),
           (3, 8, 3), (5, 3, 8), (10, 12, 1)]
    assert table(mm8) == table(mm7) and table(diag3) == table(diag2)
    rng = Random(380854)

    for k in range(10, 15):
        for rep in range(120):
            kind = rep % 4
            if kind in (0, 1):
                name, long, short = ("mm", mm8[:], mm7[:]) if kind else ("diag", diag3[:], diag2[:])
                shift = 4 if kind else 2
                for i in range(k - len(long)):
                    u = (1 << (shift+i),) * 3
                    long.append(u)
                    short.append(u)
            elif kind == 2:
                name = "dependent"
                long = [(1, 1, 1), (1, 2, 2), (1, 3, 4)]
                short = [(1, 1, 5), (1, 2, 6)]
                for i in range(3, k):
                    long.append((1 << i,) * 3)
                    short.append((1 << i,) * 3)
            else:
                name = "cancellation"
                long = [(1, 1, 1)] * 2 + [(1 << i,) * 3 for i in range(1, k - 1)]
                short = long[2:]
            assert table(long) == table(short) and len(short) < len(long)
            # Apply the same linear maps to both decompositions, including
            # singular projections. Mix high bits and permute the factors.
            perm = rng.sample(range(3), 3)
            while True:
                maps = []
                for width in (24, 24, 60):
                    bits = width if rep % 8 < 4 else rng.randrange(3, k)
                    maps.append([rng.getrandbits(bits) << (width-bits) for _ in range(k)])
                def apply_one(mask, mapping):
                    value = 0
                    while mask:
                        value ^= mapping[(mask & -mask).bit_length() - 1]
                        mask &= mask - 1
                    return value
                def project(ts):
                    return [tuple(apply_one(t[perm[a]], maps[a]) for a in range(3)) for t in ts]
                case = project(long)
                if all(all(t) for t in case):
                    break
            assert table(case) == table(project(short))
            rng.shuffle(case)
            yield name, case


def high_dimension():
    # The only column relation in each mode is the all-ones vector.
    # Proper nonempty contraction supports have even size and full matrix
    # rank on their support. The all-ones support has rank >= k-2.
    for k in range(10, 15):
        masks = [1 << i for i in range(k - 1)] + [(1 << (k - 1)) - 1]
        yield "even_code", [(v << (25-k), v << (25-k), v << (61-k)) for v in masks]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(stats):
    return dict(n=sum(stats.values()), proved=sum(stats.values())-stats["unknown"],
                by_proof=dict(sorted(stats.items())))


def main():
    report = {"flags": FLAGS, "sha256": {p: sha(p) for p in
              ["bound.cpp", "tests.cpp", "corpus.py", "run.py", "../common/abi.hpp",
               "../../meta_flip_37/chair/bounded.hpp"]}}
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        tmp = Path(tmp)
        peak = run(FLAGS + ["-c", "bound.cpp", "-o", str(tmp / "bound.o")])
        exe = tmp / "tests.exe"
        peak = max(peak, run(FLAGS + ["tests.cpp", "-o", str(exe)]))
        report["sampled_compile_peak_rss_bytes"] = peak
        cases = []
        sample = hashlib.sha256()
        with (tmp / "inputs").open("w", encoding="ascii", newline="\n") as out:
            def emit(terms):
                text = str(len(terms)) + " " + " ".join(str(x) for t in terms for x in t) + "\n"
                out.write(text)
                return text
            for name, terms in [*tiny(), *shorter(), *high_dimension()]:
                cases.append((name, None))
                emit(terms)
            for family, method, k, ds, wide, terms in windows():
                cases.append((family, (method, k, ds, wide)))
                sample.update(emit(terms).encode())
            parents = HERE.parent / "common" / "parents.txt"
            if parents.exists():
                report["chair_parents_sha256"] = sha(parents)
                for family, method, k, ds, wide, terms in pool(parents):
                    cases.append((family, (method, k, ds, wide)))
                    emit(terms)
        report["r37_windows_sha256"] = sample.hexdigest()
        with (tmp / "inputs").open("rb") as f, (tmp / "outputs").open("wb") as out:
            report["sampled_tests_peak_rss_bytes"] = run([str(exe)], stdin=f, stdout=out)
        outputs = (tmp / "outputs").read_text().splitlines()
        assert len(cases) == len(outputs)
        checks = defaultdict(Counter)
        panels = defaultdict(Counter)
        timings = defaultdict(list)
        unresolved = Counter()
        checked = 0
        for index, ((name, detail), line) in enumerate(zip(cases, outputs)):
            i, code, rule, ns, slices = map(int, line.split())
            checked += slices
            assert i == index and code == (-1 if rule == 0 else -2)
            verdict = PROOFS[rule]
            if detail is None:
                checks[name][verdict] += 1
                expected = -2 if name in {"tiny_exact", "even_code"} else -1
                assert code == expected, (i, name, verdict)
                continue
            method, k, ds, wide = detail
            if method == "pool":
                panels[method][verdict] += 1
                panels[f"pool_{name}"][verdict] += 1
                if wide:
                    panels["pool_wide"][verdict] += 1
                    if k > ds[-1]:
                        panels["pool_wide_below_k"][verdict] += 1
                timings[method].append(ns)
                continue
            for key in ["all", method, f"{method}_{name}"]:
                panels[key][verdict] += 1
            if wide:
                panels["wide"][verdict] += 1
                panels[f"wide_{method}"][verdict] += 1
                panels[f"wide_{method}_deficit_{k-ds[-1]}"][verdict] += 1
                if k > ds[-1]:
                    panels["wide_below_k"][verdict] += 1
            if not rule:
                unresolved[str((method, name, k, ds))] += 1
            timings[method].append(ns)
        report["raw_slice_rank_checks"] = checked
        report["feasible_tight_profiles_checked"] = 3 * len(cases)
        report["tests"] = {key: summary(c) for key, c in sorted(checks.items())}
        report["r37"] = {key: summary(c) for key, c in sorted(panels.items()) if not key.startswith("pool")}
        report["pool"] = {key: summary(c) for key, c in sorted(panels.items()) if key.startswith("pool")}
        report["unresolved_shapes"] = dict(unresolved)
        report["ns_per_public_call"] = {m: {"mean": round(statistics.mean(t)),
              "median": round(statistics.median(t)), "max": max(t)} for m, t in timings.items()}
        assert report["r37"]["all"]["n"] == 1270
        assert report["r37"]["wide_below_k"]["proved"] > 0
        assert sum(c["n"] for c in report["tests"].values()) == 4096 + 600 + 5
        for key in ["tests", "raw_slice_rank_checks", "feasible_tight_profiles_checked", "ns_per_public_call", "unresolved_shapes", "pool"]:
            print(key, report[key])
        for key in ["all", "wide", "wide_cluster", "wide_random", "wide_below_k"]:
            print(key, report["r37"][key])
        print("sampled compiler peak RSS bytes", peak)
    Path("evidence.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
