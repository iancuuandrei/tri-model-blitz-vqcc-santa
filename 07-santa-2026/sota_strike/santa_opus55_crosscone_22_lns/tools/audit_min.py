"""Audit: replay several submissions, take per-puzzle minimum, print gap distribution."""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, load_submission, simulate, write_submission  # noqa: E402

PUZ = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"


def main():
    base = sys.argv[1]
    others = sys.argv[2:-1]
    out = sys.argv[-1]
    puz, order = load_puzzles(PUZ)
    srcs = [base] + others
    lens = {}
    progs = {}
    for s in srcs:
        sub = load_submission(s)
        L = {}
        nbad = 0
        for pid in order:
            if pid not in sub:
                continue
            ok, msg, n = simulate(puz[pid], sub[pid])
            if ok:
                L[pid] = n
            else:
                nbad += 1
        lens[s] = L
        progs[s] = sub
        print(f"{s}: valid={len(L)} bad={nbad} total(valid)={sum(L.values())}")
    best = {}
    bestsrc = {}
    for pid in order:
        cands = [(lens[s][pid], i, s) for i, s in enumerate(srcs) if pid in lens[s]]
        n, _, s = min(cands)
        best[pid] = progs[s][pid]
        bestsrc[pid] = s
    tot = sum(len(best[p]) for p in order)
    b0 = lens[base]
    print("base total", sum(b0.values()), "merged min total", tot)
    for s in others:
        diff = collections.Counter()
        better = []
        for pid in order:
            if pid in lens[s] and pid in b0:
                d = lens[s][pid] - b0[pid]
                diff[d] += 1
                if d < 0:
                    better.append((d, pid))
        print(f"--- {os.path.basename(s)} minus base: distribution {sorted(diff.items())}")
        if better:
            print("   strictly better on:", sorted(better)[:40])
    write_submission(out, best, order)
    print("wrote", out)


if __name__ == "__main__":
    main()
