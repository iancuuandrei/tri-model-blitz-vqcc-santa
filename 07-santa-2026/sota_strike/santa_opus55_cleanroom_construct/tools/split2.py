"""Half-puzzle cooling + union (experimental, clean-room) for puzzles at the 48-register wall.

Both halves of the targets (in our program's production order) become sub-puzzles (S, T1) and (S, T2), each seeded with
the backward dataflow slice of OUR current program and cooled independently (half the targets need fewer registers,
so cooling compresses them much further). The union of the two cooled value sets is closed under derivation from S
and holds every target; it is handed to the cooling engine as a value-set start for the full puzzle, which prunes,
schedules (Sched2, then rematerialisation) and cools further. Only strictly shorter valid programs are admitted.

usage: python -I tools/split2.py --ids a,b --secs 40 --usecs 40 --tag sq1
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from pool import Pool, PoolLock, ROOT, read_rblocks  # noqa: E402
from split import run_prog, slice_for, write_puzzles, write_job, best_of  # noqa: E402

WBIN = os.path.join(ROOT, "binw")
PZ = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"


def cool(puzfile, jobs, out, log, secs, tries, seed):
    cmd = (f'"{os.path.join(WBIN, "cool_v.exe")}" "{puzfile}" {secs} 4.0 0.05 0.4 {seed} {tries} 1 0.03 0 '
           f'< "{jobs}" > "{out}" 2> "{log}"')
    subprocess.run(cmd, shell=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--secs", type=float, default=40)
    ap.add_argument("--usecs", type=float, default=40)
    ap.add_argument("--tries", type=int, default=8)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.5)
    a = ap.parse_args()
    rd = os.path.join(ROOT, "runs", a.tag)
    os.makedirs(rd, exist_ok=True)
    for n, pid in enumerate(x for x in a.ids.split(",") if x):
        t0 = time.time()
        pool = Pool()
        z = pool.puz[pid]
        S, T, L = z["start"], z["targets"], z["limit"]
        prog = pool.progs[pid]
        lim = len(prog)
        _, vals = run_prog(S, prog)
        order = []
        for v in vals:
            if v in T and v not in order and v not in S:
                order.append(v)
        k = max(1, int(len(order) * a.frac))
        halves = {"A": order[:k], "B": order[k:]}
        puzf = os.path.join(rd, f"{pid}_sub.csv")
        write_puzzles(puzf, [(pid + "_" + h, S, tt, L) for h, tt in halves.items()])
        jobs = os.path.join(rd, f"{pid}_sub.in")
        seeds = {}
        with open(jobs, "w", newline="\n") as f:
            for h, tt in halves.items():
                sl = slice_for(S, prog, tt)
                seeds[h] = sl
                f.write(f"J {pid}_{h} 1 {a.seed * 1000 + n * 10 + len(h)} {len(sl)}\n")
                for op, x, y, d in sl:
                    f.write(f"{op} {x} {y} {d}\n")
        out = os.path.join(rd, f"{pid}_sub.out")
        cool(puzf, jobs, out, os.path.join(rd, f"{pid}_sub.log"), a.secs, a.tries, a.seed * 1000 + n)
        best = {h: best_of(out, pid + "_" + h, seeds[h]) for h in halves}
        U = []
        seen = set(S)
        for h in halves:
            _, vv = run_prog(S, best[h])
            for v in vv:
                if v not in seen:
                    seen.add(v)
                    U.append(v)
        uj = os.path.join(rd, f"{pid}_union.in")
        with open(uj, "w", newline="\n") as f:
            f.write(f"V {pid} 1 {a.seed * 1000 + n + 500} {lim} {len(U)} " + " ".join(map(str, U)) + "\n")
        uo = os.path.join(rd, f"{pid}_union.out")
        cool(PZ, uj, uo, os.path.join(rd, f"{pid}_union.log"), a.usecs, a.tries, a.seed * 1000 + n + 7)
        gain = 0
        cand = [pr for q, pr in read_rblocks(uo) if q == pid]
        if cand:
            with PoolLock():
                p2 = Pool()
                rows = []
                for pr in cand:
                    gain += p2.offer(pid, pr, a.tag, rows)
                if rows:
                    p2.save(rows)
        rec = {"id": pid, "orig": lim, "A_seed": len(seeds["A"]), "A": len(best["A"]), "B_seed": len(seeds["B"]),
               "B": len(best["B"]), "union": len(U), "result": min([len(c) for c in cand], default=None), "gain": gain,
               "secs": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
