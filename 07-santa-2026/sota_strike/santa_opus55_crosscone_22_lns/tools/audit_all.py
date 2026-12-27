"""Audit every id,program CSV on disk against the zikuanqi 123,788 frontier.

Outputs (all inside the work directory):
  data/headroom.csv   per-puzzle map: LB, zik/yes/best length, source, slack, peak live registers
  data/merged_min.csv per-puzzle shortest valid program over every source
  data/alt_pool.csv   distinct valid programs with length <= best+2 (diverse starts for the search)
"""
import ast
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, simulate, write_submission  # noqa: E402

csv.field_size_limit(1 << 30)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZ = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
ZIK = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
YES = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\yeshenyue-santa\data\best_verified.csv"
NB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\kaggle_public_sota\santa_santa-2026-triwalk-live-annealing-lb-123-788.json"


def read_csv_programs(path):
    out = {}
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            hdr = next(rd, None)
            if not hdr or len(hdr) < 2 or hdr[0] != "id" or hdr[1] != "program":
                return None
            for row in rd:
                if len(row) < 2:
                    continue
                try:
                    p = json.loads(row[1])
                except Exception:
                    continue
                if isinstance(p, list):
                    out[row[0]] = p
    except Exception:
        return None
    return out


def notebook_programs(path):
    d = json.load(open(path, encoding="utf-8"))
    nb = json.loads(d["source"])
    src = "".join(nb["cells"][2]["source"])
    i = src.index("saved_program_source = {")
    j = src.index("\n}\n", i)
    dct = ast.literal_eval(src[i + len("saved_program_source = "): j + 2])
    regs = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUV"
    idx = {c: k for k, c in enumerate(regs)}
    ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "/"}
    out = {}
    for pid, s in dct.items():
        prog = []
        for node in ast.parse(s).body:
            e = node.value
            prog.append([ops[type(e.op)], idx[e.left.id], idx[e.right.id], idx[node.targets[0].id]])
        out[pid] = prog
    return out


def value_set(p, prog):
    regs = list(p["start"]) + [None] * (p["regs"] - len(p["start"]))
    vals = []
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        r = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = r
        vals.append(r)
    return frozenset(vals)


def peak_live(p, prog):
    live, peak = set(), 0
    for op, i, j, d in reversed(prog):
        live.discard(d)
        live.add(i)
        live.add(j)
        peak = max(peak, len(live) + 1)
    return min(peak, 48)


def main():
    puz, order = load_puzzles(PUZ)
    zik = read_csv_programs(ZIK)
    yes = read_csv_programs(YES)
    zl = {}
    for pid in order:
        ok, msg, n = simulate(puz[pid], zik[pid])
        assert ok, (pid, msg)
        zl[pid] = n
    print("zik total", sum(zl.values()))
    sources = []
    for pat in [r"D:\tri-model-blitz\**\*.csv"]:
        for path in glob.glob(pat, recursive=True):
            low = path.lower()
            if "sample_submission" in low or "\\target" in low or "cargo-home" in low:
                continue
            if os.path.getsize(path) < 200_000:
                continue
            sources.append(path)
    sources.sort()
    best = {pid: (zl[pid], "zikuanqi", zik[pid]) for pid in order}
    pool = {pid: {} for pid in order}  # value-set -> (len, src, prog)
    for pid in order:
        pool[pid][value_set(puz[pid], zik[pid])] = (zl[pid], "zikuanqi", zik[pid])
    extra = [("notebook_triwalk_live", notebook_programs(NB))]
    nfiles = 0
    for path in sources:
        progs = read_csv_programs(path)
        if not progs:
            continue
        extra.append((os.path.relpath(path, r"D:\tri-model-blitz"), progs))
    for name, progs in extra:
        nfiles += 1
        nbetter = neq = 0
        for pid, prog in progs.items():
            if pid not in puz or len(prog) > zl[pid] + 2:
                continue
            ok, msg, n = simulate(puz[pid], prog)
            if not ok:
                continue
            vs = value_set(puz[pid], prog)
            if vs not in pool[pid] or pool[pid][vs][0] > n:
                pool[pid][vs] = (n, name, prog)
            if n < best[pid][0]:
                best[pid] = (n, name, prog)
                nbetter += 1
            elif n == zl[pid]:
                neq += 1
        if nbetter:
            print(f"{name}: better-than-current-best on {nbetter} puzzles")
    print("files scanned", nfiles)
    tot = sum(b[0] for b in best.values())
    print("merged min total", tot, "saving", sum(zl.values()) - tot)
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    write_submission(os.path.join(ROOT, "data", "merged_min.csv"), {p: best[p][2] for p in order}, order)
    with open(os.path.join(ROOT, "data", "headroom.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "n_start", "n_targets", "lb", "limit_bits", "zik", "yes", "best", "best_src",
                    "slack", "peak_live", "n_alt_le_best1"])
        for pid in order:
            p = puz[pid]
            lb = len([t for t in p["targets"] if t not in p["start"]])
            ylen = len(yes[pid]) if pid in yes and simulate(p, yes[pid])[0] else -1
            nalt = sum(1 for v in pool[pid].values() if v[0] <= best[pid][0] + 1)
            w.writerow([pid, len(p["start"]), len(p["targets"]), lb, p["limit"].bit_length(), zl[pid], ylen,
                        best[pid][0], best[pid][1], best[pid][0] - lb, peak_live(p, best[pid][2]), nalt])
    with open(os.path.join(ROOT, "data", "alt_pool.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "len", "src", "program"])
        for pid in order:
            for vs, (n, src, prog) in sorted(pool[pid].items(), key=lambda kv: kv[1][0]):
                w.writerow([pid, n, src, json.dumps(prog, separators=(",", ":"))])
    print("done")


if __name__ == "__main__":
    main()
