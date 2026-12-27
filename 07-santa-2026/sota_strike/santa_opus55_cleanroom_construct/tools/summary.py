"""Summaries for the README: savings by source (admission ledger), by stage family, and remat/constructor stats."""
import collections
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from pool import ROOT  # noqa: E402

FAMILY = {
    "t0": "probe: vendor gcg main, 120 s",
    "rtest": "probe: cool smoke tests", "rtest3": "probe: first remat win",
    "c1": "cool 3 s, 1 cycle, top 720 by gap",
    "c2": "cool 25 s x 5 cycles, wall puzzles",
    "c3": "fresh 30 s (small) + cool 25 s (large non-wall)",
    "c4": "cool 25 s, large non-wall (native)",
    "c5": "fresh + 120 s, largest wall puzzles (stopped)",
    "c6": "cool 25 s, large non-wall, 2nd pass",
    "c7": "fresh + 60 s, lengths 130-199",
    "c8": "cool 25 s / fresh 30 s / fresh + 60 s mix",
    "h2h": "head-to-head seed vs fresh, 12 puzzles",
    "fresh": "first constructor + cooling test",
    "fw1": "fresh + 60 s, mid wall puzzles (test)", "fw2": "fresh + 120 s (test, killed by WSL restart)",
    "wrep1": "cool + register repair walk (test)", "wtri1": "triwalk on wall puzzles (test)",
    "x01": "xcone + remat, 12 largest", "w1": "cool 3 s passes, wall puzzles",
    "w2": "cool 3 s passes, wall puzzles", "w3": "cool 6 s x 3 cold cycles, wall puzzles",
    "w4": "cool 6 s x 3 cold cycles, wall puzzles, 2nd pass", "c9": "fresh 30 s, small non-wall puzzles",
    "sp1": "two-phase stitch (test)", "sq1": "half-puzzle cooling + union (test)",
}


def fam(src):
    k = src.split("_")[0]
    return k


def main():
    rows = list(csv.DictReader(open(os.path.join(ROOT, "pool", "admissions.csv"))))
    by = collections.OrderedDict()
    for r in rows:
        k = fam(r["source"])
        d = by.setdefault(k, [0, 0, set()])
        d[0] += 1
        d[1] += int(r["old_len"]) - int(r["new_len"])
        d[2].add(r["id"])
    print("| Source | Admissions | Instructions saved | Puzzles |")
    print("|---|---:|---:|---:|")
    tot = 0
    for k, (n, g, ids) in by.items():
        tot += g
        print(f"| `{k}` ({FAMILY.get(k, '')}) | {n} | {g} | {len(ids)} |")
    print(f"| total | {len(rows)} | {tot} | {len(set(r['id'] for r in rows))} |")
    # epochs by engine
    eng = collections.defaultdict(lambda: [0, 0.0, 0, 0])
    for line in open(os.path.join(ROOT, "logs", "epochs.jsonl")):
        e = json.loads(line)
        x = eng[e["engine"]]
        x[0] += 1
        x[1] += e["elapsed"] * e["workers"]
        x[2] += e["saved"]
        x[3] += e["rows"]
    print()
    print("| Engine | Epochs | Puzzle jobs | Worker-hours | Saved at admission | Saved per worker-hour |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, (n, ws, g, r) in eng.items():
        print(f"| {k} | {n} | {r} | {ws / 3600:.2f} | {g} | {g / max(1e-9, ws / 3600):.0f} |")


if __name__ == "__main__":
    main()


def per_size():
    sys.path.insert(0, os.path.dirname(__file__))
    from pool import Pool, SEED, read_csv_progs, public_lengths
    p = Pool()
    seed = read_csv_progs(SEED)
    pub = public_lengths()
    import epoch
    B = collections.OrderedDict()
    for lo, hi in [(0, 59), (60, 99), (100, 129), (130, 199), (200, 249), (250, 400)]:
        B[(lo, hi)] = [0, 0, 0, 0, 0, 0]
    for pid in p.order:
        s = len(seed[pid])
        for (lo, hi), v in B.items():
            if lo <= s <= hi:
                v[0] += 1; v[1] += s; v[2] += p.length(pid); v[3] += pub[pid][0]
                v[4] += p.length(pid) < s
                v[5] += epoch.peak_of(p.progs[pid]) >= 47
    print("| Seed length | Puzzles | Seed | Now | Saved | Improved rows | At 48-reg wall now | Public (zikuanqi) | Gap left |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (lo, hi), v in B.items():
        print(f"| {lo}-{hi} | {v[0]} | {v[1]} | {v[2]} | {v[1] - v[2]} | {v[4]} | {v[5]} | {v[3]} | {v[2] - v[3]} |")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "size":
    per_size()
