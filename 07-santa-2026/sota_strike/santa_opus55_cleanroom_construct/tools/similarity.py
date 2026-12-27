"""Value-set Jaccard similarity vs the public zikuanqi programs: seed vs current pool (analysis only)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pool import Pool, SEED, PUBLIC_REFS, read_csv_progs

def vset(puz, prog):
    regs = [None] * 48
    for k, x in enumerate(puz["start"]):
        regs[k] = x
    out = set()
    for op, a, b, d in prog:
        x, y = regs[a], regs[b]
        r = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
        regs[d] = r
        out.add(r)
    return out

p = Pool(); seed = read_csv_progs(SEED); zik = read_csv_progs(PUBLIC_REFS["zikuanqi"])
rows = []
for pid in p.order:
    Z = vset(p.puz[pid], zik[pid]); S = vset(p.puz[pid], seed[pid]); N = vset(p.puz[pid], p.progs[pid])
    js = len(S & Z) / max(1, len(S | Z)); jn = len(N & Z) / max(1, len(N | Z)); jsn = len(S & N) / max(1, len(S | N))
    rows.append((pid, len(seed[pid]), len(p.progs[pid]), js, jn, jsn))
big = [r for r in rows if r[1] >= 100]
ch = [r for r in rows if r[2] < r[1]]
print("all: seed-vs-zik %.3f  now-vs-zik %.3f" % (sum(r[3] for r in rows) / len(rows), sum(r[4] for r in rows) / len(rows)))
print("len>=100: seed-vs-zik %.3f  now-vs-zik %.3f  (rows %d)" % (sum(r[3] for r in big) / len(big), sum(r[4] for r in big) / len(big), len(big)))
print("changed rows (%d): seed-vs-zik %.3f  now-vs-zik %.3f  now-vs-seed %.3f" % (len(ch), sum(r[3] for r in ch) / len(ch), sum(r[4] for r in ch) / len(ch), sum(r[5] for r in ch) / len(ch)))
print("rows >0.5 vs zik: seed %d now %d" % (sum(r[3] > 0.5 for r in rows), sum(r[4] > 0.5 for r in rows)))
up = sorted(ch, key=lambda r: -(r[4] - r[3]))[:5]
print("largest increases (id, seed len, now len, seed-zik, now-zik):")
for r in up:
    print("  %s %d %d %.3f %.3f" % r[:5])
