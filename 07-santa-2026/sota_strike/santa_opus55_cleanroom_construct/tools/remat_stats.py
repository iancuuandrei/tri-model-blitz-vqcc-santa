"""Count pool programs that compute some value more than once (rematerialisation) and the instructions involved."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pool import Pool, SEED, read_csv_progs

def dups(puz, prog):
    regs = [None] * 48
    for k, v in enumerate(puz["start"]):
        regs[k] = v
    seen = set(puz["start"]); extra = 0
    for op, a, b, d in prog:
        x, y = regs[a], regs[b]
        r = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
        regs[d] = r
        if r in seen:
            extra += 1
        seen.add(r)
    return extra

if __name__ == "__main__":
    p = Pool(sys.argv[1]) if len(sys.argv) > 1 else Pool()
    seed = read_csv_progs(SEED)
    n = 0; tot = 0; rows = []
    for pid in p.order:
        e = dups(p.puz[pid], p.progs[pid])
        if e:
            n += 1; tot += e; rows.append((pid, len(p.progs[pid]), e, len(seed[pid])))
    print(f"programs with recomputed values: {n}, recomputations: {tot}")
    for r in rows:
        print("  %s len %d recomputed %d (seed %d)" % r)
