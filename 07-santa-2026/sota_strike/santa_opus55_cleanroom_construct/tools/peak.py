"""Peak live registers of each pool program (a value is live from its write until its last read)."""
import os, sys, csv
sys.path.insert(0, os.path.dirname(__file__))
from pool import Pool, public_lengths

def peak(puz, prog):
    n = len(prog); k = len(puz["start"])
    # register-level liveness: a register is live if its current content is read later before being overwritten
    live_until = {}
    last_read = [-1] * 48
    # backward pass over register reads/writes
    need = [False] * 48
    pk = 0
    for i in range(n - 1, -1, -1):
        op, a, b, d = prog[i]
        need[d] = False
        need[a] = True; need[b] = True
        pk = max(pk, sum(need) + (0 if need[d] else 0))
    return pk

if __name__ == "__main__":
    p = Pool(); pub = public_lengths()
    rows = []
    for pid in p.order:
        pr = p.progs[pid]
        # count registers live at each step (before the write) via backward liveness
        n = len(pr); need = [False] * 48; mx = 0
        for i in range(n - 1, -1, -1):
            op, a, b, d = pr[i]
            # live after step i = need (before update); live during step i = need without d plus a,b
            need[d] = False
            need[a] = True; need[b] = True
            mx = max(mx, sum(need) + 1)   # +1 for the destination being written
        rows.append((pid, len(pr), pub[pid][1], len(pr) - pub[pid][1], min(mx, 48)))
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "peak.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "len", "pub", "gap", "peak"]); w.writerows(rows)
    wall = [r for r in rows if r[4] >= 47]
    print("at wall (peak>=47):", len(wall), "gap", sum(r[3] for r in wall))
    nw = [r for r in rows if r[4] < 47 and r[1] >= 130]
    print("len>=130 not at wall:", len(nw), "gap", sum(r[3] for r in nw))
    sm = [r for r in rows if r[4] < 47 and r[1] < 130]
    print("len<130 not at wall:", len(sm), "gap", sum(r[3] for r in sm))
