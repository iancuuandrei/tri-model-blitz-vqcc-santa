import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from common import *
P = load_puzzles(); C = json.load(open(WS + r"\out\cats.json"))
B = load_sub(WS + r"\out\donor_min.csv")
res = {}
for pid, (s, t, L) in P.items():
    if C[pid] != 'tiny': continue
    need = set(t) - set(s)
    start = frozenset(s)
    best_len = len(B[pid])
    # IDDFS over value sets (no overwrites needed for tiny cases)
    found = None
    from collections import deque
    frontier = {start: []}
    for depth in range(best_len):
        if any(need <= set(st) for st in frontier):
            found = [v for st, v in frontier.items() if need <= set(st)][0]; break
        nxt = {}
        for st, path in frontier.items():
            vals = sorted(st)
            for i, a in enumerate(vals):
                for b in vals[i:]:
                    hi, lo = max(a, b), min(a, b)
                    for op, v in (('+', hi + lo), ('*', hi * lo), ('-', hi - lo), ('/', hi // lo if hi % lo == 0 else 0)):
                        if 1 <= v <= L and v not in st:
                            ns = st | {v}
                            if ns not in nxt: nxt[ns] = path + [(op, hi, lo, v)]
        frontier = nxt
        if len(frontier) > 3_000_000: break
    if found is not None and len(found) < best_len:
        # convert to register program
        reg = {v: i for i, v in enumerate(s)}; prog = []; nr = len(s)
        for op, a, b, v in found:
            prog.append([op, reg[a], reg[b], nr]); reg[v] = nr; nr += 1
        assert check(P[pid], prog)
        res[pid] = prog
    print(pid, "donor", best_len, "exact", len(found) if found is not None else None)
S = dict(B); S.update(res)
write_sub(WS + r"\out\lns_tiny.csv", P, S)
print("improved", len(res))
