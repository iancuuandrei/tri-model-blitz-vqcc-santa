"""Exhaustive census of ONE new shared helper w around a finished program (all other operands already present).

For every absent value w and every pair (b,c) of present values with b?c = w, either w can be built from (b,c) (one instruction)
or, once w exists, b can be rebuilt from (w,c) or c from (w,b). So w can serve k present values only if it has >= k+1 pairs
(or k pairs when w is built another way, e.g. as a multiply-add p*q +/- r).
Every coincidence of two pairs is either implied by sharing that the program already has (b1 = b2 +/- h with h present, ...) or accidental.
Accidental coincidences are compared with a uniform null model in 1/8-octave bins. Net saving is evaluated exactly by re-deriving readers.
"""
import json, math, sys, time
sys.setrecursionlimit(5000)
from collections import defaultdict, Counter
from itertools import combinations
from referee import PUZ, A12, IDS, ROOT, OPUS, replay, table, P

def pairs_of(vals, L):
    vs = sorted(vals); out = defaultdict(list); V = set(vals)
    for i, x in enumerate(vs):
        for y in vs[i:]:                              # y >= x
            if x + y <= L: out[x + y].append(('+', y, x))
            if y > x: out[y - x].append(('-', y, x))
            if x > 1:
                if x * y <= L: out[x * y].append(('*', y, x))
                if y % x == 0 and y > x: out[y // x].append(('/', y, x))
    return {w: q for w, q in out.items() if w not in V and w > 1}, V

def implied(p1, p2, V):
    """True when p1 and p2 give the same w only because the program already relates their members through a present value."""
    (o1, a, b), (o2, c, d) = p1, p2; add = '+-'
    def rel(x, y): return x == y or abs(x - y) in V
    def rat(x, y): return x == y or (x % y == 0 and x // y in V) or (y % x == 0 and y // x in V)
    if o1 in add and o2 in add:
        if o1 == o2 == '+': return rel(a, c) or rel(a, d)
        if o1 == o2 == '-': return rel(a, c) or rel(b, d) or (a + d) in V
        if o1 == '-': (a, b), (c, d) = (c, d), (a, b) # now a+b = c-d
        return rel(c, a) or rel(c, b) or (a + d) in V or (b + d) in V
    if o1 in '*/' and o2 in '*/':
        if o1 == o2 == '*': return rat(a, c) or rat(a, d)
        if o1 == o2 == '/': return rat(a, c) or rat(b, d)
        if o1 == '/': (a, b), (c, d) = (c, d), (a, b) # now a*b = c/d
        return rat(c, a) or rat(c, b) or (a * d) in V or (b * d) in V
    if o1 in '*/': (o1, a, b), (o2, c, d) = p2, p1    # now an additive pair (a,b) and a multiplicative pair (c,d)
    if o2 == '*':                                     # a +/- b = c*d through c*(a/c +/- b/c)
        return any(k > 1 and a % k == 0 and b % k == 0 and a // k in V and b // k in V for k in (c, d))
    return (a * d) in V and (b * d) in V              # a +/- b = c/d

def study(p, prog):
    g = replay(p, prog); s = g['s']; val = g['values']; T = set(p.targets); S = set(p.starts)
    first = {}; par = {}; readers = defaultdict(set)
    for i, v in enumerate(val):
        if v in first: continue
        first[v] = i
        if i >= s: par[v] = tuple(val[x] for x in g['parents'][i])
    for v, q in par.items():
        for x in q: readers[x].add(v)
    order = {v: k for k, v in enumerate(first)}
    M, V = pairs_of(first, p.limit)
    anc = {}
    for v in first: anc[v] = frozenset() if v in S else frozenset({v}).union(*(anc[x] for x in par[v]))
    inV = Counter()                                   # derivations of present values from present values that avoid cycles
    alt = defaultdict(list)
    vs = sorted(first)
    for i, x in enumerate(vs):
        for y in vs[i:]:
            res = [(x + y, '+')] + ([(y - x, '-')] if y > x else []) + ([(x * y, '*')] if x > 1 else []) + ([(y // x, '/')] if x > 1 and y % x == 0 else [])
            for z, o in res:
                if z in par and z not in anc[x] and z not in anc[y] and set((x, y)) != set(par[z]): alt[z].append((x, y))
    # ---- coincidences against the null model ----
    fine = Counter(); fineT = defaultdict(Counter); rows = defaultdict(lambda: [0] * 7)   # entries, coincidences, implied, accidental, then the same for two distinct outputs
    for w, q in M.items():
        b = int(8 * math.log2(w)); fine[b] += len(q); o = b // 8; rows[o][0] += len(q)
        for r in q:
            for t in set(r[1:]) & T: fineT[b][t] += 1
        if len(q) > 1:
            for p1, p2 in combinations(q, 2):
                imp = implied(p1, p2, V); rows[o][1] += 1; rows[o][2 if imp else 3] += 1
                t1, t2 = set(p1[1:]) & T, set(p2[1:]) & T
                if t1 and t2 and len(t1 | t2) >= 2: rows[o][4] += 1; rows[o][5 if imp else 6] += 1
    expect = defaultdict(float); expectT = defaultdict(float)
    for b, c in fine.items():
        size = max(1.0, 2 ** ((b + 1) / 8) - 2 ** (b / 8)); expect[b // 8] += c * (c - 1) / 2 / size
        q = fineT[b]; tot = sum(q.values()); expectT[b // 8] += (tot * tot - sum(x * x for x in q.values())) / 2 / size
    # ---- exact saving of each helper with at least two pairs ----
    fixed = T | S
    def saving(w, derive, cost, banned, base):         # base: present values that the construction of w rests on
        opts = defaultdict(list)
        for o, b, c in M[w]:
            if (o, b, c) == derive: continue
            for z, q in ((b, c), (c, b)):
                if z in par and z not in banned and z not in anc[q] and z != q: opts[z].append(q)
        now = {}                                      # readers that got another derivation
        cand = sorted({x for z in opts for x in par[z] if x not in fixed}, key=lambda x: -order[x])
        for u in cand:
            if u in banned: continue
            plan = {}
            for z in readers[u]:
                if u not in now.get(z, par[z]): continue
                q = next((q for q in opts.get(z, ()) if q != u), None)
                if q is not None: plan[z] = (w, q); continue
                a2 = next((k for k in alt[z] if u not in k), None)
                if a2 is None: plan = None; break
                plan[z] = a2
            if plan and any(w in k for k in plan.values()): now.update(plan)
        if not now: return -cost, 0
        need = set(); stack = list(T - S)             # what the outputs still require
        while stack:
            x = stack.pop()
            if x in need or x in S: continue
            if x == w: need.add(w); stack.extend(k for k in base if k in par); continue
            if x not in par: continue
            need.add(x); stack.extend(now.get(x, par[x]))
        if w not in need: return -cost, 0
        net = len(par) - (len(need) - 1) - cost
        if net >= 0:                                  # a saving only counts for a graph without cycles
            state = {}
            def ok(x):
                if x in S: return True
                if state.get(x) == 2: return True
                if state.get(x) == 1: return False
                state[x] = 1
                if not all(ok(k) for k in (base if x == w else now.get(x, par[x]))): return False
                state[x] = 2; return True
            if not all(ok(t) for t in T): return -cost, 0
        return net, sum(1 for z, k in now.items() if w in k and z in need)
    nets = Counter(); netsMA = Counter(); top = (-9, None); outs2 = 0; tested = 0
    for w, q in M.items():
        if len(q) < 2: continue
        tested += 1; bestw = (-9, 0)
        for d in q[:12]: bestw = max(bestw, saving(w, d, 1, anc[d[1]] | anc[d[2]], d[1:]))
        nets[bestw[0]] += 1
        # the same helper built as a fresh multiply-add  w = m +/- r, m = p*q absent, r present
        ma = None; tries = 0
        for r in vs:
            for m in ((w - r) if w > r else 0, w + r):
                if m > 1 and m in M:
                    d = next((k for k in M[m] if k[0] == '*'), None)
                    if d: tries += 1; ma = max(ma or (-9, 0), saving(w, None, 2, anc[d[1]] | anc[d[2]] | anc[r], (d[1], d[2], r)))
            if tries >= 16: break
        if ma: netsMA[ma[0]] += 1; bestw = max(bestw, ma)
        if bestw[0] > top[0]: top = (bestw[0], dict(value=w, readers_moved=bestw[1], pairs=[list(z) for z in q[:4]]))
    big = [o for o in rows if o >= 24]
    return dict(id=p.id, length=len(prog), present_values=len(first), absent_one_op_values=len(M), helpers_with_two_or_more_pairs=tested, best_net_saving=top[0], best_helper=top[1],
                net_saving_one_op={str(k): v for k, v in sorted(nets.items())}, net_saving_fresh_multiply_add={str(k): v for k, v in sorted(netsMA.items())},
                accidental_ge_2p24=sum(rows[o][3] for o in big), implied_ge_2p24=sum(rows[o][2] for o in big), expected_ge_2p24=sum(expect[o] for o in big),
                accidental_two_outputs=sum(r[6] for r in rows.values()), implied_two_outputs=sum(r[5] for r in rows.values()), expected_two_outputs=sum(expectT.values()),
                accidental_lt_2p24=sum(r[3] for o, r in rows.items() if o < 24), expected_lt_2p24=sum(v for o, v in expect.items() if o < 24),
                octaves=[[o, *rows[o], round(expect[o], 6), round(expectT[o], 9)] for o in sorted(rows)],
                octave_columns=['log2', 'pairs', 'coincidences', 'implied', 'accidental', 'two_output_coincidences', 'two_output_implied', 'two_output_accidental', 'expected_accidental', 'expected_two_output'])

if __name__ == '__main__':
    ids = sys.argv[2:] or IDS; res = []
    if sys.argv[2:]:                                   # hold-out programs come from the read-only frontier file
        inp = json.loads((ROOT / 'inputs.json').read_text(encoding='utf-8-sig')); pz = table(inp[0]['path']); pr = table(inp[2]['path'])
    for i in ids:
        t = time.process_time()
        p, prog = (P(pz[i]), json.loads(pr[i]['program'])) if sys.argv[2:] else (PUZ[i], A12[i])
        r = study(p, prog); r['cpu_s'] = round(time.process_time() - t, 2); res.append(r)
        print({k: v for k, v in r.items() if k not in ('octaves', 'octave_columns', 'best_helper')}, flush=True)
    (OPUS / 'out' / (sys.argv[1] + '.json')).write_text(json.dumps(res, indent=1) + '\n', encoding='utf8', newline='\n')
