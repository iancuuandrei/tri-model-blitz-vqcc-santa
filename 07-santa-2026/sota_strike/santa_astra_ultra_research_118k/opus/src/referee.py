"""Independent replay of register programs (no code shared with the C++ engine). Reads the cohort files, writes nothing."""
import csv, json, math
from pathlib import Path
OPUS = Path(__file__).resolve().parents[1]
ROOT = OPUS.parent
IDS = (ROOT / 'cohort.txt').read_text().split()

def table(path):
    with open(path, encoding='utf-8-sig', newline='') as f: return {r['id']: r for r in csv.DictReader(f)}
class P:
    def __init__(s, r):
        s.id = r['id']; s.starts = json.loads(r['starting_values']); s.targets = json.loads(r['targets']); s.limit = int(r['value_limit']); s.k = int(r['registers'])
PUZ = {i: P(r) for i, r in table(ROOT / 'data' / 'cohort.csv').items()}
A12 = {i: json.loads(r['program']) for i, r in table(ROOT / 'data' / 'A12.csv').items()}
B12 = {i: json.loads(r['program']) for i, r in table(ROOT / 'data' / 'B12.csv').items()}

def replay(p, prog):
    """Raises on any illegal step. Returns values, graph, coverage and the liveness peak."""
    s = len(p.starts); reg = [None] * p.k; val = list(p.starts); par = [None] * s; op = [None] * s
    for i in range(s): reg[i] = i
    for t, (o, a, b, d) in enumerate(prog):
        for r in (a, b, d):
            if type(r) is not int or not 0 <= r < p.k: raise ValueError((p.id, t, 'register', r))
        x, y = reg[a], reg[b]                       # both operands are read before the write
        if x is None or y is None: raise ValueError((p.id, t, 'empty register'))
        u, v = val[x], val[y]
        if o == '+': z = u + v
        elif o == '-': z = u - v
        elif o == '*': z = u * v
        elif o == '/':
            if u % v: raise ValueError((p.id, t, 'inexact'))
            z = u // v
        else: raise ValueError((p.id, t, o))
        if not 0 < z <= p.limit: raise ValueError((p.id, t, 'range', z))
        reg[d] = len(val); val.append(z); par.append((x, y)); op.append(o)
    n = len(val); last = [-1] * n
    for i in range(s, n):
        for x in par[i]: last[x] = i
    live = {i for i in range(s) if last[i] >= 0}; peak = len(live)
    for i in range(s, n):
        peak = max(peak, len(live)); live -= {x for x in par[i] if last[x] == i}; peak = max(peak, len(live) + 1)
        if last[i] > i: live.add(i)
    seen = set(val); T = set(p.targets)
    return dict(length=len(prog), values=val, parents=par, ops=op, s=s, peak=peak, covered=len(T & seen), missing=sorted(T - seen), complete=T <= seen)

def shared(p, g):
    """Non-start, non-output values read by at least two instructions; and all non-start, non-output values."""
    rd = {}
    for i in range(g['s'], len(g['values'])):
        for x in set(g['parents'][i]): rd.setdefault(g['values'][x], set()).add(i)
    skip = set(p.targets) | set(p.starts); inner = {v for v in g['values'][g['s']:] if v not in skip}
    return {v for v in inner if len(rd.get(v, ())) >= 2}, inner

def role(p, g):
    """How shared values are read: factor or additive slot, and multiply-add helpers (a*b +/- c with the product used once)."""
    use = [0] * len(g['values'])
    for q in g['parents'][g['s']:]:
        for x in set(q): use[x] += 1
    ma = 0
    for i in range(g['s'], len(g['values'])):
        if g['ops'][i] in '+-' and use[i] >= 2 and any(g['ops'][x] == '*' and use[x] == 1 for x in g['parents'][i] if x >= g['s']): ma += 1
    return ma
if __name__ == '__main__':
    for i in IDS:
        for name, pr in (('A', A12), ('B', B12)):
            g = replay(PUZ[i], pr[i]); sh, inner = shared(PUZ[i], g)
            print(i, name, g['length'], 'peak', g['peak'], 'complete', g['complete'], 'inner', len(inner), 'shared', len(sh), 'shared mul-add', role(PUZ[i], g))
