import sys, math, json, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
rows = json.load(open("puzzle_table.json"))
def dissect(pid, verbose=True):
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog)
    S = set(P["starts"]); T = set(P["targets"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items():
        fan[a] += 1
        if b != a: fan[b] += 1
    # cones
    cone = {}
    def get_cone(t):
        seen = set(); st = [t]
        while st:
            v = st.pop()
            if v in seen or v in S: continue
            seen.add(v); op, a, b = der[v]; st += [a, b]
        return seen
    for t in T:
        if t in der: cone[t] = get_cone(t)
    use = collections.Counter()
    for t, c in cone.items():
        for v in c: use[v] += 1
    nvals = len(der)
    private = [v for v in der if use[v] == 1]
    shared = [v for v in der if use[v] >= 2]
    dead = [v for v in der if use[v] == 0]
    opc = collections.Counter(op for op, a, b in der.values())
    # per-op operand classes: both operands "old shared/pool" vs chain
    # bit histogram of non-target values
    hist = collections.Counter(int(bits(v) // 10) * 10 for v in der if v not in T)
    histfan = collections.defaultdict(list)
    for v in der:
        if v not in T: histfan[int(bits(v) // 10) * 10].append(fan[v])
    tfan = [fan[t] for t in T]
    res = dict(id=pid, len=len(prog), nvals=nvals, m=len(T), private=len(private), shared=len(shared), dead=len(dead),
               ops=dict(opc), hist=dict(sorted(hist.items())),
               avgfan={k: round(sum(v) / len(v), 2) for k, v in sorted(histfan.items())},
               target_fan_avg=round(sum(tfan) / len(tfan), 2), targets_used_as_operand=sum(1 for f in tfan if f > 0),
               fan1=sum(1 for v in der if fan[v] == 1 and v not in T), fan0nt=sum(1 for v in der if fan[v] == 0 and v not in T),
               fan2p=sum(1 for v in der if fan[v] >= 2 and v not in T))
    if verbose:
        print(json.dumps(res))
    return res
if __name__ == "__main__":
    for pid in sys.argv[1:]:
        dissect(pid)
