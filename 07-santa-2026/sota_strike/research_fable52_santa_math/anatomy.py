import sys, math, json, collections
from elflib import *
PZ = load_puzzles(); SUB = load_sub()
def anatomy(pid, show=8):
    P = PZ[pid]; prog = SUB[pid]; der, order = ssa(P, prog)
    S = set(P["starts"]); T = set(P["targets"])
    fan = collections.Counter()
    for v, (op, a, b) in der.items():
        fan[a] += 1; fan[b] += 1
    def fmt(v):
        tag = "S" if v in S else ("T" if v in T else "")
        return f"{tag}{bits(v):.0f}b/f{fan[v]}"
    def expr(v, depth):
        if v in S or depth == 0 or v not in der: return fmt(v)
        op, a, b = der[v]
        # stop expanding shared values (fan>=2) below the root
        ea = expr(a, depth - 1) if fan[a] == 1 else fmt(a)
        eb = expr(b, depth - 1) if fan[b] == 1 else fmt(b)
        return f"({ea} {op} {eb})[{bits(v):.0f}b]"
    print(pid, "len", len(prog), "m", len(T), "Lbits %.1f" % math.log2(P["limit"]))
    shapes = collections.Counter()
    priv_sizes = []
    for t in sorted(T):
        if t not in der: continue
        # private cone = values reachable through fan-1 edges
        st = [t]; cnt = 0; leaves = []
        while st:
            v = st.pop(); cnt += 1
            op, a, b = der[v]
            for x in (a, b):
                if x in der and fan[x] == 1 and x not in T: st.append(x)
                else: leaves.append(x)
        priv_sizes.append(cnt)
        shapes[(cnt, len(leaves))] += 1
    for t in sorted(T)[:show]:
        if t in der: print("  ", expr(t, 6))
    print("  private-cone sizes (ops incl. target):", sorted(priv_sizes), "sum", sum(priv_sizes), "avg %.2f" % (sum(priv_sizes) / len(priv_sizes)))
    nshared = len(der) - sum(priv_sizes)
    print("  shared (fan>=2 or target-used) values:", nshared, " => ops/target: private %.2f shared %.2f" % (sum(priv_sizes) / len(T), nshared / len(T)))
    # shared layer by bits
    sh = [v for v in der if not (fan[v] == 1 and v not in T) and v not in T]
    hist = collections.Counter(int(bits(v) // 5) * 5 for v in sh)
    print("  shared layer bit histogram (5b bins):", dict(sorted(hist.items())))
    opsh = collections.Counter(der[v][0] for v in sh)
    print("  shared layer ops:", dict(opsh))
    return priv_sizes, nshared
for pid in sys.argv[1:]:
    anatomy(pid)
