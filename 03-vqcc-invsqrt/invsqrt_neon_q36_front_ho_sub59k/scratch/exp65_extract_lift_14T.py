"""1. Extract the EXACT 14.000-T optimal policy for LIFT_ADD (L=9, C=3 -> -0.25 T vs 14.25 T!)
2. Also solve L=11, C=5 (DIV1 j=8) and L=12, C=5 (DIV1 j=7) in exact adaptive MDP!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import invsqrt_fc_narrow as NW
from core import Tape, plus

def solve_mdp_with_policy(L, C, max_pend=None, max_iters=60):
    if max_pend is None:
        max_pend = min(L, 5 if L >= 10 else L)
    def auto_repay(pres, pend):
        can_pay = 1 | ((pres << 1) & ((1 << L) - 1))
        return pend & ~can_pay
    pres_list = []
    def gen_pres(idx, cnt, mask):
        if idx == L: pres_list.append(mask); return
        gen_pres(idx + 1, cnt, mask)
        if cnt < C: gen_pres(idx + 1, cnt + 1, mask | (1 << idx))
    gen_pres(0, 0, 0)
    states1 = []
    for pres in pres_list:
        avail = ((1 << L) - 1) & ~(pres | 1 | ((pres << 1) & ((1 << L) - 1)))
        bits = [i for i in range(L) if (avail >> i) & 1]
        def gen_sub(idx, cnt, m):
            if idx == len(bits): states1.append((pres, m)); return
            gen_sub(idx + 1, cnt, m)
            if cnt < max_pend: gen_sub(idx + 1, cnt + 1, m | (1 << bits[idx]))
        gen_sub(0, 0, 0)
    INF = 1e9
    V1 = {st: INF for st in states1}; P1 = {}
    V1[(0, 0)] = 0.0; P1[(0, 0)] = ("DONE",)
    states1.sort(key=lambda s: (s[1].bit_count(), s[0].bit_count()))
    for _ in range(max_iters):
        md = 0.0
        for st in states1:
            pres, pend = st
            if pres == 0 and pend == 0: continue
            best = V1[st]; act = P1.get(st)
            pc = pres.bit_count()
            m = pres
            while m:
                lsb = m & -m; k = lsb.bit_length() - 1; m ^= lsb
                if k == 0 or ((pres >> (k - 1)) & 1):
                    v = V1.get((pres ^ lsb, pend), INF)
                    if v < best - 1e-12: best = v; act = ("remove", k + 1)
                np = pres ^ lsb
                v0 = V1.get((np, pend), INF)
                p1 = auto_repay(np, pend | lsb)
                v1 = V1.get((np, p1), INF)
                vg = 0.5 * (v0 + v1)
                if vg < best - 1e-12: best = vg; act = ("ghost", k + 1)
            if pc < C and pend:
                top_b = pend.bit_length() - 1
                can_pl = (1 | ((pres << 1) & ((1 << L) - 1))) & ~pres & ((1 << top_b) - 1)
                m = can_pl
                while m:
                    lsb = m & -m; k = lsb.bit_length() - 1; m ^= lsb
                    np = pres | lsb; npend = auto_repay(np, pend)
                    v = 1.0 + V1.get((np, npend), INF)
                    if v < best - 1e-12: best = v; act = ("place", k + 1)
            if best < V1[st] - 1e-12:
                md = max(md, V1[st] - best); V1[st] = best; P1[st] = act
        if md < 1e-11: break

    V0 = {st: INF for st in states1}; P0 = {}
    top_bit = 1 << (L - 1)
    for st in states1:
        if st[0] & top_bit:
            V0[st] = 1.0 + V1[st]; P0[st] = ("top",)
    for _ in range(max_iters):
        md = 0.0
        for st in states1:
            pres, pend = st
            if pres & top_bit: continue
            best = V0[st]; act = P0.get(st)
            pc = pres.bit_count()
            m = pres
            while m:
                lsb = m & -m; k = lsb.bit_length() - 1; m ^= lsb
                if k == 0 or ((pres >> (k - 1)) & 1):
                    v = V0.get((pres ^ lsb, pend), INF)
                    if v < best - 1e-12: best = v; act = ("remove", k + 1)
                np = pres ^ lsb
                v0 = V0.get((np, pend), INF)
                p1 = auto_repay(np, pend | lsb)
                v1 = V0.get((np, p1), INF)
                vg = 0.5 * (v0 + v1)
                if vg < best - 1e-12: best = vg; act = ("ghost", k + 1)
            if pc < C:
                can_pl = (1 | ((pres << 1) & ((1 << L) - 1))) & ~pres
                m = can_pl
                while m:
                    lsb = m & -m; k = lsb.bit_length() - 1; m ^= lsb
                    np = pres | lsb; npend = auto_repay(np, pend)
                    v = 1.0 + V0.get((np, npend), INF)
                    if v < best - 1e-12: best = v; act = ("place", k + 1)
            if best < V0[st] - 1e-12:
                md = max(md, V0[st] - best); V0[st] = best; P0[st] = act
        if md < 1e-11: break
    return V0[(0, 0)], P0, P1, V0, V1

# 1. Print exact policy tree for L=9, C=3 (LIFT_ADD)!
v93, P0, P1, V0, V1 = solve_mdp_with_policy(9, 3)
print(f"=== L=9, C=3 (LIFT_ADD): EXACT OPT = {v93:.4f} (vs work_cr 14.2500) ===", flush=True)
def fmt_bits(m):
    return [i + 1 for i in range(15) if (m >> i) & 1]
def dump_tree(done, pres, pend, depth=0, seen=None):
    if seen is None: seen = set()
    indent = "  " * depth
    st = (pres, pend)
    act = (P1 if done else P0)[st]
    val = (V1 if done else V0)[st]
    if act[0] == "DONE":
        print(f"{indent}DONE (0.0)")
        return
    if act[0] == "top":
        print(f"{indent}TOP [pres={fmt_bits(pres)} pend={fmt_bits(pend)}] V={val:.4f}")
        dump_tree(1, pres, pend, depth)
        return
    print(f"{indent}{act[0]:6s} {act[1]:2d}  [pres={fmt_bits(pres)} pend={fmt_bits(pend)}] V={val:.4f}")
    k = act[1] - 1
    if act[0] == "place":
        np = pres | (1 << k)
        can_pay = 1 | ((np << 1) & ((1 << 9) - 1))
        dump_tree(done, np, pend & ~can_pay, depth)
    elif act[0] == "remove":
        dump_tree(done, pres ^ (1 << k), pend, depth)
    elif act[0] == "ghost":
        np = pres ^ (1 << k)
        can_pay = 1 | ((np << 1) & ((1 << 9) - 1))
        print(f"{indent}  -- if g{act[1]}==0:")
        dump_tree(done, np, pend, depth + 2)
        print(f"{indent}  -- if g{act[1]}==1:")
        dump_tree(done, np, (pend | (1 << k)) & ~can_pay, depth + 2)

dump_tree(0, 0, 0)

# 2. Check DIV1 j=8 (L=11, C=5) and DIV1 j=7 (L=12, C=5) with max_pend=4!
print("\n=== CHECKING DIV1 j=8 (L=11, C=5) AND DIV1 j=7 (L=12, C=5) ===", flush=True)
for L, C in [(11, 5), (12, 5)]:
    t0 = time.time()
    v, _, _, _, _ = solve_mdp_with_policy(L, C, max_pend=4, max_iters=40)
    n = L + 2
    c = Tape(36); c.tag("T")
    tgt = list(range(n)); src = list(range(n, min(2*n, 22)))
    if len(src) < n: src += [None] * (n - len(src))
    c.alloc(36 - 22 - C); i0 = len(c.ops)
    plus(c, src, tgt)
    cur = c.toffolis_exp(c.rev(c.ops[i0:]))
    print(f"  L={L} C={C}: work_cr={cur:.4f}, EXACT V*={v:.4f}, delta={v-cur:+.4f} ({time.time()-t0:.1f}s)", flush=True)
