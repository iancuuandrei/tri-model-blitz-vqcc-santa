"""FAST TARGETED CEGAR SYNTHESIS FOR 1-CARRY ZERO-RECOVER HO AND DIRECT RECOVER c1!!
Tests exact minimum AND-count of:
  1. b3 = T1 (6 inputs: c0, ln6, z0..z3) -> K=2,3
  2. T3 (7 inputs) and (b3, b2) jointly -> K=3,4,5
  3. c1 = b1 ^ c0 ALONE (7 inputs, NO forced Shannon split!) -> K=5,6,7 (immediate -1.5..-3.5 T off RECOVER!)
  4. Joint (b1, b2, b3) with boundary-seeded CEGAR -> K=6,7,8 (saves -5..-9 T via 1-CARRY ZERO-RECOVER HO!)
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from folded import correction
from pysat.solvers import Cadical195

h = correction()
d = np.load("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/tmp/root.npz")
P = np.unique(d['p'])
T_old = P >> 7; L = P & 127; ht = h[T_old + 2048]
N_reg = 2 * P + ht; L_new = (N_reg >> 1) & 127; T_new = N_reg >> 8
C_val = T_new - T_old; negC = (-C_val) & 15
c0 = C_val & 1; ln6 = (L_new >> 6) & 1
s_old = (T_old >> 11) & 1; s_new = (T_new >> 11) & 1
zo = [((T_old >> (10 - k)) & 1) ^ s_old for k in range(5)]
zn = [((T_new >> (10 - k)) & 1) ^ s_new for k in range(5)]

# Build UNIFIED 114-point care set (works on BOTH T_old and T_new!)
care = {}
for zarr in (zo, zn):
    for i in range(len(P)):
        idx = int(c0[i] | (ln6[i]<<1) | (zarr[0][i]<<2) | (zarr[1][i]<<3) | (zarr[2][i]<<4) | (zarr[3][i]<<5) | (zarr[4][i]<<6))
        val = (int((negC[i]>>1)&1), int((negC[i]>>2)&1), int((negC[i]>>3)&1), int((C_val[i]>>1)&1))
        if idx in care: assert care[idx] == val
        else: care[idx] = val

vnames = ["1", "c0", "ln6", "z0", "z1", "z2", "z3", "z4"]
def fmt_lin(vec, g_max, n_in):
    names = vnames[:1+n_in] + [f"t{i}" for i in range(g_max)]
    terms = [names[j] for j, b in enumerate(vec) if b]
    return " ^ ".join(terms) if terms else "0"

def synth(name, n_in, care_dict, out_names, Ks, timeout_per_k=25.0):
    care_xs = sorted(care_dict.keys())
    n_out = len(out_names)
    # Prioritize boundary points where adjacent inputs flip output!
    prio = []
    for x in care_xs:
        is_bnd = any((x ^ (1 << b)) in care_dict and care_dict[x ^ (1 << b)] != care_dict[x] for b in range(n_in))
        if is_bnd: prio.append(x)
    # Seed with up to 24 boundary points spread out
    if len(prio) > 24:
        seeds = [prio[int(i * (len(prio) - 1) / 23)] for i in range(24)]
    else:
        seeds = list(prio)

    for K in Ks:
        t0 = time.time()
        s = Cadical195()
        nxt = 1
        def newv():
            nonlocal nxt
            v = nxt; nxt += 1; return v
        L = [[newv() for _ in range(1 + n_in + g)] for g in range(K)]
        R = [[newv() for _ in range(1 + n_in + g)] for g in range(K)]
        O = [[newv() for _ in range(1 + n_in + K)] for _ in range(n_out)]
        for g in range(K):
            s.add_clause(L[g][1:])
            s.add_clause(R[g][1:])
            # Symmetry breaking: no gate is identical to constant or zero
        # Symmetry break on last gate when n_out == 1: output 0 MUST use gate K-1!
        if n_out == 1:
            s.add_clause([O[0][1 + n_in + K - 1]])
            # And gate K-1 doesn't appear anywhere after, every earlier gate g must be used by some later gate or output!
            for g in range(K - 1):
                uses = [O[0][1 + n_in + g]]
                for h_i in range(g + 1, K):
                    uses.append(L[h_i][1 + n_in + g])
                    uses.append(R[h_i][1 + n_in + g])
                s.add_clause(uses)

        def add_xor(vs, tgt):
            if not vs: s.add_clause([-tgt]); return
            cur = vs[0]
            for v in vs[1:]:
                nv = newv()
                s.add_clause([-cur, -v, -nv]); s.add_clause([cur, v, -nv])
                s.add_clause([cur, -v, nv]); s.add_clause([-cur, v, nv])
                cur = nv
            s.add_clause([-cur, tgt]); s.add_clause([cur, -tgt])

        def add_x(x):
            xb = [1] + [(x >> i) & 1 for i in range(n_in)]
            tv = []
            for g in range(K):
                lt = [L[g][j] for j in range(1 + n_in) if xb[j]]
                rt = [R[g][j] for j in range(1 + n_in) if xb[j]]
                for h_i in range(g):
                    al = newv(); s.add_clause([-al, L[g][1+n_in+h_i]]); s.add_clause([-al, tv[h_i]]); s.add_clause([-L[g][1+n_in+h_i], -tv[h_i], al]); lt.append(al)
                    ar = newv(); s.add_clause([-ar, R[g][1+n_in+h_i]]); s.add_clause([-ar, tv[h_i]]); s.add_clause([-R[g][1+n_in+h_i], -tv[h_i], ar]); rt.append(ar)
                lv = newv(); add_xor(lt, lv)
                rv = newv(); add_xor(rt, rv)
                tg = newv(); s.add_clause([-tg, lv]); s.add_clause([-tg, rv]); s.add_clause([-lv, -rv, tg])
                tv.append(tg)
            ye = care_dict[x]
            for o in range(n_out):
                ot = [O[o][j] for j in range(1 + n_in) if xb[j]]
                for h_i in range(K):
                    ao = newv(); s.add_clause([-ao, O[o][1+n_in+h_i]]); s.add_clause([-ao, tv[h_i]]); s.add_clause([-O[o][1+n_in+h_i], -tv[h_i], ao]); ot.append(ao)
                ov = newv(); add_xor(ot, ov)
                s.add_clause([ov] if ye[o] else [-ov])

        used = set()
        for x in seeds:
            if x not in used: add_x(x); used.add(x)

        status = "TIMEOUT"; sol = None
        while time.time() - t0 < timeout_per_k:
            s.conf_budget(40000)
            ok = s.solve_limited()
            if ok is False:
                status = "UNSAT"; break
            if ok is None:
                continue
            mod = set(s.get_model())
            Lm = [[int(L[g][j] in mod) for j in range(1+n_in+g)] for g in range(K)]
            Rm = [[int(R[g][j] in mod) for j in range(1+n_in+g)] for g in range(K)]
            Om = [[int(O[o][j] in mod) for j in range(1+n_in+K)] for o in range(n_out)]
            bad = []
            for x in care_xs:
                vals = [1] + [(x >> i) & 1 for i in range(n_in)]
                for g in range(K):
                    lv = 0; rv = 0
                    for j, v in enumerate(vals):
                        if v: lv ^= Lm[g][j]; rv ^= Rm[g][j]
                    vals.append(lv & rv)
                out = tuple(sum(Om[o][j] & vals[j] for j in range(len(vals))) & 1 for o in range(n_out))
                if out != care_dict[x]: bad.append(x)
            if not bad:
                status = "SAT"; sol = (Lm, Rm, Om); break
            for x in bad[:4]:
                if x not in used: add_x(x); used.add(x)
        dt = time.time() - t0
        s.delete()
        print(f"  [{name}] K={K}: {status:7s} ({dt:.2f}s, samples={len(used)}/{len(care_xs)})", flush=True)
        if status == "SAT":
            Lm, Rm, Om = sol
            for g in range(K):
                print(f"    t{g} = ({fmt_lin(Lm[g], g, n_in)}) & ({fmt_lin(Rm[g], g, n_in)})", flush=True)
            for o, on in enumerate(out_names):
                print(f"    {on} = {fmt_lin(Om[o], K, n_in)}", flush=True)
            return K, sol
    return None, None

# 1. b3 = T1 on 6 bits (c0, ln6, z0..z3)
c_b3 = {}
for x, v in care.items():
    x6 = x & 63
    c_b3[x6] = (v[2],)
synth("b3 (6-bit)", 6, c_b3, ["b3"], [2, 3, 4], timeout_per_k=15.0)

# 2. b2 on 7 bits
c_b2 = {x: (v[1],) for x, v in care.items()}
synth("b2 (7-bit)", 7, c_b2, ["b2"], [3, 4, 5], timeout_per_k=15.0)

# 3. (b3, b2) jointly on 7 bits
c_b32 = {x: (v[2], v[1]) for x, v in care.items()}
synth("b3,b2 (7-bit)", 7, c_b32, ["b3", "b2"], [4, 5, 6], timeout_per_k=20.0)

# 4. c1 ALONE on 7 bits (RECOVER direct! Currently 8 ANDs!)
c_c1 = {x: (v[3],) for x, v in care.items()}
synth("c1 DIRECT (7-bit)", 7, c_c1, ["c1"], [5, 6, 7], timeout_per_k=30.0)

# 5. (b1, b2, b3) jointly on 7 bits for K=6, 7, 8!
c_all = {x: (v[0], v[1], v[2]) for x, v in care.items()}
synth("b1,b2,b3 JOINT (7-bit)", 7, c_all, ["b1", "b2", "b3"], [7, 8], timeout_per_k=35.0)
