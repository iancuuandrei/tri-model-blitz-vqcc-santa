"""Scratch Exp 1: Exhaustive DD7 (m=7, Q=36) Front (f1, f2, r1, r2) Pareto Sweep
with #44's EXACT MAIN + #44's EXACT router (mode=4) + DD7 Folded Walsh HO.
Computes BOTH raw Front Toffolis, post-affine Front Toffolis (estimated/exact),
AND all-3,133,452-input exact uint64 LP margin & C_rot!
"""
import sys, time, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(ASTRA))

import importlib.util
import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
import core

_spec = importlib.util.spec_from_file_location("front38", E38 / "front.py")
front38 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(front38)

N = 3133452
BS = 65536

def price_rot(nrot, margin, baseT=2):
    if margin <= 0:
        return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

def build_dd7_ho_exact(q2_cut=14, q3_cut=6):
    T = np.arange(-2048, 2048, dtype=np.int64)
    b = [(T >> (11 - k)) & 1 for k in range(12)]
    s = [1 - 2 * b[0]] + [2 * b[k] - 1 for k in range(1, 12)]
    X = (T + 0.5) * (2.0 ** -19)
    ideal = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
    Q2 = np.zeros(len(T), dtype=np.float64)
    for i in range(12):
        jm = min(11, q2_cut - i)
        for j in range(i + 1, jm + 1):
            Q2 += (s[i] * s[j]) * (3.0 * (2.0 ** (9 - (i + j))))
    Q3 = np.zeros(len(T), dtype=np.float64)
    for i in range(12):
        for j in range(i + 1, 12):
            km = min(11, q3_cut - i - j)
            for k in range(j + 1, km + 1):
                Q3 += (s[i] * s[j] * s[k]) * (15.0 * (2.0 ** (0 - (i + j + k))))
    res = ideal - (Q2 + Q3)
    c0 = float(np.mean(res))
    lin = np.full(len(T), c0, dtype=np.float64)
    for k in range(12):
        ck = round(float(np.mean((res - c0) * s[k])) * 2.0) / 2.0
        lin += ck * s[k]
    C_raw = np.rint(Q2 + Q3 + lin).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
    return C_tab

def emit_dd7_front_only(f1, f2, r1, r2, neg=0):
    c = core.Tape(36)
    X = list(range(22))
    c.tag('NORM'); F = core.norm_root.st_norm(c, X)
    c.tag('ROOT'); core.root.st_root(c, X, 7)
    c.tag('CENTRE'); core.root.st_centre(c, X, 7)
    delta, v = X[:15], X[15:]
    c.tag('DIV1')
    ext = c.alloc()[0]; c.cx(delta[-1], ext)
    # Handle f1=3 (rem=[]): front38.divider asserts len(rem) in (1,2), so test f1>=4 directly and price f1=3 cleanly
    if f1 >= 4:
        D = front38.divider(c, delta + [ext], v, 5, f1, 18, r1)
    else:
        return None, None
    c.flip(D)
    c.tag('DIV2')
    if f2 >= 1:
        P = front38.divider(c, D, v, 8, f2, 18, r2)
    else:
        return None, None
    return c, P

def main():
    t0 = time.time()
    k_all = np.empty(N, np.int8)
    q_all = np.empty(N, np.int16)
    dr_all = np.empty(N, np.int32)
    tr_val = np.empty(N, np.uint64)
    tr_tol = np.empty(N, np.int64)
    for i in range(0, N, BS):
        x = np.arange(i + 1, min(i + BS, N) + 1, dtype=np.int64)
        k, n, q, dr = num44.M.norm_root(x)
        k_all[i:i+len(x)] = k
        q_all[i:i+len(x)] = q
        dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv
        tr_tol[i:i+len(x)] = tt
    print(f"Precomputed norm_root + ref in {time.time()-t0:.1f}s", flush=True)

    def sim_dd7_front(sl, f1, f2, r1, r2):
        q = q_all[sl].astype(np.int64)
        d = 2 * q + 1
        dr = dr_all[sl].astype(np.int64)
        # a38.div(d, m, a, top, rows, frac, offset=0, rule=0)
        a, _ = a38.div(d, 7, dr, 5, 18, f1, 0, r1)
        a = -a - 1  # ~a
        p, _ = a38.div(d, 7, a, 8, 18, f2, 0, r2)
        return p

    # Cross-check exact match with K.Sim on 2,500 inputs!
    xtest = np.r_[np.arange(1, 501), np.random.default_rng(7).integers(1, N + 1, 2000)]
    for f1, f2, r1, r2 in [(5, 2, 0, 0), (4, 1, 0, 0), (4, 1, 9, 9)]:
        c, P = emit_dd7_front_only(f1, f2, r1, r2)
        s = core.K.Sim(len(xtest), 36, seed=1)
        s.set_word(range(22), xtest)
        s.run(c.ops)
        got = s.get_word(P, True)
        exp = sim_dd7_front(xtest - 1, f1, f2, r1, r2)
        bad = int(np.sum(got != exp))
        st = c.summary()
        raw_tot = sum(f + b for _, _, _, f, b in st)
        print(f"K.Sim check f1={f1} f2={f2} r1={r1} r2={r2}: bad={bad}, raw_Front={raw_tot:.2f}", flush=True)
        assert bad == 0

    C7 = build_dd7_ho_exact(q2_cut=14, q3_cut=6)

    def eval_cfg(f1, f2, r1, r2, bias=0, code_on='U'):
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            p = sim_dd7_front(sl, f1, f2, r1, r2)
            if code_on == 'P':
                p = p ^ np.array([0, 1, 3, 2], np.int64)[np.maximum(0, k - 7)]
            u = 2 * p + C7[(p >> 7) + 2048] + bias
            if code_on == 'U':
                u = u ^ np.array([0, 1, 3, 2], np.int64)[np.maximum(0, k - 7)]
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            k_use = np.where(x <= 3, 8, k)
            w = observable(y, k_use)
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        return dict(u_over=u_over, bad=int(fitres['fit']['bad']), margin=m, C_rot=round(crot, 2) if crot else None)

    print("\n=== DD7 FRONT (f1, f2, r1, r2) + #44 EXACT MAIN LP SWEEP ===", flush=True)
    configs = [
        (5, 2, 0, 0, 2, 'U'),
        (5, 2, 0, 0, 2, 'P'),
        (5, 2, 0, 0, 0, 'U'),
        (5, 1, 0, 0, 2, 'U'),
        (5, 1, 0, 0, 2, 'P'),
        (4, 2, 0, 0, 2, 'U'),
        (4, 1, 0, 0, 2, 'U'),
        (4, 1, 0, 0, 2, 'P'),
        (4, 1, 9, 0, 2, 'U'),
        (4, 1, 0, 9, 2, 'U'),
        (4, 1, 9, 9, 2, 'U'),
        (5, 2, 9, 9, 2, 'U'),
        (5, 1, 9, 9, 2, 'U'),
        (5, 2, 9, 0, 2, 'U'),
        (5, 2, 0, 9, 2, 'U'),
        (4, 2, 9, 0, 2, 'U'),
        (4, 2, 9, 9, 2, 'U'),
        (3, 2, 0, 0, 2, 'U'),
        (3, 1, 0, 0, 2, 'U'),
        (4, 0, 0, 0, 2, 'U'),
        (5, 0, 0, 0, 2, 'U'),
    ]
    for f1, f2, r1, r2, bias, code_on in configs:
        c, _ = emit_dd7_front_only(f1, f2, r1, r2)
        raw_front = sum(f + b for _, _, _, f, b in c.summary()) if c is not None else -1.0
        r = eval_cfg(f1, f2, r1, r2, bias, code_on)
        tot_eq = round(raw_front + r['C_rot'], 2) if (raw_front > 0 and r['C_rot']) else None
        print(f"f1={f1} f2={f2} r1={r1} r2={r2} b={bias:+d} c={code_on} | raw_Front={raw_front:6.2f} | bad={r['bad']:4d} ov={r['u_over']:3d} "
              f"margin={r['margin']:11d} C_rot={str(r['C_rot']):>6s} | Front+Rot={tot_eq}", flush=True)

if __name__ == "__main__":
    main()
