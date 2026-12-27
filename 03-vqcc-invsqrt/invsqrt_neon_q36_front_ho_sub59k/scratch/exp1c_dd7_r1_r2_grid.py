"""Scratch Exp 1c: Fine DD7 (r1, r2, bias) Grid Around the Winning f1=5, f2=2, r2=3 Basin
+ Test early FOLD_K (before DIV1 vs before DIV2) with exact post-affine counts!
"""
import sys, time, math, importlib.util
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))
sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
import core
from affine_erase import find as aff_find
from build import simplify

_spec = importlib.util.spec_from_file_location("front38", E38 / "front.py")
front38 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(front38)

N = 3133452
BS = 65536

def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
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
    return ((C_raw - (T & 1) + 1) & ~1) + (T & 1)

def emit_and_count(f1, f2, r1, r2):
    c = core.Tape(36)
    X = list(range(22))
    c.tag('NORM'); F = core.norm_root.st_norm(c, X)
    c.tag('ROOT'); core.root.st_root(c, X, 7)
    c.tag('CENTRE'); core.root.st_centre(c, X, 7)
    delta, v = X[:15], X[15:]
    c.tag('DIV1')
    ext = c.alloc()[0]; c.cx(delta[-1], ext)
    D = front38.divider(c, delta + [ext], v, 5, f1, 18, r1)
    c.flip(D)
    c.tag('DIV2')
    P = front38.divider(c, D, v, 8, f2, 18, r2, 0)
    st = c.summary()
    raw = sum(f + b for _, _, _, f, b in st)
    undo = c.rev(c.ops)
    c.ops.extend(undo)
    lines = core.K.kmx_text(c, list(range(22))).splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = aff_find(lines)
    return raw, len(hits)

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
        k_all[i:i+len(x)] = k; q_all[i:i+len(x)] = q; dr_all[i:i+len(x)] = dr
        tv, tt = num44.reference(x)
        tr_val[i:i+len(x)] = tv; tr_tol[i:i+len(x)] = tt
    C7 = build_dd7_ho_exact(q2_cut=14, q3_cut=6)
    print(f"Precomputed in {time.time()-t0:.1f}s", flush=True)

    configs = [
        # Test r2=2 and r1 in {0, 3, 4, 5, 6, 7} with r2 in {2, 3}!
        (5, 2, 0, 2, 0),
        (5, 2, 0, 3, 0),
        (5, 2, 0, 3, 1),
        (5, 2, 0, 3, -1),
        (5, 2, 6, 3, 0),
        (5, 2, 5, 3, 0),
        (5, 2, 4, 3, 0),
        (5, 2, 3, 3, 0),
        (5, 2, 2, 3, 0),
        (5, 2, 6, 2, 0),
        (5, 2, 5, 2, 0),
        (5, 2, 4, 2, 0),
        (5, 2, 3, 2, 0),
        (5, 2, 2, 2, 0),
        # Also test f2=1 with b=+2 and r2=2,3,4,5 and r1=0,5,6!
        (5, 1, 0, 3, 2),
        (5, 1, 0, 2, 2),
        (5, 1, 0, 4, 2),
        (5, 1, 6, 3, 2),
        (5, 1, 5, 3, 2),
        (5, 1, 3, 3, 2),
    ]
    for f1, f2, r1, r2, bias in configs:
        raw, naff = emit_and_count(f1, f2, r1, r2)
        post = raw - naff
        mask = np.empty(N, np.int64)
        err = np.empty(N, np.int64)
        u_over = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64)
            q = q_all[sl].astype(np.int64)
            d = 2 * q + 1
            dr = dr_all[sl].astype(np.int64)
            a, _ = a38.div(d, 7, dr, 5, 18, f1, 0, r1)
            p, _ = a38.div(d, 7, ~a, 8, 18, f2, 0, r2)
            u = (2 * p + C7[(p >> 7) + 2048] + bias) ^ np.array([0, 1, 3, 2], np.int64)[np.maximum(0, k - 7)]
            u_over += int(np.sum((u >= 524288) | (u < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        tot = round(post + crot, 2) if crot else None
        print(f"f1={f1} f2={f2} r1={r1} r2={r2} b={bias:+d} | raw={raw:6.2f} -aff={naff:2d} -> post={post:6.2f} | "
              f"bad={fitres['fit']['bad']:4d} ov={u_over:2d} margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s} | POST+ROT={tot}", flush=True)

if __name__ == "__main__":
    main()
