"""Scratch Exp 8b: THE `f2 = 1` JACKPOT SWEEP!
Measure BOTH exact Tape(36) post-affine cost (with K.Sim verification!) AND full 3.13M LP margin / C_rot
for `f2 = 1` across `r2 in {0, 3, 4, 5, 6, 7, 8}`, `off2 in {0, 1}`, `r1 in {0, 7, 6}`, and optimal `sh`!
"""
import sys, time, math, importlib.util
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA)); sys.path.insert(3, str(WS))

from core import Tape, ONE, plus, row, NW, K, norm_root, root
import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38
from affine_erase import find as aff_find
from build import simplify
from scratch.exp5b_dd7_div_compress import patch_nw_with_pebble11

spec = importlib.util.spec_from_file_location("front38", E38 / "front.py")
front38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front38)

def divider_gen(c, data, v, top, frac, rows, rule=0, off=0, last_carry_only=False):
    m = len(v)
    src = [ONE] + v + [ONE]
    r = dict(enumerate(data))
    start = len(data) - 1
    assert start == top + m + 3
    floor = start - rows
    assert -frac <= floor <= 0
    history = []
    for idx_row, t in enumerate(range(top, top - rows, -1)):
        a = t + m + 3
        s = r[a]
        if -frac <= t < 0: r[t] = c.alloc()[0]
        p = max(-frac, t)
        j = p - t
        W = [r[i] for i in range(p, a)]
        is_last = (idx_row == rows - 1)
        if not j:
            if t == -1 and off:
                assert off == 1 << (frac - 1)
                c.x(W[0]); row(c, s, src, W)
            elif t <= -2 and not (t == -2 and off):
                c.x(W[0]); c.xor(W[1], v[0], s, ONE)
                row(c, s, src[2:], W[2:], v[0])
            elif t == -1:
                c.x(W[0]); c.x(s)
                for w in W[1:]: c.cx(s, w)
                plus(c, src[1:], W[1:], s)
                for w in W[1:]: c.cx(s, w)
                c.x(s)
            else:
                row(c, s, src, W)
        elif is_last and last_carry_only and len(W) == 2 and len(src[j:]) == 1:
            # frac = 1, floor = 0, rows = 18 -> last row t = -9, p = -1, j = 8!
            # W = [r[-1], r[0]] (len 2!), src[8:] = [ONE]!
            # Only r[0] survives; r[-1] is NOT modified (so j=8 dropped from history!!)!
            x0, y = W[0], W[1]
            if rule == 9 or (rule >= 2 and j >= rule):
                # cin = src[7] = v[6]!
                # In s-frame: c1 = MAJ(x0^~s, ONE, cin) = (x0^~s) | cin = 1 ^ ((x0^s) & ~cin)
                # y ^= c1!
                cin = src[j - 1]
                c.cx(s, x0); c.x(cin)
                c.x(y); c.ccx(x0, cin, y)
                c.x(cin); c.cx(s, x0)
            else:
                # mux cin = src[7] if s==ref else src[6]
                ma, mb = src[j - 1], src[j - 2]
                i0 = len(c.ops)
                c.xor(s, ref, ONE)
                c.cx(mb, ma)
                h = c.and_compute(ma, s)
                c.cx(mb, ma)
                c.xor(s, ref, ONE)
                c.cx(mb, h)
                c.cx(s, x0); c.x(h)
                undo = c.mirror(c.ops[i0:])
                c.x(y); c.ccx(x0, h, y)
                c.ops.extend(undo)
                c.free_([h])
        elif is_last and last_carry_only and len(W) == 3 and len(src[j:]) == 2:
            x0, x1, y = W[0], W[1], W[2]
            a_bit = src[j]
            assert src[j + 1] == ONE
            if rule == 9 or (rule >= 2 and j >= rule):
                cin = src[j - 1]
                i0 = len(c.ops)
                c.xor(x0, ONE, s)
                c.cx(cin, x0); c.cx(cin, a_bit)
                c1 = c.and_compute(x0, a_bit)
                c.cx(cin, a_bit); c.cx(cin, x0)
                c.cx(cin, c1)
                c.xor(x0, ONE, s)
                c.cx(s, x1); c.x(c1)
                undo = c.mirror(c.ops[i0:])
                c.x(y); c.ccx(x1, c1, y)
                c.ops.extend(undo)
                c.free_([c1])
            else:
                ma, mb = src[j - 1], src[j - 2]
                i0 = len(c.ops)
                c.xor(s, ref, ONE); c.cx(mb, ma)
                h = c.and_compute(ma, s)
                c.cx(mb, ma); c.xor(s, ref, ONE); c.cx(mb, h)
                c.xor(x0, ONE, s)
                c.cx(h, x0); c.cx(h, a_bit)
                c1 = c.and_compute(x0, a_bit)
                c.cx(h, a_bit); c.cx(h, x0); c.cx(h, c1)
                c.xor(x0, ONE, s)
                c.cx(s, x1); c.x(c1)
                undo = c.mirror(c.ops[i0:])
                c.x(y); c.ccx(x1, c1, y)
                c.ops.extend(undo)
                c.free_([c1, h])
        else:
            if j == 1: ref = s
            front38.tail(c, s, src, W, j, ref, rule)
            history.append((s, j))
    rem = [r[i] for i in range(-frac, floor)]
    assert len(rem) in (1, 2)
    c.tag(c.tags[-1][1] + '_REC')
    start_i = len(c.ops)
    marks = [c.hmr(w) for w in rem]
    def undo():
        if frac == 1 and off: pass
        else: c.x(rem[0])
        if len(rem) > 1:
            if frac == 2 and off: c.xor(rem[1], ONE, v[0], r[m + 3 - frac])
            else: c.xor(rem[1], v[0], r[m + 3 - frac])
        for s_h, j_h in history:
            front38.tail(c, s_h, src, rem, j_h, ref, rule, replay=True)
        for w, b in zip(rem, marks): c.z(w, b)
    c.install(start_i, undo)
    c.free_(rem)
    c.flip([r[i] for i in range(floor, start)])
    return [r[i] for i in range(floor, start + 1)]

def emit_and_verify(r1, f2, r2, off2):
    patch_nw_with_pebble11(True)
    c = Tape(36)
    X = list(range(22))
    c.tag('NORM'); F = norm_root.st_norm(c, X)
    c.tag('ROOT'); root.st_root(c, X, 7)
    c.tag('CENTRE'); root.st_centre(c, X, 7)
    delta, v = X[:15], X[15:]
    c.tag('DIV1')
    ext = c.alloc()[0]; c.cx(delta[-1], ext)
    D = divider_gen(c, delta + [ext], v, 5, 5, 18, rule=r1, off=0, last_carry_only=True)
    c.flip(D)
    c.tag('DIV2')
    P = divider_gen(c, D, v, 8, f2, 18, rule=r2, off=off2, last_carry_only=True)
    st = c.summary()
    raw = sum(f + b for _, _, _, f, b in st)
    c2 = Tape(36); c2.ops = c.ops + c.rev(c.ops)
    lines = K.kmx_text(c2, list(range(22))).splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = aff_find(lines)
    post = raw - len(hits)
    d1 = sum(f + b for nm, _, _, f, b in st if nm.startswith("DIV1"))
    d2 = sum(f + b for nm, _, _, f, b in st if nm.startswith("DIV2"))
    # K.Sim check!
    s = K.Sim(500, 36, seed=77)
    x = np.r_[np.arange(1, 101), np.random.default_rng(11).integers(1, 3133453, 400)]
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a_e, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
    p_e, _ = a38.div(d, 7, ~a_e, 8, 18, f2, off2, r2)
    s.set_word(range(22), x); sq = s.q.copy()
    s.run(c.ops)
    assert np.array_equal(s.get_word(P, True), p_e), f"mismatch on r1={r1} f2={f2} r2={r2} o2={off2}"
    assert not s.q[c.free].any()
    s.run(c.rev(c.ops))
    assert np.array_equal(s.q, sq) and not s.sign.any()
    return d1, d2, raw, len(hits), post

print("=== 1. EXACT K.Sim-VERIFIED TAPE(36) POST-AFFINE COST OF f2=1 vs f2=2 ===", flush=True)
cfgs = [
    (0, 2, 3, 0),
    (7, 2, 3, 0),
    (0, 1, 0, 0),
    (7, 1, 0, 0),
    (0, 1, 8, 0),
    (0, 1, 7, 0),
    (0, 1, 6, 0),
    (0, 1, 5, 0),
    (0, 1, 4, 0),
    (0, 1, 3, 0),
    (0, 1, 0, 1),
    (0, 1, 6, 1),
    (0, 1, 5, 1),
    (0, 1, 4, 1),
    (0, 1, 3, 1),
    (7, 1, 5, 0),
    (7, 1, 4, 0),
    (7, 1, 4, 1),
]
cost_map = {}
for cfg in cfgs:
    d1, d2, raw, aff, post = emit_and_verify(*cfg)
    cost_map[cfg] = post
    print(f"  r1={cfg[0]} f2={cfg[1]} r2={cfg[2]} o2={cfg[3]} | DIV1={d1:6.2f} DIV2={d2:6.2f} | raw={raw:6.2f} aff=-{aff:2d} POST={post:6.2f}", flush=True)

# 2. Full 3.13M LP on all f2=1 configs!
N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)
p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
s12, s13, s14, s15 = sum(p_l), sum(q_l), sum(r_l), sum(t15)
t0 = T & 1
treal = -(1.5*s12 + 0.75*s13 + 0.375*s14 + 0.1875*s15)

def make_c(sh):
    idx = np.zeros(len(T), dtype=np.int64)
    for b in (1,2,3,4,5,6): idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*treal)[idx == k])) for k in range(64)])
    fc = np.rint(lut).astype(np.int64)
    def build(fc_):
        v = 3*w11 + (fc_[idx] >> 1) + np.rint(treal + 0.5*(fc_[idx] & 1) - 0.5*t0).astype(np.int64)
        return 2 * v + t0
    C = build(fc)
    while C[2036 + 2048] >= 3058:
        fc[0] -= 2
        C = build(fc)
    return C

C_by_sh = {sh: make_c(sh) for sh in (0.6, 1.4, 2.2)}

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); dr_all = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    k_all[sl] = k; q_all[sl] = q; dr_all[sl] = dr
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

print("\n=== 2. FULL 3.13M LP OF f2=1 CONFIGS (RANKED BY POST_Front + C_rot!) ===", flush=True)
for cfg in cfgs:
    r1, f2, r2, o2 = cfg
    post = cost_map[cfg]
    p_all = np.empty(N, np.int32)
    for i in range(0, N, BS):
        sl = slice(i, min(i + BS, N))
        d = 2 * q_all[sl].astype(np.int64) + 1
        a, _ = a38.div(d, 7, dr_all[sl].astype(np.int64), 5, 18, 5, 0, r1)
        p, _ = a38.div(d, 7, ~a, 8, 18, f2, o2, r2)
        p_all[sl] = p
    best_line = None
    for sh in (0.6, 1.4, 2.2):
        C_tab = C_by_sh[sh]
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
            ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        if best_line is None or (m > best_line[0]):
            best_line = (m, sh, ov, fitres['fit']['bad'], crot)
        if f2 == 2: break
    m, sh, ov, bad, crot = best_line
    tot = round(post + crot, 2) if crot else None
    print(f"  r1={r1} f2={f2} r2={r2} o2={o2} sh={sh:+.1f} | POST={post:6.2f} ov={ov:2d} bad={bad:6d} margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s} | FRONT+ROT={tot}", flush=True)
