import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import json
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from core import Tape, ONE, K
from lanes import pair
from logic import evaluate
from oracle import config
import build as B
import router as R
import scale as SC
import audit_cost as AC
from affine_erase import find as ae_find, rewrite as ae_rewrite
from clifford import reduce_circuit
from s3c_r0_20T_verify import restore18_hmr, route_opt_20T


# Verified 3.5-T Stump-CCZ q2 on POST_Q1 (128 survivors):
# q2(x) = L0_base(x) ^ (w2(x) & (L0(x) ^ (La(x) & Lb(x))))
POST_Q2_STUMP = (1832556271, 1933901273, 920518416, 1197534199, 496780098)


def _z_mask(c, xs, mask, bit):
    if mask & 1:
        c.neg(bit)
    for k, w in enumerate(xs):
        if (mask >> (k + 1)) & 1:
            c.z(w, bit)


def _cz_affine_pair(c, xs, mask_a, mask_b, bit):
    """Apply (-1)^(bit * L_a(xs) * L_b(xs)) using 0 ancillas and 0 Toffolis."""
    ca, cb = mask_a & 1, mask_b & 1
    va = {k for k in range(len(xs)) if (mask_a >> (k + 1)) & 1}
    vb = {k for k in range(len(xs)) if (mask_b >> (k + 1)) & 1}
    if not va:
        if ca:
            _z_mask(c, xs, mask_b, bit)
        return
    if not vb:
        if cb:
            _z_mask(c, xs, mask_a, bit)
        return
    if va == vb:
        if ca == cb:
            _z_mask(c, xs, mask_a, bit)
        return
    if not (va - vb):
        va, vb, ca, cb = vb, va, cb, ca
    ia = min(va - vb)
    ib = min(vb)
    A, B_w = xs[ia], xs[ib]
    seq = [(xs[k], A) for k in sorted(va - {ia})] + [(xs[k], B_w) for k in sorted(vb - {ib})]
    for u, v in seq:
        c.cx(u, v)
    if ca:
        c.x(A)
    if cb:
        c.x(B_w)
    c.cz(A, B_w, bit)
    if cb:
        c.x(B_w)
    if ca:
        c.x(A)
    for u, v in reversed(seq):
        c.cx(u, v)


def _ccz_affine_triple(c, xs, mask0, mask1, mask2, bit):
    """Apply (-1)^(bit * L0(xs) * L1(xs) * L2(xs)) for 3 linearly independent affine forms
    using 0 ancillas and 1 conditioned CCZ (0.5 T expected)."""
    c0, c1, c2 = mask0 & 1, mask1 & 1, mask2 & 1
    f = [mask0 >> 1, mask1 >> 1, mask2 >> 1]
    pivs = []
    seq = []
    for idx in range(3):
        # Find any bit in f[idx] not already used as an earlier pivot!
        rem = f[idx]
        for p in pivs:
            rem &= ~(1 << p)
        assert rem != 0, "Linearly dependent triple in _ccz_affine_triple"
        p = (rem & -rem).bit_length() - 1
        pivs.append(p)
        # Collect all other bits currently set in f[idx] and XOR them into xs[p]!
        others = f[idx] & ~(1 << p)
        for k in range(len(xs)):
            if (others >> k) & 1:
                c.cx(xs[k], xs[p])
                seq.append((xs[k], xs[p]))
                # Update all three forms for cx(k, p): if bit p is set in f[m], flip bit k!
                for m_i in range(3):
                    if (f[m_i] >> p) & 1:
                        f[m_i] ^= (1 << k)
        assert f[idx] == (1 << p)
    p0, p1, p2 = xs[pivs[0]], xs[pivs[1]], xs[pivs[2]]
    if c0: c.x(p0)
    if c1: c.x(p1)
    if c2: c.x(p2)
    c.ccz(p0, p1, p2, cond=bit)
    if c2: c.x(p2)
    if c1: c.x(p1)
    if c0: c.x(p0)
    for u, v in reversed(seq):
        c.cx(u, v)


def unscale_opt(c, F, word, v, rest):
    """Optimized scale.unscale with 3.5-T Stump-CCZ q2 (-0.5 T vs 4.0 T rank-3 q2)."""
    signals = word + v[:3] + rest
    _, (q1, _), p2 = SC.specs(c.variant)
    L0_base, w2, L0, La, Lb = POST_Q2_STUMP

    e = SC.and3(c, F)
    t0 = SC.project(c, signals, q1)
    e1 = c.and_compute(e, t0)
    SC.drop(c, signals, q1, t0)
    c.sat_phase = c.hmr(e)
    c.free_([e])

    # 3.5-T Stump-CCZ q2 + g in 2 free wires (t1, t0):
    t1, t0 = c.alloc(2)
    SC._and_affine_pair(c, signals, La, Lb, t1)
    SC._xor_mask(c, signals, L0, t1)
    SC._and_wire_affine(c, signals, t1, w2, t0)
    SC._xor_mask(c, signals, L0_base, t0)
    # Free t1 for 0.0 T via HMR!
    m_t1 = c.hmr(t1)
    c.free_([t1])
    _z_mask(c, signals, L0, m_t1)
    _cz_affine_pair(c, signals, La, Lb, m_t1)
    # Compute g = e1 & t0 (1.0 T, reuses freed t1)!
    g = c.and_compute(e1, t0)
    # Free t0 for 0.5 T via HMR + single conditioned CCZ(w2, La, Lb, m_t0)!
    m_t0 = c.hmr(t0)
    c.free_([t0])
    _z_mask(c, signals, L0_base, m_t0)
    _cz_affine_pair(c, signals, w2, L0, m_t0)
    _ccz_affine_triple(c, signals, w2, La, Lb, m_t0)

    m = c.hmr(e1)
    c.free_([e1])
    c.cx(g, F[2])
    c.z(g, m)
    c.seven_debt = (signals, q1, m)
    c.cx(g, F[1])
    for t_w, p in zip(F[:1], p2):
        h = SC.project(c, signals, p)
        c.ccx(g, h, t_w)
        SC.drop(c, signals, p, h)
    return F + [g]


def make_4T_opt(coeff):
    from front import front_start, div1, div2
    from folded import h1
    from bm import mainstage
    from scale import saturate
    from program import via, program
    from sparse import small
    from formulae import w24b

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start(c)
    D = div1(c, d, v)
    F = saturate(c, F, D, v)
    P = div2(c, D, v)
    U = h1(c, P)
    reg, finish = mainstage(c, U, v, F, coeff)
    undo = c.rev(c.ops)

    c.tag("END")
    ledger = {}
    i = len(c.ops)

    c.flip(reg[2:])
    word = reg[2:]
    M = v[::-1]
    z = c.alloc()[0]
    small(c, M[:5] + [word[-1]], z, "w23")
    w = c.alloc()[0]
    marks = [c.hmr(v[3])]
    c.free_([v[3]])
    via(c, M[:3] + [word[-1], z], w, w24b, reg[:2])
    c.ccx(M[1], w, M[0])
    c.x(M[0])
    word = word + [z, w, M[0]]
    for q_w in v[4:6]:
        marks.append(c.hmr(q_w))
        c.free_([q_w])

    def rec(lbl):
        nonlocal i
        ledger[lbl] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    rec("digits")
    flags = unscale_opt(c, F, word, v, reg[:2])
    g = flags[3]
    rec("class")
    k9 = route_opt_20T(c, flags, word, coeff)
    rec("rotations")
    c.cx(g, F[1])
    c.xor(k9, F[0], g)
    c.ops.append(("HMR", F[0], c.low_debt))
    c.cx(k9, F[0]); c.cx(F[0], k9); c.free_([k9])
    c.cx(g, F[2])
    c.ops.append(("HMR", g, c.scale_debt))
    c.free_([g])
    rec("unclass")

    bits = {f"w{j + 1}": x for j, x in enumerate(word)}
    bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
    for j, q_w in enumerate(v[3:6]):
        c.reclaim([q_w])
        prog = program(f"q{18 + j}")
        xs = [bits[x] for x in prog["inputs"]]
        if j == 0:
            restore18_hmr(c, xs, q_w)
        elif j == 1:
            small(c, xs, q_w, "q19")
        else:
            via(c, xs, q_w, prog, reg[:2])
        c.z(q_w, marks[j])
        if j == 1:
            c.x(word[21])
            c.ops.append(("HMR", word[21], c.top_measure))
            c.free_([word[21]])
    c.x(M[0])
    c.ccx(M[1], w, M[0])
    for a_w, b_i in [(w, 15), (z, 14)]:
        c.ops.append(("HMR", a_w, c.owed[b_i]))
        c.free_([a_w])
    c.flip(reg[2:23])
    rec("undigits")

    finish()
    c.ops.extend(undo)
    return c, ledger


def main():
    coef = config("root")
    coef.setdefault("complement", False)
    c, ledger = make_4T_opt(coef)
    print("=== FULL STACK: WIN #1 (-3.0 T r=0/unclass) + WIN #2 (-0.5 T q18) + WIN #3 (-0.5 T Stump-CCZ q2) ===")
    print("END ledger:", json.dumps(ledger, indent=2), "END sum:", sum(ledger.values()), "(baseline 138.5 -> DELTA:", sum(ledger.values()) - 138.5, ")")
    print("raw Tape estimate:", c.toffolis_exp())

    from oracle import words
    from exception import offset
    rng_x = np.random.default_rng(42)
    x = np.r_[np.arange(1, 256, dtype=np.int64), rng_x.integers(1, 3133453, 4096)]
    k, q, p, u, y, _ = words(x, "root")
    w = R.observable(y, k)
    expected = np.zeros(len(x), np.uint64)
    for j in range(36):
        delta = coef["delta"][j] if j < 33 else 0
        expected += np.uint64(1 << (28 + j)) * ((w >> j) & 1).astype(np.uint64)
        if j < 33:
            expected += np.asarray((((w >> j) & 1) ^ int(coef["complement"])) * delta, dtype=np.uint64)
    expected += np.uint64(coef["bias"] % (1 << 64))
    expected += offset(x).astype(np.uint64) << 61

    for seed in range(16):
        s = K.Sim(len(x), 36, seed=seed)
        s.set_word(range(22), x)
        start = s.q.copy()
        s.run(c.ops)
        q_err = int(np.sum(s.q != start))
        anc_err = int(np.sum(s.q[22:]))
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        p_err = int(np.sum(diff != 0))
        if q_err or anc_err or p_err:
            idx = np.flatnonzero(diff)
            print(f"SEED {seed} FAIL: q_err={q_err}, anc_err={anc_err}, p_err={p_err}, bad={[(int(x[i]), int(k[i]), hex(int(diff[i]) & ((1<<64)-1))) for i in idx[:8]]}")
            return
    print("K.Sim PASSED 16/16 random HMR seeds on 4351 inputs (0 qubit err, 0 phase err, 0 sign err)!!")

    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a_l = B.simplify(lines)
        if len(a_l) == len(lines): break
        lines = a_l
    hits = ae_find(lines)
    lines = ae_rewrite(lines, hits)
    lines, quad = reduce_circuit(lines)
    tmp_kmx = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\tmp\opt_40T_audit.kmx")
    tmp_kmx.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    ac = AC.count(tmp_kmx)
    tmp_kmx.unlink()
    print(f"Post-processed: affine={len(hits)}, quad={quad}")
    print(f"audit_cost expected={ac['expected']} (baseline 1451.5 -> DELTA = {ac['expected'] - 1451.5:+.4f} T!!)")
    print("products_by_kind:", ac["products_by_kind"])
    print("direct_t:", ac.get("direct_t"), "clifford:", ac.get("clifford"), "arbitrary:", ac.get("arbitrary"), "arbitrary_wires:", ac.get("arbitrary_wires"))


if __name__ == "__main__":
    main()
