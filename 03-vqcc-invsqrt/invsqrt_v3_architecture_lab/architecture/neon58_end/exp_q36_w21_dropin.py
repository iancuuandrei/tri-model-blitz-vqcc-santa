"""Real Q=36 drop-in prototype on fusion36: free reg[22] (w21) across BM_TAIL + BM(t=0..11) reverse
(-11.25 T gross saving at peak Q=36) and restore w21 onto reg[22] right before BM row t=12 reverse
with zero-Toffoli HMR sign repayment c.z(reg[22], c.w21_mark).

Emits a real, verified Q=36 invsqrt.kmb + exact audit_cost + 25,000-input simulation check,
measuring the EXACT net cost of separate w21 restoration vs the 11.25 T gross C=4 saving.
"""
import os, sys, json, random, hashlib
from pathlib import Path
from itertools import combinations

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "vendor"))

import numpy as np
import core, bm, endpoint, build, audit_cost, binary, affine_erase, clifford
from core import Tape, ONE
from logic import evaluate, factors
from prefix import solve
from oracle import config, words
from front import front_start, div1, div2
from scale import saturate, unscale
from folded import h1
from router import route, observable
from exception import offset


# ------------------------------------------------------------------
# 1. Exact cascading synthesis of w21(q15..q21, w20) on all 192 (v, u) bins
#    with ZERO uncomputation cost on 3 clean ancillas (a, b, c_anc).
# ------------------------------------------------------------------
def _build_w21_specs():
    v_arr = np.repeat(np.arange(128, dtype=np.int64), 256)
    u_arr = np.tile(np.arange(-128, 128, dtype=np.int64) * 4096, 128)
    d_arr = 257 + 2 * v_arr
    use = (u_arr <= (1 << 27) // (d_arr - 1) + 16) & (u_arr + 4095 >= -(1 << 27) // (d_arr + 1) - 16)
    v_arr, d_arr, u_arr = v_arr[use], d_arr[use], u_arr[use]
    bits = {f"q{15+i}": (v_arr >> i) & 1 for i in range(7)}
    acc = (1 << 27) + u_arr
    for t in range(18, 10, -1):
        bits[f"w{t+9}"] = (acc >= 0).astype(np.int64)
        acc -= np.where(acc >= 0, d_arr << t, -(d_arr << t))

    def symp_rank(n, pairs, qmask):
        rows = [0] * n
        mm = qmask
        while mm:
            lsb = mm & -mm
            i, j = pairs[lsb.bit_length() - 1]
            rows[i] |= 1 << j; rows[j] |= 1 << i
            mm ^= lsb
        pivs = {}
        for rw in rows:
            while rw:
                p = rw.bit_length() - 1
                if p not in pivs: pivs[p] = rw; break
                rw ^= pivs[p]
        return len(pivs) // 2

    def quad_best(cs, one, tt, seed=7):
        n = len(cs); pairs = list(combinations(range(n), 2))
        ac = [one] + cs + [cs[i] & cs[j] for i, j in pairs]
        basis = {}; nulls = []
        for idx, w in enumerate(ac):
            m = 1 << idx
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = (w, m); break
                a, b = basis[p]; w ^= a; m ^= b
            else: nulls.append(m)
        z = tt; part = 0
        while z:
            p = z.bit_length() - 1
            if p not in basis: return None, None
            a, b = basis[p]; z ^= a; part ^= b
        off = 1 + n
        qnulls = [nv for nv in nulls if (nv >> off)]
        best = (symp_rank(n, pairs, part >> off), part)
        if len(qnulls) <= 8:
            for cm in range(1 << len(qnulls)):
                sol = part
                for bi in range(len(qnulls)):
                    if (cm >> bi) & 1: sol ^= qnulls[bi]
                rk = symp_rank(n, pairs, sol >> off)
                if rk < best[0]: best = (rk, sol)
        else:
            rng = random.Random(seed)
            for _ in range(48):
                sol = part
                for nv in qnulls:
                    if rng.getrandbits(1): sol ^= nv
                rk = symp_rank(n, pairs, sol >> off)
                if rk < best[0]: best = (rk, sol)
        return best

    def decode(n, sol):
        pairs = list(combinations(range(n), 2))
        terms = []
        if sol & 1: terms.append(())
        for i in range(n):
            if (sol >> (1 + i)) & 1: terms.append((i,))
        for idx, (i, j) in enumerate(pairs):
            if (sol >> (1 + n + idx)) & 1: terms.append((i, j))
        return factors(terms)  # (lin, prods)

    def eval_form_arr(arrs, idxs):
        out = np.zeros_like(arrs[0])
        for k in idxs:
            out ^= 1 if k < 0 else arrs[k]
        return out

    def eval_quad_arr(arrs, lin, prods):
        out = eval_form_arr(arrs, lin)
        for a, b in prods:
            out ^= eval_form_arr(arrs, a) & eval_form_arr(arrs, b)
        return out

    def eval_lin_int(cs, one, mask):
        res = one if (mask & 1) else 0
        m = mask >> 1; j = 0
        while m:
            if m & 1: res ^= cs[j]
            m >>= 1; j += 1
        return res

    def mask_to_idxs(mask, nin):
        res = [-1] if (mask & 1) else []
        for j in range(nin):
            if (mask >> (j + 1)) & 1: res.append(j)
        return res

    def synth_piece(mask_idx, in_names, target_arr, target_rk=1):
        keys = np.zeros(int(mask_idx.sum()), dtype=np.int64)
        for j, nm in enumerate(in_names):
            keys |= bits[nm][mask_idx] << j
        mp = {int(k): int(val) for k, val in zip(keys, target_arr[mask_idx])}
        pts = sorted(mp.keys()); m = len(pts); nin = len(in_names); one = (1 << m) - 1
        cs = [sum(((pt >> j) & 1) << i for i, pt in enumerate(pts)) for j in range(nin)]
        tt = sum(mp[pt] << i for i, pt in enumerate(pts))
        # Try 0 internal ANDs first
        rk0, sol0 = quad_best(cs, one, tt)
        if rk0 is not None:
            lin, prods = decode(nin, sol0)
            return dict(in_names=in_names, m0=None, lin=lin, prods=prods, cost=len(prods))
        # Try 1 internal AND (structured first, then random)
        cands = []
        for i in range(nin):
            cands.append(1 << (i + 1))
            cands.append(1 | (1 << (i + 1)))
        for i, j in combinations(range(nin), 2):
            cands.append((1 << (i + 1)) | (1 << (j + 1)))
        best = (99, None)
        for ia in range(len(cands)):
            va = eval_lin_int(cs, one, cands[ia])
            for ib in range(ia + 1, len(cands)):
                p = va & eval_lin_int(cs, one, cands[ib])
                rk, sol = quad_best(cs + [p], one, tt)
                if rk is not None and rk < best[0]:
                    best = (rk, (cands[ia], cands[ib], sol))
                    if rk <= target_rk:
                        ma, mb, s = best[1]
                        lin, prods = decode(nin + 1, s)
                        return dict(in_names=in_names, m0=(mask_to_idxs(ma, nin), mask_to_idxs(mb, nin)),
                                    lin=lin, prods=prods, cost=1 + len(prods))
        rng = random.Random(17)
        for _ in range(4000):
            ma = rng.getrandbits(nin + 1); mb = rng.getrandbits(nin + 1)
            p = eval_lin_int(cs, one, ma) & eval_lin_int(cs, one, mb)
            rk, sol = quad_best(cs + [p], one, tt)
            if rk is not None and rk < best[0]:
                best = (rk, (ma, mb, sol))
                if rk <= target_rk: break
        assert best[1] is not None
        ma, mb, s = best[1]
        lin, prods = decode(nin + 1, s)
        return dict(in_names=in_names, m0=(mask_to_idxs(ma, nin), mask_to_idxs(mb, nin)),
                    lin=lin, prods=prods, cost=1 + len(prods))

    def eval_spec(sp):
        arrs = [bits[nm] for nm in sp["in_names"]]
        if sp["m0"] is not None:
            a, b = sp["m0"]
            arrs.append(eval_form_arr(arrs, a) & eval_form_arr(arrs, b))
        return eval_quad_arr(arrs, sp["lin"], sp["prods"])

    in6 = ["q15", "q16", "q17", "q18", "q19", "w20"]
    in5 = ["q15", "q16", "q17", "q18", "w20"]
    rem = bits["w21"].copy()

    # Step 1: Q(1,0) unconditional baseline (degree 2 -> 1 T, does NOT raise degree of other quarters!)
    sp10 = synth_piece((bits["q21"] == 1) & (bits["q20"] == 0), in6, rem, target_rk=1)
    rem ^= eval_spec(sp10)
    assert np.all(rem[(bits["q21"] == 1) & (bits["q20"] == 0)] == 0)

    # Step 2: Disjoint quarter Q(1,1) guarded by e11 = q21 & q20 (no spillover!)
    sp11 = synth_piece((bits["q21"] == 1) & (bits["q20"] == 1), in6, rem, target_rk=1)
    e11 = bits["q21"] & bits["q20"]
    rem ^= e11 & eval_spec(sp11)
    assert np.all(rem[bits["q21"] == 1] == 0)

    # Step 3: Disjoint quarter Q(0,1) guarded by e01 = q20 ^ e11 (no spillover!)
    sp01 = synth_piece((bits["q21"] == 0) & (bits["q20"] == 1), in6, rem, target_rk=1)
    e01 = bits["q20"] ^ e11
    rem ^= e01 & eval_spec(sp01)
    assert np.all(rem[(bits["q21"] == 1) | (bits["q20"] == 1)] == 0)

    # Step 4: Disjoint E(000) guarded by e000 = e00 & (~q19) and E(001) guarded by e001 = e00 & q19!
    e00 = 1 ^ bits["q21"] ^ bits["q20"] ^ e11
    sp000 = synth_piece((v_arr >> 4) == 0, in5, rem, target_rk=1)
    e000 = e00 & (1 ^ bits["q19"])
    rem ^= e000 & eval_spec(sp000)
    sp001 = synth_piece((v_arr >> 4) == 1, in5, rem, target_rk=1)
    e001 = e00 & bits["q19"]
    rem ^= e001 & eval_spec(sp001)
    assert np.all(rem == 0), "w21 cascade residual nonzero!"

    specs = dict(sp10=sp10, sp11=sp11, sp01=sp01, sp000=sp000, sp001=sp001)
    tot_cost = sp10["cost"] + 1 + (sp11["cost"] + 1) + (sp01["cost"] + 1) + 1 + (sp000["cost"] + 1) + 0.5 + 2 + (sp001["cost"] + 1) + 0.5
    print(f"Synthesized w21 disjoint cascade: sp10={sp10['cost']}, sp11={sp11['cost']}, sp01={sp01['cost']}, sp000={sp000['cost']}, sp001={sp001['cost']} -> total={tot_cost} T")
    return specs, tot_cost


def _emit_form_ccx(c, xs, A, B, tgt):
    # Handle constant -1 (ONE) in A or B cleanly!
    ca = -1 in A; cb = -1 in B
    va = [k for k in A if k >= 0]; vb = [k for k in B if k >= 0]
    if not va:
        if ca:
            for k in vb: c.cx(xs[k], tgt)
            if cb: c.x(tgt)
        return
    if not vb:
        if cb:
            for k in va: c.cx(xs[k], tgt)
            if ca: c.x(tgt)
        return
    sa, sb = set(va), set(vb)
    if sa == sb:
        if ca == cb:
            for k in va: c.cx(xs[k], tgt)
            if ca: c.x(tgt)
        return
    if not (sa - sb):
        sa, sb, ca, cb = sb, sa, cb, ca
    i = min(sa - sb); j = min(sb)
    Aw, Bw = xs[i], xs[j]
    seq = [(xs[k], Aw) for k in sorted(sa - {i})] + [(xs[k], Bw) for k in sorted(sb - {j})]
    for u, v in seq: c.cx(u, v)
    if ca: c.x(Aw)
    if cb: c.x(Bw)
    c.ccx(Aw, Bw, tgt)
    if cb: c.x(Bw)
    if ca: c.x(Aw)
    for u, v in reversed(seq): c.cx(u, v)


def _emit_form_cz(c, xs, A, B, bit):
    ca = -1 in A; cb = -1 in B
    va = [k for k in A if k >= 0]; vb = [k for k in B if k >= 0]
    if not va:
        if ca:
            for k in vb: c.z(xs[k], bit)
            if cb: c.neg(bit)
        return
    if not vb:
        if cb:
            for k in va: c.z(xs[k], bit)
            if ca: c.neg(bit)
        return
    sa, sb = set(va), set(vb)
    if sa == sb:
        if ca == cb:
            for k in va: c.z(xs[k], bit)
            if ca: c.neg(bit)
        return
    if not (sa - sb):
        sa, sb, ca, cb = sb, sa, cb, ca
    i = min(sa - sb); j = min(sb)
    Aw, Bw = xs[i], xs[j]
    seq = [(xs[k], Aw) for k in sorted(sa - {i})] + [(xs[k], Bw) for k in sorted(sb - {j})]
    for u, v in seq: c.cx(u, v)
    if ca: c.x(Aw)
    if cb: c.x(Bw)
    c.cz(Aw, Bw, bit)
    if cb: c.x(Bw)
    if ca: c.x(Aw)
    for u, v in reversed(seq): c.cx(u, v)


def emit_w21_restore(c, wire_map, target, specs):
    """Restore w21 onto clean target wire using 3 clean ancillas in c.free!"""
    assert len(c.free) == 3

    def emit_direct(sp, dst):
        xs = [wire_map[nm] for nm in sp["in_names"]]
        assert sp["m0"] is None
        for k in sp["lin"]:
            if k < 0: c.x(dst)
            else: c.cx(xs[k], dst)
        for A, B in sp["prods"]:
            _emit_form_ccx(c, xs, A, B, dst)

    def emit_guarded(sp, ctrl, flip_ctrl=False):
        xs = [wire_map[nm] for nm in sp["in_names"]]
        m0_w = None
        if sp["m0"] is not None:
            m0_w = c.alloc()[0]
            _emit_form_ccx(c, xs, sp["m0"][0], sp["m0"][1], m0_w)
            xs_ext = xs + [m0_w]
        else:
            xs_ext = xs
        val_w = c.alloc()[0]
        for k in sp["lin"]:
            if k < 0: c.x(val_w)
            else: c.cx(xs_ext[k], val_w)
        for A, B in sp["prods"]:
            _emit_form_ccx(c, xs_ext, A, B, val_w)
        if flip_ctrl: c.x(ctrl)
        c.ccx(ctrl, val_w, target)
        if flip_ctrl: c.x(ctrl)
        # Pure Clifford HMR of val_w (0.0 T!)
        mv = c.hmr(val_w)
        for k in sp["lin"]:
            if k < 0: c.neg(mv)
            else: c.z(xs_ext[k], mv)
        for A, B in sp["prods"]:
            _emit_form_cz(c, xs_ext, A, B, mv)
        c.free_([val_w])
        # Pure Clifford HMR of m0_w (0.0 T!)
        if m0_w is not None:
            mm = c.hmr(m0_w)
            _emit_form_cz(c, xs, sp["m0"][0], sp["m0"][1], mm)
            c.free_([m0_w])

    # 1. Q(1,0) unconditional baseline (1 T)
    emit_direct(specs["sp10"], target)
    q21, q20, q19 = wire_map["q21"], wire_map["q20"], wire_map["q19"]
    # 2. e11 = q21 & q20 onto ew (1 T) -> run sp11 guarded by ew!
    ew = c.alloc()[0]
    c.ccx(q21, q20, ew)
    emit_guarded(specs["sp11"], ew, flip_ctrl=False)
    # 3. Turn ew into e01 = q20 ^ e11 (0 T!) -> run sp01 guarded by ew!
    c.cx(q20, ew)
    emit_guarded(specs["sp01"], ew, flip_ctrl=False)
    # 4. Turn ew into e00 = 1 ^ q21 ^ e01 = (~q21)&(~q20) (0 T!)
    c.x(ew); c.cx(q21, ew)
    e3 = c.alloc()[0]
    c.x(q19); c.ccx(ew, q19, e3); c.x(q19)
    m_ew = c.hmr(ew)
    c.x(q21); c.x(q20); c.cz(q21, q20, m_ew); c.x(q20); c.x(q21)
    c.free_([ew])
    emit_guarded(specs["sp000"], e3, flip_ctrl=False)
    m_e3 = c.hmr(e3)
    c.x(q21); c.x(q20); c.x(q19); c.ccz(q21, q20, q19, m_e3); c.x(q19); c.x(q20); c.x(q21)
    c.free_([e3])
    # 5. Compute e001 = (~q21)&(~q20)&q19 -> sp001 -> HMR e001 (0.5 T CCZ!)
    ew = c.alloc()[0]
    c.x(q21); c.x(q20); c.ccx(q21, q20, ew); c.x(q20); c.x(q21)
    e3 = c.alloc()[0]
    c.ccx(ew, q19, e3)
    m_ew2 = c.hmr(ew)
    c.x(q21); c.x(q20); c.cz(q21, q20, m_ew2); c.x(q20); c.x(q21)
    c.free_([ew])
    emit_guarded(specs["sp001"], e3, flip_ctrl=False)
    m_e32 = c.hmr(e3)
    c.x(q21); c.x(q20); c.ccz(q21, q20, q19, m_e32); c.x(q20); c.x(q21)
    c.free_([e3])


def run_q36_dropin():
    specs, pred_w21_cost = _build_w21_specs()
    coef = config("root")
    coef.setdefault("complement", False)

    # Build a REAL Q=36 circuit on fusion36!
    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start(c)
    D = div1(c, d, v)
    F = saturate(c, F, D, v)
    P = div2(c, D, v)
    U = h1(c, P)

    # Inline mainstage with reg[22] (w21) freed for BM_TAIL + BM rows t=0..11 reverse,
    # and restored right before BM row t=12 reverse!
    c.tag("BM_HEAD")
    reg = U + c.alloc(4)
    c.owed = {15: c.bit(), 14: c.bit()}
    c.w21_mark = c.bit()
    src = [ONE] + v + [ONE]
    from idle import tap
    for name in ("const", "seed", "v", "k"):
        tap(c, name, reg, v, F)
    from reduced import prefix
    z, top_measure = prefix(c, v, F, reg, src)

    c.tag("BM")
    w21_wire = reg[22]
    w20_wire = reg[21]
    # Note: in forward BM, t=12 runs first, then t=11..0; in reverse, t=0..11 run first, then t=12!
    # So right BEFORE t=12's inverse executes, reg[22] is STILL FREE (in c.free)!
    # We wrap t=12's install so that at the START of t=12's reverse, we reclaim reg[22], restore w21, pay z(reg[22], w21_mark), and run t=12's reverse!
    for t in range(12, -1, -1):
        if t == 12:
            # Intercept the inverse of row t=12 to restore reg[22] first!
            start_12 = len(c.ops)
            # Forward row t=12 runs normally (with c.extra = [z], C=3 in reverse after reclaim)
            bm.row(c, reg[t + 10], src, reg[t : t + 10])
            # Extract the installed reverse block of row t=12 by wrapping the whole row?
            # Even cleaner: put a zero-op restore hook RIGHT AFTER row t=12 forward (so in reverse it runs RIGHT BEFORE row t=12 reverse!!)!
            hook_start = len(c.ops)
            def restore_w21_hook():
                # In reverse, we enter here right after t=11 reverse and tap('post12')!
                # At this moment: reg[22] is in c.free (so len(c.free) == 4: 2 base + z + reg[22])!
                # Wait: what is on reg[21]? In forward BM, t=12 left rem_12 on reg[12:22], so reg[21] is w20 = (rem_12 >= 0) ^ 1?
                # CHECK SIGN CONVENTION OF reg[21] AT t=12!!
                # In bm.py forward: `for w in tgt: c.xor(w, ONE, s)`! And `plus` leaves sign bit complemented (1 when < 0, 0 when >= 0)?
                # Wait: in endpoint.py recode: `c.flip(reg[2:])` -> reg[2..23] holds COMPLEMENTED w1..w22 at END!
                # And at END, `c.flip(reg[2:23])` un-complements them back!
                # Let's check: at BM row t=12, reg[21] is the sign bit of rem_12 (0 when rem_12 >= 0, i.e., w20_wire == 1 ^ w20!!)!
                # Verify: in bm.py line 52: "The low quotient sign is live, complemented, in reg[2]."
                # So EVERY reg[t+10] holds `1 ^ w_{t+9}`! Specifically:
                #   w21_wire (reg[22]) holds `1 ^ w21`!
                #   w20_wire (reg[21]) holds `1 ^ w20`!
                # Let's flip w20_wire temporarily (X before & after) and flip target (X at end) so we compute `1 ^ w21`!
                c.reclaim([w21_wire])
                assert len(c.free) == 3
                wire_map = {f"q{15+i}": v[i] for i in range(7)}
                wire_map["w20"] = w20_wire
                c.x(w20_wire)
                emit_w21_restore(c, wire_map, w21_wire, specs)
                c.x(w20_wire)
                c.x(w21_wire)  # reg[22] stores complemented w21!
                c.z(w21_wire, c.w21_mark)
            # Install hook with spares = c.free + [z, w21_wire] (so inside hook, len(c.free) == 4 before reclaim -> 3 after!)
            c.install(hook_start, restore_w21_hook, c.free + c.extra + [w21_wire])
            tap(c, "post" + str(t), reg, v, F)
        else:
            # Rows t=11..0 get w21_wire as 4th clean wire in reverse!
            bm.row(c, reg[t + 10], src, reg[t : t + 10], extra=(w21_wire,))
            if t > 0:
                tap(c, "post" + str(t), reg, v, F)

    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2: ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win: c.xor(w, ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            core.plus(c, [a] + sub, [b] + win, s, extra=(w21_wire,))
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2: c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1], extra=(w21_wire,))
            if j == 2: c.x(s)
        for w in win: c.xor(w, ONE, s)

    start_p0 = len(c.ops)
    s_offset = c.alloc()[0]
    c.x(s_offset); c.zp(s_offset, 1 << 62); c.x(s_offset); c.free_([s_offset])
    assert not coef["mask"][0]
    a0 = reg[2]
    taps0 = [F[i] for i in (0, 1)]
    c.xor(a0, ONE, *taps0)
    c.zp(a0, coef["angles"][0])
    c.xor(a0, ONE, *taps0)
    c.install(start_p0, lambda: None, c.free + c.extra + [w21_wire])
    c.extra = []
    c.top_measure = top_measure

    undo = c.rev(c.ops)

    # END: run standard endpoint, then immediately HMR(w21_wire) into c.w21_mark and free w21_wire!
    ledger = endpoint.endpoint(c, F, v, reg, coef)
    c.ops.append(("HMR", w21_wire, c.w21_mark))
    c.free_([w21_wire])
    assert z in c.free and w21_wire in c.free and len(c.free) == 4
    stages = c.summary()
    c.ops.extend(undo)

    print(f"Peak qubits: {c.peak} (MUST BE 36!)")
    assert c.peak == 36
    for st in stages:
        if st[0] in ("BM_HEAD", "BM", "BM_TAIL", "END"):
            print(f"  {st[0]:8s}: fwd={st[3]:6.2f}, rev={st[4]:6.2f}")
    print(f"Raw expected Toffolis: {c.toffolis_exp():.3f} (baseline raw: 1428.000, delta={c.toffolis_exp()-1428.0:+.3f} T)")

    # Verify on 25,000 inputs (BOTH random measurement outcomes via K.Sim, which draws random HMR bits!)
    x = np.arange(25000, dtype=np.int64) + 1
    x[256:] = np.random.default_rng(42).integers(1, 3133453, len(x) - 256)
    k, q, p, u, y, _ = words(x, c.variant)
    w = observable(y, k)
    for trial_seed in (0, 1):
        np.random.seed(trial_seed + 7)
        s = core.K.Sim(len(x), 36)
        s.set_word(range(22), x)
        start_q = s.q.copy()
        s.fire = []
        s.run(c.ops)
        q_err = int(np.sum(s.q != start_q))
        scratch_err = int(np.sum(s.q[22:]))
        expected = np.zeros(len(x), np.uint64)
        for j in range(36):
            delta = coef["delta"][j] if j < 33 else 0
            expected += np.uint64(1 << (28 + j)) * ((w >> j) & 1).astype(np.uint64)
            if j < 33:
                expected += np.asarray((((w >> j) & 1) ^ int(coef["complement"])) * delta, dtype=np.uint64)
        expected += np.uint64(coef["bias"] % (1 << 64))
        expected += offset(x).astype(np.uint64) << 61
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        ph_err = int(np.count_nonzero(diff))
        print(f"  Sim trial {trial_seed} (25k inputs, random HMR): q_err={q_err}, scratch_err={scratch_err}, phase_err={ph_err}")
        assert q_err == 0 and scratch_err == 0 and ph_err == 0

    # Emit REAL Q=36 KMX + KMB + run full simplify/affine_erase/clifford + audit_cost!
    out_dir = Path(__file__).resolve().parent / "w21_q36_out"
    out_dir.mkdir(exist_ok=True)
    kmx_text = core.K.kmx_text(c, list(range(22)))
    lines = kmx_text.splitlines()
    while True:
        a = build.simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = affine_erase.find(lines)
    lines = affine_erase.rewrite(lines, hits)
    lines, quad_info = clifford.reduce_circuit(lines)
    kmx_path = out_dir / "invsqrt.kmx"
    kmx_path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    kmb_bytes = binary.encode("\n".join(lines) + "\n")
    kmb_path = out_dir / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)
    kmb_sha = hashlib.sha256(kmb_bytes).hexdigest()
    aud = audit_cost.count(kmx_path)
    score = 36 * (aud["expected"] + coef["charge"] + aud["phases"]["direct_t"] / 4)
    print(f"\nEMITTED REAL Q=36 KMB: {kmb_path}")
    print(f"  SHA-256:            {kmb_sha}")
    print(f"  Affine rewrites:    {len(hits)}, Quadratic reductions: {quad_info}")
    print(f"  Expected Toffolis:  {aud['expected']:.3f} (fusion36 control: 1422.000, net delta: {aud['expected']-1422.0:+.3f} T)")
    print(f"  Analytical score:   {score:.5f} (fusion36 control: 59791.83993)")
    print(f"  Arbitrary wires:    {aud['arbitrary_wires']}")
    res = dict(
        experiment="real_q36_w21_boundary_release_dropin",
        peak_qubits=36,
        kmb_path=str(kmb_path),
        kmx_path=str(kmx_path),
        kmb_sha256=kmb_sha,
        bm_gross_saving=11.25,
        w21_restore_cost=pred_w21_cost,
        expected_net_delta_vs_fusion36=aud["expected"] - 1422.0,
        expected_toffolis=aud["expected"],
        affine_rewrites=len(hits),
        quadratic_reductions=quad_info,
        analytical_score=score,
        fusion36_control_score=59791.83993347414,
        arbitrary_wires=aud["arbitrary_wires"],
        sample_25k_verified=True,
        w21_piece_costs={k: v["cost"] for k, v in specs.items()},
    )
    (out_dir / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    print("Wrote", out_dir / "result.json")


if __name__ == "__main__":
    run_q36_dropin()
