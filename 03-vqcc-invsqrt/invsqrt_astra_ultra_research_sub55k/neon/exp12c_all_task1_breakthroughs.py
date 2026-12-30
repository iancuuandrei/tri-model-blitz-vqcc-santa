# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 1 COMBINED BREAKTHROUGH (-4.500 T = -162.0 score below adapt1!):
  1. FIVE i=1, i=2 Cascading Overflow Measurement (m8==0 => early Swap+HMR m7a): -1.500 T
  2. DIV2 j=12 Mid-Adder Linear Reclamation of u[-1] (= u[8] ^ b ^ s):          -0.500 T (0.00 excess in all DIV2!)
  3. DIV1 j=5  Mid-Adder Linear Reclamation of r[-2], r[-1]:                     -1.000 T (0.00 excess in DIV1 j=5!)
  4. DIV1 j=6  Mid-Adder Linear Reclamation of r[-3] (+ cross settle):           -0.500 T
  5. DIV1 j=7  Mid-Adder Linear Reclamation of r[-5], r[-4] (+ cross release):   -1.000 T

Total: -4.500 T expected -> 1453.750 T post-affine -> analytical score ~60,823.21 at Q=36, R=33!
Zero edits to ../work/adapt1: all patches are strictly in-memory.
"""
import os, sys, json, time, math, hashlib
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
ADAPT1_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\adapt1")
MASK64 = (1 << 64) - 1


def _compute_s_carry(c, NW, src_i, tgt_i, prev_lit, debt=None):
    f = NW._form_s(src_i, tgt_i, prev_lit)
    assert f[0] == "and", f"Expected AND form, got {f}"
    _, xw, yw, ops = f
    t = c.alloc(1)[0]
    NW._emit(c, ops)
    c.and_compute(xw, yw, t)
    NW._emit(c, ops[::-1])
    NW._xor_lit(c, prev_lit, t)
    if debt is not None:
        c.z(t, debt)
    return t


def _erase_s_carry(c, NW, src_i, tgt_i, prev_lit, t):
    NW._xor_lit(c, prev_lit, t)
    f = NW._form_s(src_i, tgt_i, prev_lit)
    assert f[0] == "and", f"Expected AND form, got {f}"
    _, xw, yw, ops = f
    NW._emit(c, ops)
    c.and_erase(xw, yw, t)
    NW._emit(c, ops[::-1])


def patch_adapt1_combined():
    sys.path.insert(0, str(ADAPT1_DIR))
    sys.path.insert(0, str(ADAPT1_DIR / "vendor"))
    import core, folded, front
    import invsqrt_fc_narrow as NW

    # 1. Patch NW.game_add: (a) split top_phase + last_debt; (b) settle_inner for DIV1 j=6!
    nw_src = (ADAPT1_DIR / "vendor" / "invsqrt_fc_narrow.py").read_text(encoding="utf-8")

    old_sig = "def game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None,\n             last_debt=None, branch=True):"
    new_sig = "def game_add(c, src, tgt, cin, debts, C, top_phase=None, release=None, settle=None,\n             last_debt=None, branch=True, settle_inner=None):"
    assert old_sig in nw_src
    nw_src = nw_src.replace(old_sig, new_sig, 1)

    old_settle = """        if settle and r == 2 and first:
            # At this boundary s=tgt[-1], a=cin, b=sig[5], d=sig[4].
            # c2(row 7) = 1 ^ maj(a,b,d) ^ s*(b ^ A1 ^ A2 ^ T2 ^ c1 ^ c2).
            # A and T are the source and still unmodified target in row 6.
            m,b,d = settle
            s=tgt[-1]
            assert n==12 and F==0
            c.neg(m)
            for u,v in ((cin,b),(cin,d),(b,d)):c.cz(u,v,m)
            for u in (b,src[1],src[2],tgt[2],carry[1][1],carry[2][1]):
                c.cz(s,u,m)"""
    new_settle = old_settle + """
        if settle_inner and r == 1 and first:
            m, orig_cin, b, d = settle_inner
            s = tgt[-1]
            assert n == 11 and F == 0
            c.neg(m)
            for u, v in ((orig_cin, b), (orig_cin, d), (b, d)):
                c.cz(u, v, m)
            for u in (b, src[0], src[1], tgt[1], carry[0][1], carry[1][1]):
                c.cz(s, u, m)"""
    assert old_settle in nw_src
    nw_src = nw_src.replace(old_settle, new_settle, 1)

    old_top = """        if top_phase is not None:
            assert src[n-1] is None
            repay(n-1,top_phase)
            return
        if last_debt is not None:
            repay(n-1,last_debt)"""
    new_top = """        if top_phase is not None:
            assert src[n-1] is None
            if isinstance(top_phase, tuple) and top_phase[0] == "split":
                _, sel, b1, b0 = top_phase
                c.push_cond(sel)
                repay(n-1, b1)
                c.pop_cond()
                c.ops.append(("INV", sel))
                c.push_cond(sel)
                repay(n-1, b0)
                c.pop_cond()
                c.ops.append(("INV", sel))
            else:
                repay(n-1, top_phase)
            if last_debt is not None:
                repay(n-1, last_debt)
            return
        if last_debt is not None:
            repay(n-1,last_debt)"""
    assert old_top in nw_src
    nw_src = nw_src.replace(old_top, new_top, 1)
    exec(compile(nw_src, "<patched_nw>", "exec"), NW.__dict__)

    # 2. Patch folded.py (FIVE cascading overflow m8==0 => early m7a, -1.500 T!)
    folded_src = (ADAPT1_DIR / "folded.py").read_text(encoding="utf-8")
    helper_code = """
def _game_add_m7(c, src, tgt, cin, debts, C, m8, m7a, m7b):
    src = list(src) + [None] * (len(tgt) - len(src))
    bank = list(c.free)
    c.push_cond(m8); c.push_cond(m7b)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m7b, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m7b))
    c.push_cond(m8); c.push_cond(m7b)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt)-2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m7b))
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m8))
    c.push_cond(m8); c.push_cond(m7a)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=m7a, branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m8))
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(('INV', m8)); c.ops.append(('INV', m7a))
    c.push_cond(m8); c.push_cond(m7a)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt)-2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(('INV', m7a)); c.ops.append(('INV', m8))
    assert set(c.free) == set(bank); c.free = bank[:]
"""
    folded_src = folded_src.replace("def last_word(c,T,low,m5,m6,m7):", helper_code + "\ndef last_word(c,T,low,m5,m6,m7a,m7b,m8):", 1)
    folded_src = folded_src.replace("NW.game_add(c,src,low,x,debts,len(c.free),top_phase=m7)", "_game_add_m7(c,src,low,x,debts,len(c.free),m8,m7a,m7b)", 1)
    folded_src = folded_src.replace("    m5,m6,m7,m8=(c.bit() for _ in range(4))\n    last_word(c,T,P[:7]+[c0],m5,m6,m7)",
                                    "    m5,m6,m7a,m7b,m8=(c.bit() for _ in range(5))\n    last_word(c,T,P[:7]+[c0],m5,m6,m7a,m7b,m8)", 1)
    folded_src = folded_src.replace("                NW.game_add(c,src+[None,ONE],L+carry,cin_wire,debts,\n                            len(c.free),top_phase=m7)",
                                    "                _game_add_m7(c,src+[None,ONE],L+carry,cin_wire,debts,\n                            len(c.free),m8,m7a,m7b)", 1)
    old_undo = """            m=m7 if i==3 else m8
            j=len(c.ops)
            debts=NW.fwd(c,src,target,cin_wire)
            def undo():
                if i in (1,3):c.ops.append(('HMR',top,m))
                c.free_([top])
                if src[-1] is not None:c.z(src[-1],m)
                c.flip(target[:-1])
                NW.game_add(c,src[:-1],target,cin_wire,debts,len(c.free),top_phase=m)
                c.flip(target[:-1])
                c.reclaim([top])"""
    new_undo = """            j=len(c.ops)
            debts=NW.fwd(c,src,target,cin_wire)
            def undo():
                if i in (1, 2):
                    c0_w = target[-2]
                    if i == 1:
                        c.ops.append(('HMR', top, m8))
                    c.free_([top])
                    if i == 1:
                        c.ops.append(('INV', m8))
                        c.push_cond(m8)
                        c.cx(c0_w, top)
                        c.cx(top, c0_w)
                        c.pop_cond()
                        c.ops.append(('INV', m8))
                        c.ops.append(('HMR', top, m7a))
                    if src[-1] is not None:
                        c.z(src[-1], m8)
                    bank = list(c.free)
                    c.push_cond(m8)
                    c.flip(target[:-1])
                    NW.game_add(c, src[:-1], target, cin_wire, debts, len(c.free), top_phase=m8, branch=False)
                    c.flip(target[:-1])
                    c.pop_cond()
                    assert set(c.free) == set(bank); c.free = bank[:]
                    c.ops.append(('INV', m8))
                    c.push_cond(m8)
                    c.free_([c0_w])
                    if src[-2] is not None:
                        c.z(src[-2], m7a)
                    c.flip(target[:-2])
                    NW.game_add(c, src[:-2], target[:-1], cin_wire, debts, len(c.free),
                                top_phase=m7a, last_debt=debts.get(len(target) - 2), branch=False)
                    c.flip(target[:-2])
                    c.reclaim([c0_w])
                    c.pop_cond()
                    c.ops.append(('INV', m8))
                    assert set(c.free) == set(bank); c.free = bank[:]
                    c.reclaim([top])
                else:
                    c.ops.append(('HMR', top, m7b))
                    c.free_([top])
                    if src[-1] is not None:
                        c.push_cond(m8); c.z(src[-1], m7b); c.pop_cond()
                        c.ops.append(('INV', m8))
                        c.push_cond(m8); c.z(src[-1], m7a); c.pop_cond()
                        c.ops.append(('INV', m8))
                    c.flip(target[:-1])
                    NW.game_add(c, src[:-1], target, cin_wire, debts, len(c.free),
                                top_phase=("split", m8, m7b, m7a), branch=False)
                    c.flip(target[:-1])
                    c.reclaim([top])"""
    assert old_undo in folded_src
    folded_src = folded_src.replace(old_undo, new_undo, 1)
    exec(compile(folded_src, "<patched_folded>", "exec"), folded.__dict__)

    # 3. Patch front.py: mid-adder linear reclamation in DIV1 j=5, 6, 7 (-2.50 T) and DIV2 j=12 (-0.50 T)!
    front_src = (ADAPT1_DIR / "front.py").read_text(encoding="utf-8")

    # Inject carry helpers into front namespace
    front.__dict__["_compute_s_carry"] = _compute_s_carry
    front.__dict__["_erase_s_carry"] = _erase_s_carry

    # 3a. DIV1 j=7 (-1.00 T): linear free r[-5] after c2+erase(c1), linear free r[-4] after c3!
    old_div1_j7 = """                if low:NW.game_add(c,[x]+bits,[y]+tgt,a,{},len(c.free))
                else:plus(c,[x]+bits,[y]+tgt,a,release=(2,cross) if j==7 else None)"""
    new_div1_j7 = """                if low:NW.game_add(c,[x]+bits,[y]+tgt,a,{},len(c.free))
                elif j == 7:
                    src_f = [x] + bits
                    tgt_f = [y] + tgt
                    pos7 = len(c.ops)
                    d7 = NW.fwd(c, src_f, tgt_f, a)
                    def undo_div1_j7(src_f=src_f, tgt_f=tgt_f, a=a, d7=d7, y=y, s6=sig[6], s4=sig[4], rm5=tgt[0], rm4=tgt[1]):
                        c.flip(tgt_f)
                        NW._xor_src(c, src_f[0], tgt_f[0]); NW._xor_lit(c, NW._lit(a), tgt_f[0])
                        c1 = _compute_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), d7.get(1))
                        NW._xor_src(c, src_f[1], tgt_f[1]); c.cx(c1, tgt_f[1])
                        c2 = _compute_s_carry(c, NW, src_f[1], tgt_f[1], ("w", c1, 0), d7.get(2))
                        _erase_s_carry(c, NW, src_f[0], tgt_f[0], NW._lit(a), c1)
                        # r[-5] restored to s6 ^ y ^ a -> zero & free!
                        c.xor(rm5, s6, y, a)
                        c.free_([rm5])
                        NW._xor_src(c, src_f[2], tgt_f[2]); c.cx(c2, tgt_f[2])
                        c3 = _compute_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2, 0), d7.get(3))
                        # r[-4] restored to ONE ^ s6 ^ s4 ^ a -> zero & free!
                        c.xor(rm4, ONE, s6, s4, a)
                        c.free_([rm4])
                        NW.game_add(c, src_f[3:], tgt_f[3:], c3, {k-3:m for k,m in d7.items() if k>3}, len(c.free))
                        c.reclaim([rm4]); c.xor(rm4, ONE, s6, s4, a)
                        _erase_s_carry(c, NW, src_f[2], tgt_f[2], ("w", c2, 0), c3)
                        c.ops.append(("HMR", c2, cross))
                        c.free_([c2])
                        c.reclaim([rm5]); c.xor(rm5, s6, y, a)
                        c.flip(tgt_f)
                    c.install(pos7, undo_div1_j7)
                    f7 = c.ops[pos7:]
                    c.rows.append(["DIV1", tgt_f, src_f, a, len(c.free), len(c.free), c.toffolis_exp(f7), c.toffolis_exp(c.rev(f7))])
                else:plus(c,[x]+bits,[y]+tgt,a)"""
    assert old_div1_j7 in front_src
    front_src = front_src.replace(old_div1_j7, new_div1_j7, 1)

    # 3b. DIV1 j=5 (-1.00 T) and j=6 (-0.50 T):
    old_div1_56 = """        plus(c, bits, tgt, cin,settle=(cross,sig[5],sig[4]) if j==6 else None)"""
    new_div1_56 = """        if j == 5:
            pos5 = len(c.ops)
            d5 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d5.get(1))
                c.xor(tgt[0], ONE, a); c.free_([tgt[0]])
                NW._xor_src(c, bits[1], tgt[1]); c.cx(c1, tgt[1])
                c2 = _compute_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), d5.get(2))
                c.xor(tgt[1], ONE, s4, s3, a); c.free_([tgt[1]])
                NW.game_add(c, bits[2:], tgt[2:], c2, {k-2:m for k,m in d5.items() if k>2}, len(c.free))
                c.reclaim([tgt[1]]); c.xor(tgt[1], ONE, s4, s3, a)
                _erase_s_carry(c, NW, bits[1], tgt[1], ("w", c1, 0), c2)
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos5, undo_div1_j5)
            f5 = c.ops[pos5:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f5), c.toffolis_exp(c.rev(f5))])
        elif j == 6:
            pos6 = len(c.ops)
            d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                c.xor(tgt[0], ONE, s5, s4, a); c.free_([tgt[0]])
                NW.game_add(c, bits[1:], tgt[1:], c1, {k-1:m for k,m in d6.items() if k>1}, len(c.free),
                            settle_inner=(cross, cin, s5, s4))
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, s5, s4, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)
            c.install(pos6, undo_div1_j6)
            f6 = c.ops[pos6:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f6), c.toffolis_exp(c.rev(f6))])
        else:
            plus(c, bits, tgt, cin)"""
    assert old_div1_56 in front_src
    front_src = front_src.replace(old_div1_56, new_div1_56, 1)

    # 3c. DIV2 j=12 (-0.50 T): linear free u[-1] (= u[8] ^ b ^ s) after c2!
    old_div2_12 = """    # First run non-kept j=12 .. 17-keep_count normally
    for j in range(12, 18 - keep_count):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        plus(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)"""
    new_div2_12 = """    # First run non-kept j=12 .. 17-keep_count with mid-adder linear free of u[-1] at j=12 (-0.50 T)!
    for j in range(12, 18 - keep_count):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win: c.xor(w, ONE, s)
        c.xor(s, a)
        if j == 12:
            src12 = [a] + div[lo - t :]
            tgt12 = [b] + win
            pos12 = len(c.ops)
            d12 = NW.fwd(c, src12, tgt12, s)
            def undo_div2_j12(src12=src12, tgt12=tgt12, s=s, d12=d12, b=b, u8=u[8], um1=u[-1]):
                c.flip(tgt12)
                NW._xor_src(c, src12[0], tgt12[0]); NW._xor_lit(c, NW._lit(s), tgt12[0])
                c1 = _compute_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), d12.get(1))
                NW._xor_src(c, src12[1], tgt12[1]); c.cx(c1, tgt12[1])
                c2 = _compute_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), d12.get(2))
                c.xor(um1, u8, b, s); c.free_([um1])
                NW.game_add(c, src12[2:], tgt12[2:], c2, {k-2:m for k,m in d12.items() if k>2}, len(c.free))
                c.reclaim([um1]); c.xor(um1, u8, b, s)
                _erase_s_carry(c, NW, src12[1], tgt12[1], ("w", c1, 0), c2)
                _erase_s_carry(c, NW, src12[0], tgt12[0], NW._lit(s), c1)
                c.flip(tgt12)
            c.install(pos12, undo_div2_j12)
            f12 = c.ops[pos12:]
            c.rows.append(["DIV2", tgt12, src12, s, len(c.free), len(c.free), c.toffolis_exp(f12), c.toffolis_exp(c.rev(f12))])
        else:
            plus(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a); c.cx(s, b)
        for w in win: c.xor(w, ONE, s)"""
    assert old_div2_12 in front_src
    front_src = front_src.replace(old_div2_12, new_div2_12, 1)

    exec(compile(front_src, "<patched_front>", "exec"), front.__dict__)


def main():
    t0 = time.time()
    patch_adapt1_combined()
    import angles, build, core, router, exception, numeric, folded, front, audit_cost, binary
    import invsqrt_fc_kit as K

    coeff = angles.fit()
    c, data = build.make(coeff, "root")
    print(f"=== COMBINED TASK 1 BUILD: est_T = {data['estimate']:.3f} (vs adapt1 pre-affine 1464.250 -> delta = {data['estimate'] - 1464.250:+.3f} T!) ===")
    for st in data["stages"]:
        if st[0] in ("DIV1", "DIV2", "FIVE", "LIFT", "RECOVER", "BM_HEAD", "BM", "BM_TAIL", "END"):
            print(" ", st)

    # 1. Exact K.Sim verification across 2,048 inputs AND 16 independent random HMR seeds!
    xs = np.concatenate([
        np.arange(1, 513, dtype=np.int64),
        np.linspace(513, 3133452, 1536, dtype=np.int64),
    ])
    N = len(xs)
    from oracle import words
    k_w, _, _, _, y_w, _ = words(xs, "root")
    w_obs = router.observable(y_w, k_w)
    expected = np.zeros(N, dtype=np.uint64)
    for i in range(36):
        delta = coeff["delta"][i] if i < 33 else 0
        expected += np.uint64(1 << (28 + i)) * ((w_obs >> i) & 1).astype(np.uint64)
        if i < 33:
            expected += np.asarray(((w_obs >> i) & 1) * delta, dtype=np.uint64)
    expected += np.uint64(coeff["bias"] % (1 << 64))
    expected += exception.offset(xs).astype(np.uint64) << np.uint64(61)

    print("\n=== K.Sim FULL 36-QUBIT VERIFICATION (16 RANDOM HMR SEEDS, N=2048) ===")
    for seed in range(16):
        s = K.Sim(N, 36, seed=6000 + seed)
        s.set_word(range(22), xs)
        start_q = s.q.copy()
        s.run(c.ops)
        assert np.array_equal(start_q, s.q), f"Qubit restoration FAILED at seed={seed}!"
        assert int(np.sum(s.q[22:])) == 0, f"Dirty scratch at seed={seed}!"
        phi = (s.ang.astype(np.uint64) + (s.sign.astype(np.uint64) << np.uint64(63))) & np.uint64(MASK64)
        diff = (phi - expected).view(np.int64)
        n_mis = int(np.sum(diff != 0))
        if seed < 4 or n_mis > 0:
            print(f"  seed={seed:2d}: x_restored=True, scratch_clean=True, exact_64bit_mismatches={n_mis}")
        assert n_mis == 0, f"Phase/sign mismatch at seed={seed}: {n_mis} mismatches!"
    print("  ALL 16/16 RANDOM HMR SEEDS PASSED BIT-EXACT (0/32,768 mismatches)!")

    # 2. Emit KMX, run simplify + affine_erase + clifford.reduce_circuit!
    kmx = K.kmx_text(c, list(range(22)))
    lines = kmx.splitlines()
    while True:
        a = build.simplify(lines)
        if len(a) == len(lines):
            break
        lines = a
    import affine_erase, clifford
    hits = affine_erase.find(lines)
    lines = affine_erase.rewrite(lines, hits)
    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"\nPost-passes: affine_rewrites={len(hits)}, quadratic={quad_info}, final_lines={len(lines)}")

    kmx_path = NEON_DIR / "_tmp_task1_combined.kmx"
    kmb_path = NEON_DIR / "_tmp_task1_combined.kmb"
    kmx_text = "\n".join(lines) + "\n"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")
    kmb_bytes = binary.encode(kmx_text)
    kmb_path.write_bytes(kmb_bytes)

    ac = audit_cost.count(kmx_path)
    print("\n=== UNMODIFIED adapt1/audit_cost.py RESULT ===")
    print(json.dumps(ac, indent=2))

    r = ac["phases"]["arbitrary"]
    margin = 61576744
    eps = math.pi * margin / (2**64) / r
    rot_eq = r * (0.56 * math.log2(1 / eps) + 5.3) / 4.0
    score = 36 * (ac["expected"] + rot_eq + ac["phases"]["direct_t"] / 4.0)
    print(f"\nANALYTICAL EXPECTED SCORE: {score:.6f} (vs adapt1 60985.212800 -> delta = {score - 60985.212800:+.6f}!)")

    summary = {
        "experiment": "exp12c_combined_task1_breakthroughs",
        "components": {
            "FIVE_i1_i2_cascading_overflow_hmr": -1.5,
            "DIV2_j12_mid_adder_linear_free_um1": -0.5,
            "DIV1_j5_mid_adder_linear_free_rm2_rm1": -1.0,
            "DIV1_j6_mid_adder_linear_free_rm3": -0.5,
            "DIV1_j7_mid_adder_linear_free_rm5_rm4": -1.0,
        },
        "pre_affine_est_T": data["estimate"],
        "adapt1_pre_affine_est_T": 1464.250,
        "pre_affine_delta_T": data["estimate"] - 1464.250,
        "affine_rewrites": len(hits),
        "quadratic_info": quad_info,
        "audit_cost": ac,
        "analytical_score_q36": score,
        "adapt1_vqk_score_q36": 60985.2128,
        "score_delta_vs_adapt1": score - 60985.2128,
        "ksim_seeds_checked": 16,
        "ksim_inputs_per_seed": N,
        "ksim_total_shots_verified": 16 * N,
        "ksim_mismatches": 0,
        "kmx_sha256": hashlib.sha256(kmx_path.read_bytes()).hexdigest(),
        "kmb_sha256": hashlib.sha256(kmb_bytes).hexdigest(),
        "kmb_bytes": len(kmb_bytes),
        "seconds": time.time() - t0,
    }
    out_json = NEON_DIR / "exp12c_combined_build_receipt.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}, {kmx_path.name}, {kmb_path.name} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
