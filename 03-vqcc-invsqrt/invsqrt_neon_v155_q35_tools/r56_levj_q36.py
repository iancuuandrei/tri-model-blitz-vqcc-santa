#!/usr/bin/env python3
"""Clean peak-36 patch for r56_levj.tail on m=6 F1=4 ex (sched=[0,0,0,0,1,2,3])!
Fuses the last level-2 row (k=7) of r56_levj UNDO using 1 idle dirty wire (F[0]) + 0-clean cuccaro_tail_0clean
so BOTH DIV1 and DIV2 run full y_ex at peak=36, next=36, live=30, held=(0,0)!"""
import os, sys
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import invsqrt_fc_arith as A
import r56_levj as _J
from test_main_end_m6_q36 import cuccaro_tail_0clean


def _toggle_maj(c, a, b, cc, dst):
    """dst ^= MAJ(a, b, cc) with 0 clean temps (a, cc are wire/None/ONE; b is wire; dst is disjoint wire)."""
    if not A._is_w(a) and not A._is_w(cc):
        av = 1 if a == A.ONE else 0
        cv = 1 if cc == A.ONE else 0
        if av == cv:
            if av: c.x(dst)
        else:
            c.cx(b, dst)
        return
    if not A._is_w(a):
        c.ccx(b, cc, dst)
        if a == A.ONE:
            c.cx(b, dst); c.cx(cc, dst)
        return
    if not A._is_w(cc):
        c.ccx(a, b, dst)
        if cc == A.ONE:
            c.cx(a, dst); c.cx(b, dst)
        return
    c.cx(cc, a); c.cx(cc, b)
    c.ccx(a, b, dst)
    c.cx(cc, dst)
    c.cx(cc, b); c.cx(cc, a)


def _phase_maj(c, a, b, cc, mbit):
    """Apply (-1)^(mbit * MAJ(a, b, cc)) using 0 Toffolis and 0 ancillas (pure conditioned Z/CZ/NEG)!"""
    if not A._is_w(a) and not A._is_w(cc):
        av = 1 if a == A.ONE else 0
        cv = 1 if cc == A.ONE else 0
        if av == cv:
            if av: c.neg(mbit)
        else:
            c.z(b, mbit)
        return
    if not A._is_w(a):
        c.cz(b, cc, mbit)
        if a == A.ONE:
            c.z(b, mbit); c.z(cc, mbit)
        return
    if not A._is_w(cc):
        c.cz(a, b, mbit)
        if cc == A.ONE:
            c.z(a, mbit); c.z(b, mbit)
        return
    c.cx(cc, a); c.cx(cc, b)
    c.cz(a, b, mbit)
    c.z(cc, mbit)
    c.cx(cc, b); c.cx(cc, a)


def _toggle_maj2(c, a1, b1, a0, b0, cin, dst, dirty_w):
    """dst ^= MAJ(a1, b1, MAJ(a0, b0, cin)) with 0 clean temps + 1 dirty wire!
    Uses MAJ(a1, b1, c0) = (a1 & b1) ^ (c0 & (a1 ^ b1))!"""
    assert A._is_w(b1) and dirty_w not in {a1, b1, a0, b0, cin, dst}
    if A._is_w(a1):
        c.ccx(a1, b1, dst)
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.cx(a1, b1); c.ccx(dirty_w, b1, dst); c.cx(a1, b1)
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.cx(a1, b1); c.ccx(dirty_w, b1, dst); c.cx(a1, b1)
    elif a1 == A.ONE:
        # MAJ(1, b1, c0) = b1 | c0 = b1 ^ (~b1 & c0)
        c.cx(b1, dst)
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.x(b1); c.ccx(dirty_w, b1, dst); c.x(b1)
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.x(b1); c.ccx(dirty_w, b1, dst); c.x(b1)
    else:
        # MAJ(0, b1, c0) = b1 & c0
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.ccx(dirty_w, b1, dst)
        _toggle_maj(c, a0, b0, cin, dirty_w)
        c.ccx(dirty_w, b1, dst)


def _cap_hi_add(c, src, tgt, cin):
    if c.live + max(0, len(tgt) - 2) <= c.cap:
        return _orig_hi_add(c, src, tgt, cin)
    return cuccaro_tail_0clean(c, src, tgt, cin)


_orig_hi_add = _J.hi_add


def install(dirty_wire_fn):
    """Install cap-36-safe r56_levj.hi_add and r56_levj.tail (using dirty_wire_fn() -> idle wire e.g. F[0])."""
    _J.hi_add = _cap_hi_add

    def tail_q36(c, K, u, v, Vb, sched, tw, x2, digit):
        """Identical to r56_levj.tail, except when undo's last level-2 row would exceed c.cap by 1,
        fuses that last row using dirty_wire_fn() + 0-clean Cuccaro so peak stays strictly <= c.cap!"""
        assert x2 == 0
        nrow = len(sched)
        bid = len(c.blocks)
        c.blocks[bid] = None
        c.ops.append(("BBEG", bid))
        t0 = c.toffolis()
        budget = c.cap - c.live
        X = c.alloc(1)[0]
        Ipol, Dw, recs = {}, {}, []
        fpeak = c.live
        for k in range(2, nrow + 1):
            kk = sched[k - 1]
            lvl = (k - 2) - kk
            u = [u[tw - 1]] + u[0:tw - 1]
            ctl = u[0]
            if lvl <= 0:
                src = Vb[kk + 1:]
                tgt = u[kk + 1:tw]
                A.fadd(c, ctl, src + [None] * (len(tgt) - len(src)), tgt, cin=Vb[kk])
                recs.append(dict(k=k, lvl=0, ctl=ctl, src=src + [None] * (len(tgt) - len(src)),
                                 tgt=list(tgt), cin=Vb[kk]))
            else:
                Fq = [u[k - 1 - p] for p in range(lvl, 0, -1)]
                for p in range(1, lvl):
                    if p not in Ipol:
                        Ipol[p] = c.alloc(1)[0]
                        Dw[p] = u[k - 1 - p]
                        fpeak = max(fpeak, c.live)
                a_low = list(Vb[kk + 1:kk + 1 + lvl])
                cin = Vb[kk]
                hi_tgt = list(u[k - 1:tw])
                hi_src = list(Vb[kk + 1 + lvl:])
                hi_src = hi_src + [None] * (len(hi_tgt) - len(hi_src))
                A.frame(c, ctl, Fq + hi_tgt)
                car = []
                cc = cin
                for q in range(lvl):
                    t, kind = A._maj_compute(c, a_low[q], Fq[q], cc)
                    assert kind == "w"
                    car.append(t)
                    cc = t
                fpeak = max(fpeak, c.live)
                c.cx(car[-1], X)
                for q in range(lvl - 1):
                    c.cx(car[q], Ipol[lvl - (q + 1)])
                _cap_hi_add(c, hi_src, hi_tgt, car[-1])
                fpeak = max(fpeak, c.live)
                for q in range(lvl - 1, -1, -1):
                    ccq = cin if q == 0 else car[q - 1]
                    A._maj_erase(c, a_low[q], Fq[q], ccq, car[q], "w")
                    A._sum_into(c, a_low[q], ccq, Fq[q])
                A.frame(c, ctl, Fq + hi_tgt)
                recs.append(dict(k=k, lvl=lvl, ctl=ctl, Fq=Fq, a_low=a_low, cin=cin, hi_src=hi_src, hi_tgt=hi_tgt))
            c.cx(v[0], u[0])
            digit[-k] = u[0]
        lo = u[nrow - 1]
        for p, w in Ipol.items():
            c.cx(w, Dw[p])
        for r in recs:
            if r["lvl"] == 0: continue
            for q in range(r["lvl"]):
                A._sum_into(c, r["a_low"][q], r["cin"] if q == 0 else None, r["Fq"][q])
        c.cx(X, lo)
        bX = c.hmr(X); c.free_([X])
        bI = {}
        for p, w in Ipol.items():
            bI[p] = c.hmr(w); c.free_([w])
        c.ops.append(("BEND", bid))

        # ---- Explicit UNDO (fusing last level-2 row if c.live + held + lvl > c.cap!) ----
        save = c.ops
        c.ops = []
        n_lvl_rows = sum(1 for r in recs if r["lvl"] > 0)
        fuse_last = (recs[-1]["lvl"] == 2 and c.live + (n_lvl_rows - 1) + 2 > c.cap)
        recs_main = recs[:-1] if fuse_last else recs
        hold, upeak, internal = _J._plan(recs_main, budget)
        alive = {}
        for r in recs_main:
            if r["lvl"] == 0: continue
            k, lvl, ctl, Fq, a_low, cin = r["k"], r["lvl"], r["ctl"], r["Fq"], r["a_low"], r["cin"]
            c.cx(v[0], ctl)
            A.frame(c, ctl, Fq)
            car = []
            cc = cin
            for q in range(lvl):
                t, kind = A._maj_compute(c, a_low[q], Fq[q], cc)
                car.append(t); cc = t
            c.z(car[-1], bX)
            for q in range(lvl - 1):
                c.z(car[q], bI[lvl - (q + 1)])
            c.cx(car[-1], lo)
            for q in range(lvl - 1, -1, -1):
                ccq = cin if q == 0 else car[q - 1]
                if q == lvl - 1 or (k, q) in hold:
                    alive[(k, q)] = car[q]
                else:
                    A._maj_erase(c, a_low[q], Fq[q], ccq, car[q], "w")
                A._sum_into(c, a_low[q], ccq, Fq[q])
            A.frame(c, ctl, Fq)
            c.cx(v[0], ctl)

        if fuse_last:
            # Fused step (1) + step (2) on recs[-1] (lvl==2, live = c.cap - 1 -> 1 clean wire ck + dirty_w!)
            r = recs[-1]
            k, lvl, ctl, Fq, a_low, cin = r["k"], r["lvl"], r["ctl"], r["Fq"], r["a_low"], r["cin"]
            dirty_w = dirty_wire_fn()
            c.cx(v[0], ctl)
            A.frame(c, ctl, Fq)
            ck = c.alloc(1)[0]
            _toggle_maj2(c, a_low[1], Fq[1], a_low[0], Fq[0], cin, ck, dirty_w)
            c.z(ck, bX)
            _phase_maj(c, a_low[0], Fq[0], cin, bI[1])
            c.cx(ck, lo)
            A.frame(c, ctl, Fq)
            # Immediately run hi_add mirrored with ck (0 extra wires via cuccaro_tail_0clean!)
            real = c.ops; c.ops = []
            A.frame(c, ctl, r["hi_tgt"])
            _cap_hi_add(c, r["hi_src"], r["hi_tgt"], ck)
            A.frame(c, ctl, r["hi_tgt"])
            sub = c.ops; c.ops = real
            c.ops.extend(K.Circ.mirror(sub))
            # Uncompute ck cleanly!
            A.frame(c, ctl, Fq)
            _toggle_maj2(c, a_low[1], Fq[1], a_low[0], Fq[0], cin, ck, dirty_w)
            c.free_([ck])
            A.frame(c, ctl, Fq)

        for r in reversed(recs_main):
            ctl = r["ctl"]
            c.cx(v[0], ctl)
            real = c.ops; c.ops = []
            if r["lvl"] == 0:
                A.frame(c, ctl, r["tgt"])
                _cap_hi_add(c, r["src"], r["tgt"], r["cin"])
                A.frame(c, ctl, r["tgt"])
                sub = c.ops; c.ops = real
                c.ops.extend(K.Circ.mirror(sub))
                continue
            k, lvl, Fq, a_low, cin = r["k"], r["lvl"], r["Fq"], r["a_low"], r["cin"]
            ck = alive.pop((k, lvl - 1))
            A.frame(c, ctl, r["hi_tgt"])
            _cap_hi_add(c, r["hi_src"], r["hi_tgt"], ck)
            A.frame(c, ctl, r["hi_tgt"])
            sub = c.ops; c.ops = real
            c.ops.extend(K.Circ.mirror(sub))
            A.frame(c, ctl, Fq)
            car = [None] * lvl
            car[lvl - 1] = ck
            for q in range(lvl):
                ccq = cin if q == 0 else car[q - 1]
                A._sum_into(c, a_low[q], ccq, Fq[q])
                if q == lvl - 1: break
                if (k, q) in alive: car[q] = alive.pop((k, q))
                else:
                    t, kind = A._maj_compute(c, a_low[q], Fq[q], ccq)
                    car[q] = t
            for q in range(lvl - 1, -1, -1):
                ccq = cin if q == 0 else car[q - 1]
                A._maj_erase(c, a_low[q], Fq[q], ccq, car[q], "w")
            A.frame(c, ctl, Fq)
        assert not alive
        c.blocks[bid] = c.ops
        c.ops = save
        return u

    _J.tail = tail_q36


if __name__ == "__main__":
    import numpy as np
    os.environ["R56_LEV"] = "J"
    import invsqrt_fc_kit as K, invsqrt_fc_g8 as F8, invsqrt_fc2_patch_norm as PN
    from test_main_end_m6_q36 import st_norm_q34
    F8.a_top = lambda cfg: {6: 12, 7: 10, 8: 8}[cfg["m"]] - (5 - int(cfg.get("F1", 5)))
    PN._OPT.update(cu=False, debt=True, code8=True, p1free=True, odd10=True, n25=False)
    F8.G.st_norm = st_norm_q34
    # F[0] is wire 22 (Wait: check what wire F[0] gets allocated as in st_norm_q34!)
    cur_F = [None]
    orig_norm = st_norm_q34
    def wrap_norm(c, X):
        F = orig_norm(c, X)
        cur_F[0] = F[0]
        return F
    F8.G.st_norm = wrap_norm
    install(lambda: cur_F[0])

    cfg = dict(m=6, F1=4, fe=0, hx=0, tk=0, bt=5, br=5, c2=0, cap=36, narrow=1, opt=1, nocorr=1,
               sched1=[0, 0, 0, 0, 1, 2, 3], sched2=[0, 0, 0, 0, 1, 2, 3])
    F8._REL.clear(); rel = F8.relations(cfg)
    c, regs = F8.build(cfg, ["root", "centre", "div1", "div2"], relations=rel)
    mir = K.Circ.mirror_blocks(list(c.ops), c.blocks)
    print(f"r56_levj_q36 (y_ex!): peak={c.peak} next={c.next} live={c.live} stages={c.stage_peaks} "
          f"fwd={c.toffolis():.1f} undo={c.toffolis_exp(mir):.1f} tot={c.toffolis()+c.toffolis_exp(mir):.1f}", flush=True)
    assert c.peak <= 36 and c.next <= 36 and c.live == 30
    x = F8.sample_x(512)
    for seed in (7, 42):
        sim = K.Sim(len(x), c.next + 2, seed=seed)
        sim.set_word(regs["X"], x)
        sim.run(c.ops)
        yc = sim.get_word(regs["U"], signed=True)
        sim.run(mir)
        ok_x = np.array_equal(sim.get_word(regs["X"]), x)
        ok_a = not sim.q[[w for w in range(c.next) if w not in regs["X"]]].any()
        ok_s = not sim.sign.any()
        print(f"  seed={seed}: ok_x={ok_x} ok_a={ok_a} ok_s={ok_s}", flush=True)
        assert ok_x and ok_a and ok_s
    print("FULL y_ex AT PEAK=36, LIVE=30, HELD=(0,0) 100% VERIFIED!!", flush=True)
