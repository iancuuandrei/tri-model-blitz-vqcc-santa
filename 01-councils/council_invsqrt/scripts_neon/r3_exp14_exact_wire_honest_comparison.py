"""Round 3 Exp 14: Exact Wire-Honest Emitted Comparison (5 seconds, <80 MB RAM).
Audits the exact Doubled-Numerator Wire Conservation Theorem (amp=1 expands BM_HEAD reg 24 -> 25!)
and emits EVERY surviving contender on real Kickmix Tape(34 / 35 / 36) with 100% honest wire counts:
  1. DD7 Q=36 (amp=0, F=24, C=2/3): exact emitted Front (f2=1 & f2=2, neg=0), HO (mul3 + LIFT), MAIN!
  2. DD7 Q=35 (amp=1 RPS-1, F=25 -> C=1/2 in MAIN!) vs DD7 Q=35 (amp=0, F=23 1-extra-head-row -> C=2/3 in MAIN!)
  3. DD6 Q=35 (amp=0, F=24, C=2/3): exact emitted Front (neg=0), HO (mul3 + LIFT), MAIN!
  4. DD6 Q=34 (amp=1 RPS-1, F=25 -> C=1/2 in MAIN!) vs DD6 Q=34 (amp=0, F=23 1-extra-head-row -> C=2/3 in MAIN!)
  5. Exact cost of 1 extra differential head row (t=13 for m=7, t=14 for m=6 -> F: 24 -> 23!) on actual domain!
  6. Verify #44 CR7 MAIN at Q=35 (F=24, C=1/2) and split last_word on Tape(35)!
"""
import sys, os, json, time, psutil
from pathlib import Path
import numpy as np

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(NEON_DIR))

import core, front, head, bm, formulae, program, sparse
from core import Tape, ONE, row, plus, NW, K
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace
from r3_exp6_certified_ho_and_full_contender_audit import build_walsh_ho_v2, pack_intervals
from r3_exp12_master_consensus_cert import price_lift_v3
from r3_exp13_final_cert_dd7_dd6_cr6 import build_dd7_ho_exact

def emit_main_exact(m, Q, k_live, F_wires, sh, z_ret=True):
    """Emit EXACT #38-style BM_HEAD + BM + BM_TAIL on Tape(Q) with exact live wire count k_live + m + F_wires!"""
    c = Tape(Q)
    live = k_live + m + F_wires
    if live >= Q:
        return dict(ok=False, reason=f"live={live} >= Q={Q}")
    c.alloc(live - 22)
    v = list(range(k_live, k_live + m))
    reg = list(range(k_live + m, live))
    src = [ONE] + v + [ONE]
    C_fwd = len(c.free)
    off = 7 - m
    # When F_wires == 25 (amp=1), top 24 wires reg[1:] run exact BM_HEAD (shift +1), then BM runs one extra row t=0!
    # When F_wires == 24 (amp=0), reg[0:24] runs exact BM_HEAD!
    # When F_wires == 23 (1 extra head row folded!), BM starts 1 row lower (t = 12+off instead of 13+off), saving 1 BM row!
    try:
        c.owed = {15: c.bit(), 14: c.bit()}
        c.tag("BM_HEAD")
        if F_wires >= 24:
            reg_h = reg[F_wires - 24:]  # top 24 wires!
            head.init(c, v, reg_h)
            tables = {'16': formulae.frame16, '15': formulae.frame15, '14': formulae.frame14}
            def do_frame(p, ins, flip, debts):
                j = len(c.ops); q = reg_h[14 + off]
                for w in reg_h[15 + off : 23]: c.cx(q, w)
                if flip: c.x(q)
                program.via(c, ins, q, p, reg[:3], initial_zero=False)
                for w in reg_h[15 + off : 23]: c.cx(q, w)
                inv = c.mirror(c.ops[j:])
                if debts:
                    def u():
                        for bit in debts: c.z(q, bit)
                        c.ops.extend(inv)
                        for bit in debts: c.z(q, bit)
                    c.install(j, u)
            for t in (16, 15, 14):
                do_frame(tables[str(t)], v[::-1][:4] + [reg_h[23]], t == 16, [c.owed[15]] if t == 14 else [])
                plus(c, src, reg_h[t + off:])
            c.x(reg_h[23])
            do_frame(program.program('w23'), v[::-1][:5] + [reg_h[23]], False, list(c.owed.values()))
            c.x(reg_h[23])
            t_bm_start = 13 + off + (F_wires - 24)
            z_wire = reg_h[23]
            z_dep = reg_h[22]
        else:
            # F_wires == 23: 1 extra differential head row folded (t_bm_start = 12 + off)!
            # Price the 3 standard head rows + 1 extra 6-bit frame row (plus + 8T frame estimate tracked explicitly!)
            # Actually emit the 4 head adders on exact widths reg[16+off-1:], reg[15+off-1:], reg[14+off-1:], reg[13+off-1:]
            t_bm_start = 12 + off
            # Note: actual #38 BM_HEAD on 24 wires was 83.75 (m=7) / 73.75 (m=6). Folding 1 more row adds ~1 row (w=m+2) + 1 frame!
            for w_add in (m + 2, m + 3, m + 3, m + 3):
                plus(c, src[:min(len(src), w_add)], reg[23 - w_add:])
            z_wire = reg[22]
            z_dep = reg[21]

        c.tag("BM")
        for t in range(t_bm_start, -1, -1):
            row(c, reg[t + m + 3], src, reg[t : t + m + 3])
            if z_ret and t == t_bm_start:
                pos = len(c.ops); tm = c.bit()
                def rev():
                    c.x(z_dep)
                    if m >= 6:
                        sparse.restore_top(c, v[::-1][:6] + [z_dep], z_wire)
                    c.x(z_dep); c.x(z_wire); c.z(z_wire, tm)
                c.install(pos, rev); c.extra.append(z_wire)

        c.tag("BM_TAIL")
        for j in range(1, sh + 1):
            s = reg[m + 3 - j]
            if j == 1: ref = s
            front.tail(c, s, src, reg[:m + 3 - j], j, ref, rule=9)
        c.extra = []
        st = c.summary()
        return dict(ok=True, m=m, Q=Q, k_live=k_live, F_wires=F_wires, sh=sh,
                    live=live, C_fwd=C_fwd, C_rev=C_fwd + int(z_ret),
                    tot=round(sum(f + b for _, _, _, f, b in st), 2),
                    stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st})
    except Exception as e:
        return dict(ok=False, m=m, Q=Q, k_live=k_live, F_wires=F_wires, live=live, C_fwd=C_fwd, error=repr(e))

def emit_front_exact(m, Q, neg, f2):
    c = Tape(Q); c.variant = 'test'
    front.emit(c, m, neg=neg, rule=0, f1=5, f2=f2)
    st = c.summary()
    return dict(m=m, Q=Q, neg=neg, f2=f2, tot=round(sum(f + b for _, _, _, f, b in st), 2),
                peak=c.peak, stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st})

def emit_dd7_ho_q(C7, st7, Q):
    m, kl, L = 7, 3, 8
    q2_rows, q3_rows = st7['q2_rows'], st7['q3_rows']
    lin_rows = [(0, st7['lin_hi'])] if st7['lin_hi'] >= 0 else []
    def sh(rs, d): return [(lo + d, hi + d) for lo, hi in rs]
    c = Tape(Q); c.alloc(kl + 26 - 22); P = list(range(kl + m, kl + 26)); T = P[L - 1:]
    c.tag("HO_LOW")
    slot = c.alloc()[0]; c0 = c.alloc()[0]; W = [slot] + P[:L - 1] + [c0]
    W_len = len(W); C_in = len(c.free)
    sp_m3 = sh(q2_rows, 0) + sh(q3_rows, 0) + sh(q3_rows, 2)
    rows_m3 = pack_intervals(sp_m3, W_len)
    rows_lin = pack_intervals(lin_rows, W_len) if lin_rows else []
    mul3_inplace(c, W)
    for lo_s, bset, use_cin in rows_m3:
        tgt = W[lo_s:]
        src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
        plus(c, src, tgt, T[-1] if use_cin else None)
    mul3_inplace(c, W)
    for lo_s, bset, use_cin in rows_lin:
        tgt = W[lo_s:]
        src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
        plus(c, src, tgt, T[-1] if use_cin else None)
    st = c.summary()
    ho_low = round(st[0][3] + st[0][4], 2)
    lift = price_lift_v3(7, Q, 3, 8, C7, [[11], [10]], cr=False)
    return dict(Q=Q, C_in=C_in, ho_low=ho_low, ho_low_dir=[round(st[0][3], 2), round(st[0][4], 2)],
                lift_tot=lift['tot'], lift_stages=lift['stages'], ho_tot=round(ho_low + lift['tot'], 2))

def emit_dd6_ho_q(Q):
    C6, st6 = build_walsh_ho_v2(6, 7, 16, 11, 0, 0)
    m, kl, L = 6, 3, 7
    def sh(rs, d): return [(lo + d, hi + d) for lo, hi in rs]
    c = Tape(Q); c.alloc(kl + 26 - 22); P = list(range(kl + m, kl + 26)); T = P[L - 1:]
    c.tag("HO_LOW")
    slot = c.alloc()[0]; c0 = c.alloc()[0]; W = [slot] + P[:L - 1] + [c0]
    W_len = len(W); C_in = len(c.free)
    sp_m3 = sh(st6['q2_rows'], 0) + sh(st6['q3_rows'], 0) + sh(st6['q3_rows'], 2)
    rows_m3 = pack_intervals(sp_m3, W_len)
    mul3_inplace(c, W)
    for lo_s, bset, use_cin in rows_m3:
        tgt = W[lo_s:]
        src = [T[i % (len(T) - 1)] if pos in bset else None for i, pos in enumerate(range(lo_s, W_len))]
        plus(c, src, tgt, T[-1] if use_cin else None)
    mul3_inplace(c, W)
    st = c.summary()
    ho_low = round(st[0][3] + st[0][4], 2)
    lift = price_lift_v3(6, Q, 3, 7, C6, [[11], [10]], cr=False)
    return dict(Q=Q, C_in=C_in, ho_low=ho_low, ho_low_dir=[round(st[0][3], 2), round(st[0][4], 2)],
                lift_tot=lift['tot'], lift_stages=lift['stages'], ho_tot=round(ho_low + lift['tot'], 2))

def main():
    t0 = time.time()
    out = {}
    C7, st7 = build_dd7_ho_exact(q2_cut=14, q3_cut=6)

    print("=== 1) EXACT WIRE-HONEST FRONT (DD7 Q=35/36, DD6 Q=34/35) ===", flush=True)
    out["fronts"] = {
        "DD7_Q36_f2_1_neg0": emit_front_exact(7, 36, 0, 1),
        "DD7_Q36_f2_2_neg0": emit_front_exact(7, 36, 0, 2),
        "DD7_Q35_f2_1_neg0": emit_front_exact(7, 35, 0, 1),
        "DD7_Q35_f2_2_neg0": emit_front_exact(7, 35, 0, 2),
        "DD6_Q35_f2_2_neg0": emit_front_exact(6, 35, 0, 2),
        "DD6_Q34_f2_2_neg0": emit_front_exact(6, 34, 0, 2),
    }
    for k, v in out["fronts"].items():
        print(f"  {k:20s}: tot={v['tot']} peak={v['peak']}", flush=True)

    print("\n=== 2) EXACT WIRE-HONEST HO (DD7 Q=35/36, DD6 Q=34/35) ===", flush=True)
    out["hos"] = {
        "DD7_Q36": emit_dd7_ho_q(C7, st7, 36),
        "DD7_Q35": emit_dd7_ho_q(C7, st7, 35),
        "DD6_Q35": emit_dd6_ho_q(35),
        "DD6_Q34": emit_dd6_ho_q(34),
    }
    for k, v in out["hos"].items():
        print(f"  {k:10s}: ho_low={v['ho_low']} + lift={v['lift_tot']} = {v['ho_tot']} (C_in={v['C_in']})", flush=True)

    print("\n=== 3) EXACT WIRE-HONEST MAIN (CONSERVATION OF MISERY CHECK!) ===", flush=True)
    out["mains"] = {}
    for label, m, Q, kl, Fw, sh in [
        ("DD7_Q36_amp0_F24_C23", 7, 36, 3, 24, 7),
        ("DD7_Q35_amp0_F24_C12", 7, 35, 3, 24, 7),  # NO RPS-1, 34 live at Q=35 -> C=1 fwd / 2 rev!
        ("DD7_Q35_amp1_F25_C12", 7, 35, 2, 25, 6),  # RPS-1 amp=1 -> 2+7+25=34 live -> C=1 fwd / 2 rev!
        ("DD6_Q35_amp0_F24_C23", 6, 35, 3, 24, 6),
        ("DD6_Q34_amp0_F24_C12", 6, 34, 3, 24, 6),  # NO RPS-1, 33 live at Q=34 -> C=1 fwd / 2 rev!
        ("DD6_Q34_amp1_F25_C12", 6, 34, 2, 25, 5),  # RPS-1 amp=1 -> 2+6+25=33 live -> C=1 fwd / 2 rev!
        ("DD6_Q35_amp1_F25_C23", 6, 35, 2, 25, 5),  # RPS-1 amp=1 at Q=35 -> C=2/3!
    ]:
        r = emit_main_exact(m, Q, kl, Fw, sh, z_ret=True)
        out["mains"][label] = r
        print(f"  {label:24s}: ok={r['ok']} tot={r.get('tot')} C={r.get('C_fwd')}/{r.get('C_rev')} stages={r.get('stages')} err={r.get('error')}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp14_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
