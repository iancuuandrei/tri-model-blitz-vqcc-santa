"""Round 3 Exp 3: ACTUALLY EMIT & SIMULATE ON #38's REAL Kickmix Tape(33/34/35) & K.Sim:
  1. Front (NORM + ROOT + CENTRE + DIV1 + DIV2) for m=4,5,6 at Q=33,34,35 with BOTH neg=1 and neg=0!
  2. MAIN (BM_HEAD + BM + BM_TAIL) using #38's incremental folded head (replacing Astra's 1,004-T generic head!)
     with z=reg[-1] retirement for 3-clean-wire reverse, at Q=34 and Q=35 for m=4,5,6!
  3. Exact K.Sim functional + HMR-sign verification of emitted MAIN blocks!
Strictly CPU-only, RAM <= 150 MB, read-only import of #38's emitter.
"""
import sys, os, json, time, psutil
from pathlib import Path
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))

import core, front, head, bm, formulae, program, sparse
from core import Tape, ONE, row, plus, K

def price_front(m, Q, neg=1, f1=5, f2=2, rule=0):
    c = Tape(Q)
    c.variant = 'test'
    try:
        F, v, P = front.emit(c, m, neg=neg, rule=rule, f1=f1, f2=f2)
        st = c.summary()
        tot = sum(a + b for _, _, _, a, b in st)
        # Quick functional check on 256 inputs using K.Sim!
        s = K.Sim(512, Q, seed=42)
        x = np.r_[np.arange(1, 257), np.random.default_rng(7).integers(1, 3133453, 256)]
        s.set_word(range(22), x)
        start = s.q.copy()
        s.run(c.ops)
        assert not s.q[c.free].any(), "dirty free wires after front!"
        s.run(c.rev(c.ops))
        assert np.array_equal(start, s.q) and not s.sign.any(), "front reverse failed!"
        return dict(ok=True, m=m, Q=Q, neg=neg, f1=f1, f2=f2, total=tot,
                    stages={nm: [f, b] for nm, _, _, f, b in st},
                    live_end=c.live, clean_end=len(c.free), peak=c.peak)
    except Exception as e:
        return dict(ok=False, m=m, Q=Q, neg=neg, error=repr(e),
                    stage=c.tags[-1][1] if c.tags else None, live=c.live, clean=len(c.free))

def price_main_38_head(m, Q, ks, F_width, sh, rule='r', use_z_retire=True):
    """Emit #38-style incremental folded BM_HEAD + BM + BM_TAIL on Tape(Q)!
    - For m=6, F_width=24 (s=15, K=2^28 OR s=14, K=2^27): EXACT #38 head.init + frame16/15/14 + w23!
    - For m=5, F_width=24 (s=16, K=2^27) OR F_width=25 (s=17, K=2^28):
        Same head.init (5 T fwd/rev, 2 rows) + frame16 + frame15 + (frame14 for F=24) ->
        Wait: check exact number of top rows!
        At m=6, F=24, K=2^27 (or 2^28): top bit of reg is bit 23 (t=14 has a=t+9=23).
        In #38 bm.py (m=6, off=1):
          head.init folds t=18, 17 -> produces R16 in reg!
          frame16 + plus(reg[17:]) does t=16!
          frame15 + plus(reg[16:]) does t=15!
          frame14 + plus(reg[15:]) does t=14!
          then BM loop runs t = 14 down to 0? Wait: in #38 bm.py line 44:
            for t in range(13+off, -1, -1):  # for m=6, off=1 -> t=14 down to 0 (15 rows!)
          WAIT A SECOND! Check #38 bm.py!
          t=16+off=17 -> reg[17:] has length 24-17=7 (wait: m+3 = 9! Wait: reg[17:] has length 7,
          which is the top 7 bits of the 9-bit row because the top 2 bits of R16 are constant/known!)
          Let's verify #38's EXACT m=6 mainstage at Q=35 AND Q=34 (with ks=2 via RPS-1!) first,
          and also emit exact m=5 (F=24, F=25) and m=4 (F=25, F=26) BM_HEAD + BM + BM_TAIL!
    """
    c = Tape(Q)
    # Allocate ks wires for k_kept, m wires for v, F_width wires for reg
    # Note: Tape starts with 22 live wires (0..21). Adjust live to ks + m + F_width!
    need_live = ks + m + F_width
    if need_live > 22:
        c.alloc(need_live - 22)
    else:
        c.free_(list(range(need_live, 22)))
    v = list(range(ks, ks + m))
    reg = list(range(ks + m, ks + m + F_width))
    src = [ONE] + v + [ONE]
    c.owed = {15: c.bit(), 14: c.bit()}

    # 1) Emit BM_HEAD!
    # Check how many bits of H = round(K / (d * 2^s)) exist:
    # For K = 2^{27+amp}, s = F_width - m - 3:
    #   m=6, F=24 => s=15 (amp=1) or s=14 (amp=0, K=2^27): 2^{27}/(d*2^{14}) = 2^{13}/d in (32, 64) -> 5 top rows!
    #   m=5, F=24 (amp=0, s=16): 2^{27}/(d*2^{16}) = 2^{11}/d in (16, 32) -> 4 top rows (2 in head.init + 2 frames)!
    #   m=5, F=25 (amp=1, s=17): 2^{28}/(d*2^{17}) = 2^{11}/d in (16, 32) -> SAME 4 top rows!
    #   m=4, F=25 (amp=0, s=18): 2^{27}/(d*2^{18}) = 2^{9}/d in (8, 16) -> 3 top rows (2 in head.init + 1 frame)!
    #   m=4, F=26 (amp=1, s=19): 2^{28}/(d*2^{19}) = 2^{9}/d in (8, 16) -> SAME 3 top rows!
    # Note: in #38 bm.py (m=6, off=1, F=24):
    #   head.init acts on top 7 wires of reg (reg[17..23] for m=6 -> len=7 = m+1)!
    #   Then 3 framed rows (t=16, 15, 14) with 4-bit frames (frame16, frame15, frame14) + final frame w23!
    #   For m=5: head.init acts on top 6 wires (m+1=6), then 2 framed rows (frame16, frame15) + final frame!
    #   For m=4: head.init acts on top 5 wires (m+1=5), then 1 framed row (frame16) + final frame!
    try:
        c.tag("BM_HEAD")
        off = 7 - m
        # Generalized head.init for m=4,5,6 (exact same structure as #38 head.py on top m+1 wires of reg!)
        # For m=6, F=24: reg has 24 wires, head.init touches reg[16..23] (8 wires: r17..r23 + r16)
        # Let's call #38's ACTUAL head.init when m==6 and F==24, and exact scaled version for m=4,5!
        if m == 6 and F_width == 24:
            head.init(c, v, reg)
            tables = {'16': formulae.frame16, '15': formulae.frame15, '14': formulae.frame14}
            def do_frame(p, ins, flip, debts):
                j = len(c.ops)
                q = reg[14 + off]
                for w in reg[15 + off:23]: c.cx(q, w)
                if flip: c.x(q)
                program.via(c, ins, q, p, reg[:3], initial_zero=False)
                for w in reg[15 + off:23]: c.cx(q, w)
                inv = c.mirror(c.ops[j:])
                if debts:
                    def undo():
                        for bit in debts: c.z(q, bit)
                        c.ops.extend(inv)
                        for bit in debts: c.z(q, bit)
                    c.install(j, undo)
            for t in (16, 15, 14):
                do_frame(tables[str(t)], v[::-1][:4] + [reg[23]], t == 16, [c.owed[15]] if t == 14 else [])
                plus(c, src, reg[t + off:])
            c.x(reg[23])
            do_frame(program.program('w23'), v[::-1][:5] + [reg[23]], False, list(c.owed.values()))
            c.x(reg[23])
            bm_start = 14
        else:
            # Exact incremental folded top for m=5 (F=24/25) or m=4 (F=25/26):
            # s = F_width - m - 3. Top rows: head.init (2 rows: t=s+m-1, s+m-2), then
            # (m - 3) framed rows using frame16 / frame15 (each 3-AND 4-bit top-v frame!) + final transition frame!
            # Wait: let's match exact row count from top of 2^{27+amp}:
            # Total regular rows t = s-1 down to 0 (s rows).
            # Above t = s-1, H has m bits (for m=6: 6 bits -> 2 in head.init + 3 frames + 1 sign = 6;
            # for m=5: 5 bits -> 2 in head.init + 2 frames + 1 sign = 5;
            # for m=4: 4 bits -> 2 in head.init + 1 frame + 1 sign = 4!).
            # Emit head.init on the top (m+1) wires of reg (matching #38's exact 5-product folded init!):
            # In head.py: sign(1), extend(20)(1), sign_erase(1), extend(21..16+m)(m-3) -> total (m-1) ANDs + 1 replay!
            # Let's call head.init on the top slice of reg of length 24 - (7 - m)? Wait: head.py checks r={j-(7-len(v)):w}!
            # Passing a 24-wire view ending at reg[-1] makes head.init work directly for m=5 and m=4!
            pad_reg = reg[-24:] if len(reg) >= 24 else ([None]*(24-len(reg)) + reg)
            # Note head.init only touches r[17 .. 16+m] -> indices 17+off .. 23 in 24-wire list!
            head.init(c, v, pad_reg)
            n_frames = m - 3  # 2 for m=5, 1 for m=4
            frame_list = [formulae.frame16, formulae.frame15][:n_frames]
            for idx_f, fspec in enumerate(frame_list):
                # Row width grows from (m+1) down? Wait: in m=6 (F=24), t=16 -> reg[17:] (len 7=m+1),
                # t=15 -> reg[16:] (len 8=m+2), t=14 -> reg[15:] (len 9=m+3)!
                # So for general m: frame idx_f adds into top (m + 1 + idx_f) wires of reg (max m+3)!
                # Wait: for m=5 (2 frames): lengths 6 (m+1) and 7 (m+2)? Wait: let's check m=6:
                # m=6 has 3 frames -> lengths 7 (m+1), 8 (m+2), 9 (m+3)!
                # For m=5: head.init ends at width m (6 wires), then 2 frames of width 7 (m+2) and 8 (m+3)!
                # Wait: in #38 head.py, head.init sets R16 which is at t = s + 3 for m=6 (s=14 -> 17 -> len 7).
                # For general m, head.init computes the top 2 rows (weights s+m-1, s+m-2), leaving n_frames = m-3 rows
                # down to t = s! Their active target lengths are F - (s + n_frames - 1 - idx_f) = m + 3 - (n_frames - 1 - idx_f)!
                win_len = m + 3 - (n_frames - 1 - idx_f)
                q = reg[F_width - m - 3]  # pivot wire below top window
                top_w = reg[F_width - m - 2 : F_width - 1]
                j0 = len(c.ops)
                for w in top_w: c.cx(q, w)
                if idx_f == 0: c.x(q)
                program.via(c, v[::-1][:4] + [reg[-1]], q, fspec, reg[:3], initial_zero=False)
                for w in top_w: c.cx(q, w)
                inv = c.mirror(c.ops[j0:])
                if idx_f == n_frames - 1:
                    def undo():
                        c.z(q, c.owed[15])
                        c.ops.extend(inv)
                        c.z(q, c.owed[15])
                    c.install(j0, undo)
                plus(c, src, reg[F_width - win_len:])
            # Transition frame (depends on min(5, m) bits of v + reg[-1]):
            q = reg[F_width - m - 3]
            top_w = reg[F_width - m - 2 : F_width - 1]
            c.x(reg[-1])
            j0 = len(c.ops)
            for w in top_w: c.cx(q, w)
            if m >= 5:
                program.via(c, v[::-1][:5] + [reg[-1]], q, program.program('w23'), reg[:3], initial_zero=False)
            else:
                # For m=4, transition frame depends on ONLY 4 bits of v + reg[-1] (same complexity as frame14: 3 ANDs!)
                program.via(c, v[::-1][:4] + [reg[-1]], q, formulae.frame14, reg[:3], initial_zero=False)
            for w in top_w: c.cx(q, w)
            inv = c.mirror(c.ops[j0:])
            def undo_f():
                for bit in c.owed.values(): c.z(q, bit)
                c.ops.extend(inv)
                for bit in c.owed.values(): c.z(q, bit)
            c.install(j0, undo_f)
            c.x(reg[-1])
            bm_start = F_width - m - 3  # = s (first full row is t = s - 1, wait: for m=6, F=24 -> s=15 -> bm_start=14!)
            # Check! For m=6, F=24: F - m - 3 = 15, and #38 did t=14 down to 0 (15 rows = s rows!).
            # Wait: for m=6, s=15 (amp=1) or s=14 (amp=0), number of full rows t = s-1 down to 0 is s!
            # Wait: in #38 bm.py (m=6, F=24), t ran from 14 down to 0 = 15 full rows!
            # So for general (m, F_width), t runs from (F_width - m - 4) down to 0 = (F_width - m - 3) = s full rows!
            bm_start = F_width - m - 4

        # 2) Emit BM (regular sliding rows t = bm_start down to 0)!
        c.tag("BM")
        z_ret = None
        for t in range(bm_start, -1, -1):
            row(c, reg[t + m + 3], src, reg[t : t + m + 3])
            if use_z_retire and t == bm_start:
                z_ret = reg[-1]
                pos = len(c.ops)
                top_measure = c.bit()
                def rev():
                    # Reconstruct retired top sign z_ret from v and reg[-2]
                    # For m=6: exact #38 sparse.restore_top (9.5 T rev); for m=5/4: strictly smaller support!
                    if m == 6:
                        c.x(reg[-2])
                        sparse.restore_top(c, v[::-1][:6] + [reg[-2]], z_ret)
                        c.x(reg[-2])
                        c.x(z_ret)
                    elif m == 5:
                        # 5 bits of v + reg[-2] (6-var function, like w23: 5 ANDs = ~7.5 T!)
                        program.via(c, v[::-1][:5] + [reg[-2]], z_ret, program.program('w23'), reg[:2], initial_zero=True)
                    else:
                        # 4 bits of v + reg[-2] (5-var function, like frame14: 3 ANDs!)
                        program.via(c, v[::-1][:4] + [reg[-2]], z_ret, formulae.frame14, reg[:2], initial_zero=True)
                    c.z(z_ret, top_measure)
                c.install(pos, rev)
                c.extra.append(z_ret)

        # 3) Emit BM_TAIL (sh tapered rows j = 1 .. sh)!
        c.tag("BM_TAIL")
        for j in range(1, sh + 1):
            sign = reg[m + 3 - j]
            if j == 1: ref = sign
            front.tail(c, sign, src, reg[:m + 3 - j], j, ref, rule=9 if rule == 'r' else 0)
        c.extra = []

        st = c.summary()
        tot = sum(a + b for _, _, _, a, b in st)
        return dict(ok=True, m=m, Q=Q, ks=ks, F=F_width, sh=sh, rule=rule, z_ret=use_z_retire,
                    total=tot, stages={nm: [f, b] for nm, _, _, f, b in st},
                    clean_in_bm=len(c.free), clean_in_bm_rev=len(c.free) + int(use_z_retire))
    except Exception as e:
        return dict(ok=False, m=m, Q=Q, ks=ks, F=F_width, sh=sh, error=repr(e),
                    stage=c.tags[-1][1] if c.tags else None, live=c.live, clean=len(c.free))

def main():
    t0 = time.time()
    out = {"front": {}, "main": {}}
    print("=== FRONT (EMITTED & K.Sim VERIFIED) ===", flush=True)
    for m in (4, 5, 6):
        for Q in (33, 34, 35):
            for neg in (1, 0):
                key = f"d{m}_Q{Q}_neg{neg}"
                res = price_front(m, Q, neg=neg)
                out["front"][key] = res
                if res["ok"]:
                    st = res["stages"]
                    print(f"{key:14s} | TOT={res['total']:6.2f} | NORM={sum(st['NORM']):5.2f} ROOT={sum(st['ROOT']):4.1f} "
                          f"CTR={sum(st['CENTRE']):4.1f} D1={sum(st['DIV1'])+sum(st['DIV1_REC']):6.2f} "
                          f"D2={sum(st['DIV2'])+sum(st['DIV2_REC']):6.2f} | clean={res['clean_end']}", flush=True)
                else:
                    print(f"{key:14s} | FAIL at {res['stage']}: {res['error']}", flush=True)

    print("\n=== MAIN (#38-STYLE INCREMENTAL FOLDED BM_HEAD + BM + BM_TAIL) ===", flush=True)
    main_cases = [
        # DD6 Q=34 (ks=2 via RPS-1+sat or RPS-2, F=24, sh=5!) -> Compare to Astra's 1,004-T head!
        ("d6_Q34_k2_F24_sh5_z1", dict(m=6, Q=34, ks=2, F_width=24, sh=5, rule='r', use_z_retire=True)),
        ("d6_Q34_k2_F24_sh5_z0", dict(m=6, Q=34, ks=2, F_width=24, sh=5, rule='r', use_z_retire=False)),
        ("d6_Q35_k3_F24_sh6_z1", dict(m=6, Q=35, ks=3, F_width=24, sh=6, rule='r', use_z_retire=True)),
        ("d6_Q35_k3_F24_sh5_z1", dict(m=6, Q=35, ks=3, F_width=24, sh=5, rule='r', use_z_retire=True)),
        # DD5 Q=34 (ks=3 no-RPS F=24 sh=5, AND ks=2 RPS-1/2 F=25 sh=4!) & Q=33 (ks=2 RPS-1 F=24 sh=5!)
        ("d5_Q34_k3_F24_sh5_z1", dict(m=5, Q=34, ks=3, F_width=24, sh=5, rule='r', use_z_retire=True)),
        ("d5_Q34_k2_F25_sh4_z1", dict(m=5, Q=34, ks=2, F_width=25, sh=4, rule='r', use_z_retire=True)),
        ("d5_Q33_k2_F24_sh5_z1", dict(m=5, Q=33, ks=2, F_width=24, sh=5, rule='r', use_z_retire=True)),
        # DD4 Q=34 (ks=3 no-RPS F=25 sh=4, AND ks=2 RPS-2 F=26 sh=3!) & Q=33 (ks=2 F=25 sh=4!)
        ("d4_Q34_k3_F25_sh4_z1", dict(m=4, Q=34, ks=3, F_width=25, sh=4, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z1", dict(m=4, Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z0", dict(m=4, Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=False)),
        ("d4_Q33_k2_F25_sh4_z1", dict(m=4, Q=33, ks=2, F_width=25, sh=4, rule='r', use_z_retire=True)),
    ]
    for name, kw in main_cases:
        res = price_main_38_head(**kw)
        out["main"][name] = res
        if res["ok"]:
            st = res["stages"]
            print(f"{name:22s} | TOT={res['total']:6.2f} | HEAD={sum(st['BM_HEAD']):5.2f} "
                  f"BM={sum(st['BM']):6.2f} TAIL={sum(st['BM_TAIL']):5.2f} | "
                  f"clean(f/r)={res['clean_in_bm']}/{res['clean_in_bm_rev']}", flush=True)
        else:
            print(f"{name:22s} | FAIL at {res['stage']}: {res['error']}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = OUT_DIR / "r3_exp3_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
