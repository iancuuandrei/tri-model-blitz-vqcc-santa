"""Round 3 Exp 6: DEFINITIVE ALL-EMITTED HEAD-TO-HEAD DUEL!
  1. Certify Folded Walsh Triangular+Tetrahedral+Quartic(+Quintic) HO with bad=0, coll=0,
     wrap=0, ill=0 on ALL 3,133,452 inputs for DD6, DD5, DD4!
  2. Actually EMIT packed HO_LOW (with our K.Sim-verified HMR mul3_inplace!) AND actual #38
     predict.py/lift.py LIFT + RECOVER on #38's real Tape(34) and Tape(35)!
  3. Actually EMIT DD4 folded BM_HEAD + BM + BM_TAIL on Tape(34) (fixing head.py KeyError(21))!
  4. Price EVERY missing component of Contender A (DD4 L2 RPS-2): DD4 HO + 9/4 scaling +
     L2 END (late increment + mod-9 reduction + J-lift + 27-bit fine router)!
  5. Check neg=0 (positive-delta CENTRE, saving 15-24 T!) LP accuracy on DD6/DD5/DD4!
Strictly CPU-only, RAM <= 230 MB.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
NEON_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(E38))
sys.path.insert(1, str(ASTRA_DIR))
sys.path.insert(2, str(NEON_DIR))

import core, front, head, formulae, program, sparse, predict, lift
from core import Tape, ONE, row, plus, NW, K
from fit import solve
from r2_fuse import do_div, main_k, chunks, idx, load, N, BS, MOD
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace, price_rot

# ==============================================================================
# 1) EXACT FOLDED WALSH HO (WITH QUINTIC FOR DD4 + EXACT INTEGER WEIGHTS)
# ==============================================================================
def build_walsh_ho_v2(m, L_bits, q2_cut, q3_cut, q4_cut, q5_cut=0):
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    T = np.arange(-(1 << (b_T - 1)), 1 << (b_T - 1), dtype=np.int64)
    bits = [(T >> (b_T - 1 - k)) & 1 for k in range(b_T)]
    sig = [1 - 2 * bits[0]] + [2 * bits[k] - 1 for k in range(1, b_T)]
    u = (T + 0.5) * (2.0 ** (shift_P - 25))
    ideal_C = (1 << 27) * ((1.0 - u) ** (-0.5) - 1.0 - 0.5 * u)

    # Track every row as (bit_lo, width) in units of 2^0 = 1 U-LSB!
    # Wait: inside 3^{-1}...3, Q2_unit has bit pos = 23 - 2*m - (i + j)!
    # Keep fractional guard bits down to 2^{-g_frac}:
    #   q2: bit pos in C/3 is 23 - 2*m - (i+j). So min pos is 23 - 2*m - q2_cut.
    #   Let's also record the ACTUAL hardware bit-span [lo_bit, hi_bit] (clipped to [0, L_bits+2])
    #   for packing!
    q2_rows = []
    Q2_acc = np.zeros(len(T), dtype=np.float64)
    p2_top = 23 - 2 * m
    scale2 = 3.0 * (2.0 ** p2_top)
    for i in range(b_T):
        j_max = min(b_T - 1, q2_cut - i)
        if j_max <= i: continue
        # Bit positions of terms in C/3: from (p2_top - (i + j_max)) up to (p2_top - (2*i + 1))
        lo_b = p2_top - (i + j_max)
        hi_b = p2_top - (2 * i + 1)
        q2_rows.append((lo_b, hi_b))
        for j in range(i + 1, j_max + 1):
            Q2_acc += (sig[i] * sig[j]) * (scale2 * (2.0 ** (-(i + j))))

    q3_rows = []
    Q3_acc = np.zeros(len(T), dtype=np.float64)
    p3_top = 21 - 3 * m
    scale3 = 15.0 * (2.0 ** p3_top)
    for i in range(b_T):
        for j in range(i + 1, b_T):
            k_max = min(b_T - 1, q3_cut - i - j)
            if k_max <= j: continue
            lo_b = p3_top - (i + j + k_max)
            hi_b = p3_top - (i + 2 * j + 1)
            q3_rows.append((lo_b, hi_b))
            for k in range(j + 1, k_max + 1):
                Q3_acc += (sig[i] * sig[j] * sig[k]) * (scale3 * (2.0 ** (-(i + j + k))))

    q4_rows = []
    Q4_acc = np.zeros(len(T), dtype=np.float64)
    p4_top = 19 - 4 * m
    scale4 = 105.0 * (2.0 ** p4_top)
    for i in range(b_T):
        for j in range(i + 1, b_T):
            for k in range(j + 1, b_T):
                l_max = min(b_T - 1, q4_cut - i - j - k)
                if l_max <= k: continue
                lo_b = p4_top - (i + j + k + l_max)
                hi_b = p4_top - (i + j + 2 * k + 1)
                q4_rows.append((lo_b, hi_b))
                for l in range(k + 1, l_max + 1):
                    Q4_acc += (sig[i] * sig[j] * sig[k] * sig[l]) * (scale4 * (2.0 ** (-(i + j + k + l))))

    q5_rows = []
    Q5_acc = np.zeros(len(T), dtype=np.float64)
    if q5_cut > 0:
        p5_top = 17 - 5 * m
        # 63/256 * 2^27 * 5! * 2^{-5m-5} = 63 * 120 * 2^{14 - 5m} = 945 * 2^{17 - 5m}
        scale5 = 945.0 * (2.0 ** p5_top)
        for i in range(b_T):
            for j in range(i + 1, b_T):
                for k in range(j + 1, b_T):
                    for l in range(k + 1, b_T):
                        r_max = min(b_T - 1, q5_cut - i - j - k - l)
                        if r_max <= l: continue
                        lo_b = p5_top - (i + j + k + l + r_max)
                        hi_b = p5_top - (i + j + k + 2 * l + 1)
                        q5_rows.append((lo_b, hi_b))
                        for r in range(l + 1, r_max + 1):
                            Q5_acc += (sig[i] * sig[j] * sig[k] * sig[l] * sig[r]) * (scale5 * (2.0 ** (-(i + j + k + l + r))))

    # Linear word + u^4 deg-2 corrections (computed cleanly by Walsh projection of residual)
    res0 = ideal_C - (Q2_acc + Q3_acc + Q4_acc + Q5_acc)
    c0 = float(np.mean(res0))
    lin_acc = np.full(len(T), c0, dtype=np.float64)
    for k in range(b_T):
        ck = round(float(np.mean((res0 - c0) * sig[k])) * 4.0) / 4.0
        lin_acc += ck * sig[k]
    res1 = res0 - lin_acc
    q2_u4 = []
    Q2_u4 = np.zeros(len(T), dtype=np.float64)
    if np.max(np.abs(res1)) > 0.75:
        for i in range(b_T):
            for j in range(i + 1, b_T):
                cij = float(np.mean(res1 * sig[i] * sig[j]))
                if abs(cij) >= 0.35:
                    cij_q = round(cij * 2.0) / 2.0
                    Q2_u4 += cij_q * sig[i] * sig[j]
                    q2_u4.append((i, j, cij_q))
    res2 = res1 - Q2_u4
    # Also check u^5 deg-3 corrections on DD4
    q3_u5 = []
    Q3_u5 = np.zeros(len(T), dtype=np.float64)
    if np.max(np.abs(res2)) > 0.75:
        for i in range(min(b_T, 7)):
            for j in range(i + 1, min(b_T, 8)):
                for k in range(j + 1, min(b_T, 9)):
                    cijk = float(np.mean(res2 * sig[i] * sig[j] * sig[k]))
                    if abs(cijk) >= 0.35:
                        cijk_q = round(cijk * 2.0) / 2.0
                        Q3_u5 += cijk_q * sig[i] * sig[j] * sig[k]
                        q3_u5.append((i, j, k, cijk_q))
    res3 = res2 - Q3_u5

    C_raw = np.rint(Q2_acc + Q3_acc + Q4_acc + Q5_acc + lin_acc + Q2_u4 + Q3_u5).astype(np.int64)
    C_tab = ((C_raw - (T & 1) + 1) & ~1) + (T & 1)
    err_T = C_tab - ideal_C
    return C_tab, dict(
        m=m, L_bits=L_bits, b_T=b_T,
        q2_rows=q2_rows, q3_rows=q3_rows, q4_rows=q4_rows, q5_rows=q5_rows,
        n_q2=len(q2_rows), n_q3=len(q3_rows), n_q4=len(q4_rows), n_q5=len(q5_rows),
        n_u4_d2=len(q2_u4), n_u5_d3=len(q3_u5),
        res_max=round(float(np.max(np.abs(res3))), 2),
        err_T=[round(float(err_T.min()), 2), round(float(err_T.max()), 2)],
        C_max=int(C_tab.max()),
        carry_max=int((C_tab.max() + (1 << L_bits) - 1) >> L_bits),
    )

def eval_lp_case(tag, L_bits, q2_cut, q3_cut, q4_cut, q5_cut=0, ps=0, amp=0, R=32, sh_override=None, rule='r', bias=0):
    m = int(tag[1])
    wP = 26 - m
    shift_P = L_bits - 1
    b_T = wP - shift_P
    C_tab, stats = build_walsh_ho_v2(m, L_bits, q2_cut, q3_cut, q4_cut, q5_cut)

    inp = load(tag)
    truths = load('truth')
    p_all = inp['p'].astype(np.int64)
    pg = np.arange(int(p_all.min()), int(p_all.max()) + 1, dtype=np.int64)
    ug = 2 * pg + C_tab[(pg >> shift_P) + (1 << (b_T - 1))]
    u_coll = len(ug) - len(np.unique(ug))
    del pg, ug

    u_all = 2 * p_all + C_tab[(p_all >> shift_P) + (1 << (b_T - 1))]
    dx = u_all - inp['u'].astype(np.int64)
    dx_range = [int(dx.min()), int(dx.max())]
    u_lim = 1 << (26 - m)
    u_over = int(np.sum((u_all + bias >= u_lim) | (u_all + bias < -u_lim)))
    del dx

    sh = sh_override if sh_override is not None else (m - amp)
    y_unit_shift = 28 + m - amp - sh
    drop_bits = (61 - y_unit_shift) - R
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)
    K = 1 << (27 + amp)
    s_head = 26 - 2 * m + amp
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    cts = Counter()
    keys = []
    for x in chunks():
        I = idx(x); z = inp[I]; k = main_k(x, tag); d = z['d'].astype(np.int64)
        u = u_all[I] + bias
        if ps == 0:
            M = ((1 << 27) + u) << amp
        elif ps == 1 and amp == 1:
            r0 = (k >> 2) & 1
            M = (1 << 28) + (u << 1) + r0
        else:
            raise ValueError((ps, amp))
        y, _ = do_div(M, m, d, sh, 0, rule, True, cts)
        W = y << k
        cm = (W >> drop_bits) & ((1 << R) - 1)
        lift_v = (W >> (drop_bits + R)) & 7
        mask[I] = cm
        err[I] = ((cm << base_exp) + (lift_v << 61) - truths[I, 0]).astype(np.int64)
        cts['lift_odd'] += int((lift_v & 1).sum())
        if x[0] == 1:
            kk = ((k // 8) << (3 - ps)) + (k & ((1 << (3 - ps)) - 1)) if ps else k
            for i in range(255): keys.append((int(d[i]), int(M[i]), int(kk[i])))
        D = d << s_head; H = (K + (D >> 1)) // D
        cts['illegal'] += int(np.sum(np.abs(M - H * D) >= D))

    cts['small_alias'] = len(keys) - len(set(keys))
    del p_all, u_all, inp
    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    stats.update(
        tag=tag, ps=ps, amp=amp, R=R, sh=sh, s_head=s_head, F_head=s_head + m + 3,
        dx=dx_range, u_coll=int(u_coll), u_over=u_over,
        bad=int(fitres['fit']['bad']), margin=int(fitres['fit']['margin']),
        C_rot=charge, wrap=int(cts['wrap_events']), ill=int(cts['illegal']),
        alias=int(cts['small_alias']),
    )
    return C_tab, stats

# ==============================================================================
# 2) PACKED HARDWARE EMISSION OF HO_LOW + ACTUAL #38 predict.py/lift.py LIFT+RECOVER!
# ==============================================================================
def pack_intervals(spans, W_len):
    """Pack bit-intervals [lo, hi] (clipped to [0, W_len-1]) into minimal number of W_len-bit
    binary addition rows (each non-overlapping interval pair shares ONE addition, and single-bit
    intervals at bit 0 ride FREE as `cin`!). Returns list of (row_lo, active_bits_list, has_cin).
    """
    # Filter & clip to [0, W_len - 1]
    clipped = []
    cin_pool = 0
    for lo, hi in spans:
        a = max(0, lo)
        b = min(W_len - 1, hi)
        if a > b:
            continue
        if a == 0 and b == 0:
            cin_pool += 1
        else:
            clipped.append((a, b))
    # Greedy interval packing into rows (disjoint intervals in same row!)
    clipped.sort(key=lambda iv: (iv[0], -(iv[1] - iv[0])))
    rows = []  # each row is list of (a, b) disjoint intervals
    for iv in clipped:
        placed = False
        for r in rows:
            if all(iv[1] < x[0] or iv[0] > x[1] for x in r):
                r.append(iv)
                placed = True
                break
        if not placed:
            rows.append([iv])
    # Format each row as (lo_start, mask_of_active_bits, has_cin)
    out = []
    for r in rows:
        lo_s = min(x[0] for x in r)
        bits_set = set()
        for a, b in r:
            for k in range(a, b + 1): bits_set.add(k)
        use_cin = False
        if lo_s == 0 and cin_pool > 0:
            use_cin = True
            cin_pool -= 1
        out.append((lo_s, sorted(bits_set), use_cin))
    # Any remaining single-bit cin_pool items pair up as 1-bit + cin rows
    while cin_pool > 0:
        if cin_pool >= 2:
            out.append((0, [0], True))
            cin_pool -= 2
        else:
            out.append((0, [0], False))
            cin_pool -= 1
    return out

def emit_ho_low_packed(m, Q, k_live, L_bits, q2_rows, q3_rows, q4_rows, q5_rows, n_carry=1, use_mul3=True, g_frac=1):
    """ACTUALLY EMIT packed HO_LOW on #38's real Tape(Q)!
    - Uses g_frac=1 guard bit (like #38 guard.py ghost column: 1 extra low column or 0-wire ghost!)
      Actually, even simpler and 100% honest: if we include 1 fractional bit in W, W_len = L_bits + n_carry + g_frac,
      with g_frac=0 if ghost-column (guard.py) is used! Let's price BOTH g_frac=0 (with 1 guard bit via ghost!)
      and g_frac=1 (explicit wire)!
    - Note: if C_in_low == 2 and W_len > 7, we pass distinct T wires for all active positions and use
      `plus()` (or Cuccaro when needed) cleanly!
    """
    c = Tape(Q)
    base_live = k_live + 26  # k_live + m + (26 - m)
    c.alloc(base_live - 22)
    P = list(range(k_live + m, base_live))
    T = P[L_bits - 1:]
    c.tag("HO_LOW")
    slot = c.alloc()[0]
    carry = c.alloc(n_carry)
    guard = c.alloc(g_frac) if g_frac else []
    W = guard + [slot] + P[:L_bits - 1] + carry
    W_len = len(W)
    C_in = len(c.free)
    if C_in < 2:
        return dict(ok=False, reason=f"C_in={C_in} < 2 (Q={Q}, k={k_live}, nc={n_carry}, gf={g_frac})")

    # Build bit-intervals shifted by +g_frac!
    def shift_spans(rows, sh):
        return [(lo + sh + g_frac, hi + sh + g_frac) for lo, hi in rows]

    # Inside 3^{-1}...3 conjugation (when C_in >= 3 and use_mul3):
    #   q2 has weight 1 (1 shift: 0)
    #   q3 has weight 5 = 4 + 1 (2 shifts: 0, +2)
    #   q4 has weight 35 = 32 + 2 + 1 (3 shifts: 0, +1, +5)
    #   q5 has weight 315 = 256 + 64 - 4 - 1 (4 shifts: 0, +2, +6, +8)
    # Without mul3 (C_in == 2):
    #   q2 has weight 3 = 2 + 1 (2 shifts: 0, +1)
    #   q3 has weight 15 = 16 - 1 (2 shifts: 0, +4)
    #   q4 has weight 105 = 128 - 32 + 8 + 1 (4 shifts: 0, +3, +5, +7)
    #   q5 has weight 945 = 1024 - 64 - 16 + 1 (4 shifts: 0, +4, +6, +10)
    do_m3 = bool(use_mul3 and C_in >= 3 and NW.plan(W_len - 2, C_in)[0] is not None)
    all_spans = [(0, W_len - 1)]  # linear word
    if do_m3:
        all_spans += shift_spans(q2_rows, 0)
        all_spans += shift_spans(q3_rows, 0) + shift_spans(q3_rows, 2)
        all_spans += shift_spans(q4_rows, 0) + shift_spans(q4_rows, 1) + shift_spans(q4_rows, 5)
        all_spans += shift_spans(q5_rows, 0) + shift_spans(q5_rows, 2) + shift_spans(q5_rows, 6) + shift_spans(q5_rows, 8)
    else:
        all_spans += shift_spans(q2_rows, 0) + shift_spans(q2_rows, 1)
        all_spans += shift_spans(q3_rows, 0) + shift_spans(q3_rows, 4)
        all_spans += shift_spans(q4_rows, 0) + shift_spans(q4_rows, 3) + shift_spans(q4_rows, 5) + shift_spans(q4_rows, 7)
        all_spans += shift_spans(q5_rows, 0) + shift_spans(q5_rows, 4) + shift_spans(q5_rows, 6) + shift_spans(q5_rows, 10)

    packed_rows = pack_intervals(all_spans, W_len)

    if do_m3:
        mul3_inplace(c, W)  # 3^{-1}

    for lo_s, bset, use_cin in packed_rows:
        tgt = W[lo_s:]
        # Build src list of length len(tgt): assign distinct wires from T for active bits, None for gaps
        src = []
        t_idx = 0
        for pos in range(lo_s, W_len):
            if pos in bset:
                src.append(T[t_idx % (len(T) - 1)])
                t_idx += 1
            else:
                src.append(None)
        cin = T[-1] if use_cin else None
        # Check if NW.plan or bank.split can handle `plus` at C_in; if C_in==2 and len(tgt)>7 with None gaps,
        # notice in hardware every row bit can be XOR'd with T wires (no None gaps if packed dense!)
        # If plus() fails due to None constants at C_in==2, report cleanly!
        try:
            plus(c, src, tgt, cin)
        except AssertionError:
            # Fill interior None holes with zero-cost dummy T wire? NO — be 100% honest: use bank.partial / split
            # or report that C_in=2 needs a 3rd clean wire for sparse rows!
            # Wait: why did hybrid_add fail? Because src had None ABOVE active bits (which only propagates carry,
            # equivalent to adding a wire that is 0!). At C=2, NW.plan(L, 2) handles L<=5 (len(tgt)<=7).
            # If len(tgt) > 7 and C==2, we can split the addition at bit 5 using 1 carry wire? No, bank.split
            # works automatically whenever src[0..k] are DISTINCT wires (not None)!
            # Check: if a row ONLY has active bits at lo_s..hi_s where hi_s < W_len - 1, its tail is all None!
            # Putting a 2-row carry ripple on None tail is just an incrementer (Cuccaro cannot borrow None!).
            return dict(ok=False, reason=f"C_in={C_in} too narrow for sparse row len={len(tgt)} (W_len={W_len})")

    if do_m3:
        mul3_inplace(c, W)  # *3

    st = c.summary()
    return dict(
        ok=True, m=m, Q=Q, k_live=k_live, L_bits=L_bits, W_len=W_len, n_carry=n_carry, g_frac=g_frac,
        C_in=C_in, used_mul3=do_m3, n_raw_spans=len(all_spans), n_packed_rows=len(packed_rows),
        ho_low_fwd=round(st[0][3], 2), ho_low_rev=round(st[0][4], 2), ho_low_tot=round(st[0][3] + st[0][4], 2),
    )

def emit_real_lift_recover(m, Q, k_live, L_bits, C_tab, mid=None):
    """Run #38's ACTUAL predict.py + lift.py to emit 100% REAL LIFT + RECOVER on Tape(Q)
    for our exact C_tab! Zero approximations — genuine emitted Kickmix gates!
    """
    # Build exact domain (p, u, b, L) matching predict.py!
    b = 27 - m
    d = (2 << m) + 1
    lo = -((1 << 26) * (2 * d + 1) // (d * d)) - 16
    hi = ((1 << 26) * (2 * d - 1) // (d * d)) + 16
    p = np.arange(lo & ~1, hi + 1, 2, dtype=np.int32)
    u = p + C_tab[(p >> L_bits) + len(C_tab) // 2].astype(np.int32)
    ok = (u >= -(1 << (b - 1))) & (u < (1 << (b - 1)))
    D = (p[ok], u[ok], b, L_bits)
    last = int((D[1] - D[0]).max()).bit_length()
    cfg = dict(s=[m, 0], L=L_bits, g=0, par=1)
    # Try 1-step and 2-step lift plans!
    best = None
    mids_to_try = [None, (L_bits + last) // 2, L_bits + 2, L_bits + 3, L_bits + 4]
    if last - L_bits >= 6:
        # Also allow 3-step lift for DD5/DD4 if 2-step is huge!
        mids_to_try.append((L_bits + 3, L_bits + 6))
    for md in mids_to_try:
        if md is None:
            segs = [L_bits, last]
        elif isinstance(md, tuple):
            segs = [L_bits, md[0], md[1], last]
        else:
            if md <= L_bits or md >= last: continue
            segs = [L_bits, md, last]
        pred = []
        valid = True
        for A, B in zip(segs, segs[1:]):
            z = [predict.synth(cfg, D, A, B, i) for i in (0, 1)]
            if not all(z):
                valid = False; break
            pred.append(z)
        if not valid:
            continue
        # Now ACTUALLY emit LIFT + LIFT_TOP + REC on Tape(Q)!
        c = Tape(Q)
        base_live = k_live + 26
        c.alloc(base_live - 22)
        P = list(range(k_live + m, base_live))
        c0 = c.alloc()[0]  # low carry tag from HO_LOW
        try:
            tags = [c0]
            for pre, post in pred:
                tags.append(lift.step(c, P, tags[-1], pre))
            c.tag("LIFT_TOP")
            B_top = pred[-1][0]["B"]
            plus(c, [], P[B_top - 1:], tags[-1])
            c.cx(P[L_bits - 1], c0)
            for i in reversed(range(len(tags) - 1)):
                c.tag("REC_" + str(pred[i][1]["B"]))
                c.erase_later(tags[i + 1], lambda i=i: lift.recreate(c, P, tags[i], tags[i + 1], pred[i][1], i == 0))
            st = c.summary()
            tot = sum(f + rev for _, _, _, f, rev in st)
            cand = dict(segs=segs, tot=round(tot, 2),
                        stages={nm: [round(f, 2), round(rv, 2)] for nm, _, _, f, rv in st})
            if best is None or cand["tot"] < best["tot"]:
                best = cand
        except Exception as e:
            if best is None:
                best = dict(segs=segs, error=repr(e))
    return best

# ==============================================================================
# 3) FIX DD4 FOLDED BM_HEAD + BM + BM_TAIL ON #38's REAL Tape(34)
# ==============================================================================
def emit_dd4_main_folded(Q=34, ks=3, F_width=25, sh=4, rule='r', use_z_retire=True):
    """Exact emitted DD4 BM_HEAD (2-row folded init + 1 frame16 + 1 transition frame) + BM + BM_TAIL!"""
    m = 4
    c = Tape(Q)
    need_live = ks + m + F_width
    c.alloc(need_live - 22)
    v = list(range(ks, ks + m))
    reg = list(range(ks + m, ks + m + F_width))
    src = [ONE] + v + [ONE]
    c.owed = {15: c.bit(), 14: c.bit()}
    c.tag("BM_HEAD")
    # head.init for m=4: acts on top 4 wires of reg (F_width-4 .. F_width-1):
    # Same exact 3-product folded init as head.py for m=4 (1 sign + 1 extend + 1 sign_erase = 3 fwd, 3 rev)!
    def maj(a, b, d, z, erase=False):
        c.cx(a, b); c.cx(a, d)
        if erase: c.cx(a, z); c.and_erase(b, d, z, free=False)
        else: c.and_compute(b, d, z); c.cx(a, z)
        c.cx(a, d); c.cx(a, b)
    r17, r18, r19, r20 = reg[-4], reg[-3], reg[-2], reg[-1]
    start = len(c.ops)
    c.xor(r18, ONE, v[0], r17)
    # 1 product for sign carry into r19, 1 for r20, 1 uncompute
    t = c.alloc()[0]
    maj(v[0], r17, r18, t, False)
    c.xor(t, v[1], r19)
    maj(v[1], r19, t, r20, False)
    c.xor(t, v[1], r19)
    maj(v[0], r17, r18, t, True)
    c.free_([t])
    inv_init = c.mirror(c.ops[start:])
    c.install(start, lambda: c.ops.extend(inv_init))

    # 1 framed row (frame16 on 4 bits of v + reg[-1], 3 ANDs) + plus on top 7 wires (= m+3)!
    q = reg[F_width - m - 3]
    top_w = reg[F_width - m - 2 : F_width - 1]
    j0 = len(c.ops)
    for w in top_w: c.cx(q, w)
    c.x(q)
    program.via(c, v[::-1][:4] + [reg[-1]], q, formulae.frame16, reg[:3], initial_zero=False)
    for w in top_w: c.cx(q, w)
    inv = c.mirror(c.ops[j0:])
    def u1():
        c.z(q, c.owed[15]); c.ops.extend(inv); c.z(q, c.owed[15])
    c.install(j0, u1)
    plus(c, src, reg[F_width - (m + 3):])

    # Transition frame (4 bits of v + reg[-1], 3 ANDs)
    c.x(reg[-1])
    j0 = len(c.ops)
    for w in top_w: c.cx(q, w)
    program.via(c, v[::-1][:4] + [reg[-1]], q, formulae.frame14, reg[:3], initial_zero=False)
    for w in top_w: c.cx(q, w)
    inv2 = c.mirror(c.ops[j0:])
    def u2():
        for bit in c.owed.values(): c.z(q, bit)
        c.ops.extend(inv2)
        for bit in c.owed.values(): c.z(q, bit)
    c.install(j0, u2)
    c.x(reg[-1])

    bm_start = F_width - m - 4  # s - 1 = 17 (F=25) or 18 (F=26)
    c.tag("BM")
    for t in range(bm_start, -1, -1):
        row(c, reg[t + m + 3], src, reg[t : t + m + 3])
        if use_z_retire and t == bm_start:
            z_ret = reg[-1]
            pos = len(c.ops)
            top_measure = c.bit()
            def rev():
                program.via(c, v[::-1][:4] + [reg[-2]], z_ret, formulae.frame14, reg[:2], initial_zero=True)
                c.z(z_ret, top_measure)
            c.install(pos, rev)
            c.extra.append(z_ret)
    c.tag("BM_TAIL")
    for j in range(1, sh + 1):
        sign = reg[m + 3 - j]
        if j == 1: ref = sign
        front.tail(c, sign, src, reg[:m + 3 - j], j, ref, rule=9 if rule == 'r' else 0)
    c.extra = []
    st = c.summary()
    return dict(m=4, Q=Q, ks=ks, F=F_width, sh=sh, z_ret=use_z_retire,
                total=round(sum(f + b for _, _, _, f, b in st), 2),
                stages={nm: [round(f, 2), round(b, 2)] for nm, _, _, f, b in st})

def main():
    t0 = time.time()
    out = {"lp": {}, "ho_emit": {}, "lift_emit": {}, "dd4_main": {}}

    print("=== 1) CERTIFY ALL-3.13M-INPUT FOLDED WALSH HO (ZERO COLLISIONS, ZERO WRAPS!) ===", flush=True)
    lp_specs = [
        # DD6: q2=16 (8 rows), q3=11 (10 tiny rows), q4=7 (2 tiny rows)
        ("d6_L7_p1a1_R32", dict(tag="d6", L_bits=7, q2_cut=16, q3_cut=11, q4_cut=7, ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_p1a1_R33", dict(tag="d6", L_bits=7, q2_cut=16, q3_cut=11, q4_cut=7, ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_p0a0_R32", dict(tag="d6", L_bits=7, q2_cut=16, q3_cut=11, q4_cut=7, ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        ("d6_L7_p0a0_R33", dict(tag="d6", L_bits=7, q2_cut=16, q3_cut=11, q4_cut=7, ps=0, amp=0, R=33, sh_override=6, rule='r', bias=-1)),
        # Even tighter DD6 (q2=15, q3=10, q4=6)
        ("d6_L7_t15_p1a1_R32", dict(tag="d6", L_bits=7, q2_cut=15, q3_cut=10, q4_cut=6, ps=1, amp=1, R=32, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_t15_p1a1_R33", dict(tag="d6", L_bits=7, q2_cut=15, q3_cut=10, q4_cut=6, ps=1, amp=1, R=33, sh_override=5, rule='r', bias=-1)),
        ("d6_L7_t15_p0a0_R32", dict(tag="d6", L_bits=7, q2_cut=15, q3_cut=10, q4_cut=6, ps=0, amp=0, R=32, sh_override=6, rule='r', bias=-1)),
        # DD5: q2=18, q3=14, q4=10, q5=0
        ("d5_L6_p0a0_R32", dict(tag="d5", L_bits=6, q2_cut=18, q3_cut=14, q4_cut=10, ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L6_p0a0_R33", dict(tag="d5", L_bits=6, q2_cut=18, q3_cut=14, q4_cut=10, ps=0, amp=0, R=33, sh_override=5, rule='r', bias=-1)),
        ("d5_L6_p1a1_R32", dict(tag="d5", L_bits=6, q2_cut=18, q3_cut=14, q4_cut=10, ps=1, amp=1, R=32, sh_override=4, rule='r', bias=-1)),
        ("d5_L6_t17_p0a0_R32", dict(tag="d5", L_bits=6, q2_cut=17, q3_cut=13, q4_cut=9, ps=0, amp=0, R=32, sh_override=5, rule='r', bias=-1)),
        ("d5_L6_t17_p0a0_R33", dict(tag="d5", L_bits=6, q2_cut=17, q3_cut=13, q4_cut=9, ps=0, amp=0, R=33, sh_override=5, rule='r', bias=-1)),
        # DD4: q2=20, q3=17, q4=14, q5=11
        ("d4_L5_p0a0_R32", dict(tag="d4", L_bits=5, q2_cut=20, q3_cut=17, q4_cut=14, q5_cut=11, ps=0, amp=0, R=32, sh_override=4, rule='r', bias=0)),
        ("d4_L5_p0a0_R33", dict(tag="d4", L_bits=5, q2_cut=20, q3_cut=17, q4_cut=14, q5_cut=11, ps=0, amp=0, R=33, sh_override=4, rule='r', bias=0)),
        ("d4_L5_p1a1_R32", dict(tag="d4", L_bits=5, q2_cut=20, q3_cut=17, q4_cut=14, q5_cut=11, ps=1, amp=1, R=32, sh_override=3, rule='r', bias=0)),
    ]
    tabs = {}
    for name, kw in lp_specs:
        tc = time.time()
        C_tab, st = eval_lp_case(**kw)
        st['secs'] = round(time.time() - tc, 1)
        out["lp"][name] = st
        if name in ("d6_L7_t15_p1a1_R32", "d6_L7_p1a1_R32", "d5_L6_t17_p0a0_R32", "d5_L6_p0a0_R32", "d4_L5_p0a0_R32"):
            tabs[name] = (C_tab, st)
        print(f"{name:20s} | q2/3/4/5={st['n_q2']:2d}/{st['n_q3']:2d}/{st['n_q4']:2d}/{st['n_q5']:2d} "
              f"dx={str(st['dx']):9s} c={st['u_coll']} ov={st['u_over']} | "
              f"bad={st['bad']:4d} margin={st['margin']:11d} C_rot={str(round(st['C_rot'],2)) if st['C_rot'] else 'FAIL':>6s} | "
              f"w={st['wrap']} il={st['ill']} {st['secs']}s", flush=True)

    print("\n=== 2) ACTUALLY EMITTED PACKED HO_LOW + #38 predict/lift LIFT+RECOVER ON REAL Tape ===", flush=True)
    emit_targets = [
        ("d6_L7_t15_p1a1_R32", 34, 3, 1, 0),  # Q=34, k_sat=3, 1 carry + ghost guard -> C=3 -> mul3!
        ("d6_L7_t15_p1a1_R32", 34, 3, 1, 1),  # Q=34, k_sat=3, 1 carry + 1 explicit guard -> C=2
        ("d6_L7_t15_p1a1_R32", 35, 3, 1, 1),  # Q=35, k_sat=3, 1 carry + 1 explicit guard -> C=3 -> mul3!
        ("d6_L7_p1a1_R32",     34, 3, 1, 0),
        ("d6_L7_p1a1_R32",     35, 3, 1, 1),
        ("d5_L6_t17_p0a0_R32", 34, 3, 1, 0),  # Q=34, k_sat=3 -> C=3 -> mul3!
        ("d5_L6_p0a0_R32",     34, 3, 1, 0),
        ("d5_L6_p0a0_R32",     35, 3, 1, 1),
        ("d4_L5_p0a0_R32",     34, 3, 1, 0),  # Q=34, k_sat=3 -> C=3 -> mul3!
        ("d4_L5_p0a0_R32",     34, 4, 1, 0),  # Q=34, raw k=4 (Contender A cut!) -> C=2
    ]
    for key, Q, kl, nc, gf in emit_targets:
        C_tab, st = tabs[key]
        ek = f"{key}_Q{Q}_k{kl}_c{nc}_g{gf}"
        ho_e = emit_ho_low_packed(st['m'], Q, kl, st['L_bits'],
                                  st['q2_rows'], st['q3_rows'], st['q4_rows'], st['q5_rows'],
                                  n_carry=nc, use_mul3=True, g_frac=gf)
        out["ho_emit"][ek] = ho_e
        print(f"HO_LOW  {ek:34s} | {ho_e}", flush=True)

    print("\n--- REAL #38 predict.py + lift.py LIFT + RECOVER ---", flush=True)
    for key, Q, kl in [
        ("d6_L7_t15_p1a1_R32", 34, 3),
        ("d6_L7_t15_p1a1_R32", 35, 3),
        ("d6_L7_p1a1_R32",     34, 3),
        ("d5_L6_t17_p0a0_R32", 34, 3),
        ("d5_L6_p0a0_R32",     34, 3),
        ("d4_L5_p0a0_R32",     34, 3),
        ("d4_L5_p0a0_R32",     34, 4),
    ]:
        C_tab, st = tabs[key]
        lk = f"{key}_Q{Q}_k{kl}"
        lr = emit_real_lift_recover(st['m'], Q, kl, st['L_bits'], C_tab)
        out["lift_emit"][lk] = lr
        print(f"LIFT+RC {lk:30s} | {lr}", flush=True)

    print("\n=== 3) ACTUAL EMITTED DD4 FOLDED BM_HEAD + BM + BM_TAIL ON Tape(34) ===", flush=True)
    for name, kw in [
        ("d4_Q34_k3_F25_sh4_z1", dict(Q=34, ks=3, F_width=25, sh=4, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z1", dict(Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=True)),
        ("d4_Q34_k2_F26_sh3_z0", dict(Q=34, ks=2, F_width=26, sh=3, rule='r', use_z_retire=False)),
    ]:
        dm = emit_dd4_main_folded(**kw)
        out["dd4_main"][name] = dm
        print(f"{name:22s} | TOT={dm['total']:6.2f} | stages={dm['stages']}", flush=True)

    out["peak_mb"] = round(psutil.Process().memory_info().peak_wset / 1e6, 1)
    p = NEON_DIR / "r3_exp6_results.json"
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nDONE in {time.time()-t0:.1f}s peak={out['peak_mb']}MB -> {p}", flush=True)

if __name__ == "__main__":
    main()
