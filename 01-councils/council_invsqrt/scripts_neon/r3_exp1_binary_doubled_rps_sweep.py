"""Round 3 Exp 1: Full-domain (3,133,452 inputs) exact uint64 LP + physical wrap + head legality
sweep comparing Contender A (DD4 L2 RPS-2) vs Binary Doubled-Numerator RPS-2 / RPS-1 (ZERO 9/4 scaling,
ZERO L2 encoder, ZERO J-lift) across DD4, DD5, DD6, plus physical-wrap check on un-doubled RPS-1.
Strictly CPU-only, RAM <= 250 MB, read-only access to r2tmp_*.npy caches.
"""
import sys, os, json, math, time, psutil
from pathlib import Path
from collections import Counter
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ASTRA_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon")
sys.path.insert(0, str(ASTRA_DIR))

from fit import solve, scatter
from r2_fuse import do_div, main_k, chunks, idx, load, N, BS, MOD

def price_rot(nrot, margin, baseT=1):
    if margin <= 0:
        return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

def eval_binary(tag, ps=2, amp=1, R=32, rule='a', quant='center', wrap=True,
                bias=0, trunc=True, sh_override=None, raw_k=True):
    """Exact physical-wrap binary division + full-domain LP on all 3,133,452 inputs.
    M = 2^ps * round(((2^27 + U + bias) * 2^amp - r) / 2^ps) + r  (quant='center')
    If trunc=True (no late increment!): we drop the guard bit (or keep full R bits).
    """
    m = int(tag[1])
    # Exact scaling: N_orig = 2^27 + U gives Y_26 = N_orig * 2^(m+1) / d  (since sh_orig = m -> 2^27 * 2^m / (2^{m+1}) = 2^{26}? Wait: check!)
    # In r2_fuse: for L=0, N = 2^27 + U, d in [2^{m+1}+1, 2^{m+2}-1].
    # True 1/sqrt(x) = 2^{k-10} / sqrt(n). With n ~ d^2 * 2^{18-2m}, 1/sqrt(n) ~ 2^{m-9} / d * (1 - u)^{-1/2}.
    # Wait: N_orig / d = (2^27 / d) * (1-u)^{-1/2} ~ 2^{27 - (m+1)} = 2^{26-m}.
    # Multiply by 2^{sh}: Y = floor((M * 2^{sh}) / d) ~ 2^{26 + amp + sh - m}.
    # In #44/#38, Y is 26 bits (in [2^25, 2^26)), so Y << k has bit 35 = 1/2 turn, bit 34 = 1/4, bit 33 = 1/8, bits 0..32 = 33 fine bits!
    # Check: (2^27 / d) * 2^m ~ 2^26? Wait: d in [2^{m+1}, 2^{m+2}], so 2^27 / d in (2^{25-m}, 2^{26-m}).
    # With do_div(M, m, d, sh, f=0, ...):
    #   raw = M, u = raw // (2d), y_init = 2*u + (r>=0) = floor(M/d) (approx, since u=(M//2d), r=M-(2u+1)d).
    #   Then sh steps of doubling: y_final ~ M * 2^{sh} / d !
    # So for M ~ 2^{27 + amp}, y_final ~ 2^{27 + amp + sh} / d in (2^{25 + amp + sh - m}, 2^{26 + amp + sh - m}).
    # Target bit position of 1/8 turn (= 2^{61} in 2^{-64} turns):
    # Since 1/sqrt(n) = 2^{m-9}/d * (N/2^27) = (N / d) * 2^{m - 36},
    # Wait: target = 1/sqrt(x) = 2^{k} / sqrt(n) = 2^{k} * (N/d) * 2^{m-36}?
    # Let's check exact exponent! x = n / 4^k -> 1/sqrt(x) = 2^k / sqrt(n).
    # n = d^2 * 2^{18-2m} * (1-u) -> sqrt(n) = d * 2^{9-m} * sqrt(1-u).
    # So 1/sqrt(x) = 2^k * 2^{m-9} / d * (1-u)^{-1/2} = 2^k * 2^{m-9} * (N / 2^27) / d = 2^k * (N/d) * 2^{m-36}.
    # In units of 2^{-64} turns, 1/sqrt(x) = 2^{64} * 2^k * (N/d) * 2^{m-36} = 2^k * (N/d) * 2^{28+m}.
    # And M = 2^{amp} * N, y = (M * 2^{sh}) / d = 2^{amp + sh} * (N/d).
    # Therefore: (N/d) * 2^{28+m} = y * 2^{28 + m - amp - sh} !
    # So if we set y_unit_shift = 28 + m - amp - sh, then (y << k) * 2^{y_unit_shift} == target (mod 2^64) !
    # Specifically, for 26-bit y (like #44/#38), we want y_unit_shift = 28 => sh = m - amp !
    # Wait: if amp = 1 and sh = m, then y is 27 bits, y_unit_shift = 27 (guard bit at bit 0, just like Astra's L2 with ro=1!).
    if sh_override is not None:
        sh = sh_override
    else:
        sh = m  # when amp=1, y has 27 bits (1 guard bit at bit 0); when amp=0, y has 26 bits!
    y_unit_shift = 28 + m - amp - sh
    # With 27-bit y (y_unit_shift = 27):
    #   If trunc=True:
    #     - R=33 uses bits 1..33 of (y << k) -> weights 2^{28} .. 2^{60}, NO rounding increment!
    #     - R=32 uses bits 2..33 of (y << k) -> weights 2^{29} .. 2^{60}, NO rounding increment!
    #   If trunc=False (late rounding of bit 0 when y_unit_shift==27):
    #     - W = ((y << k) + 1) >> 1, then bits 0..32 (R=33) or 1..32 (R=32) with base weight 2^{28}!
    # With 26-bit y (y_unit_shift = 28):
    #   - R=33 uses bits 0..32 of (y << k) -> weights 2^{28} .. 2^{60}!
    #   - R=32 uses bits 1..32 of (y << k) -> weights 2^{29} .. 2^{60}!
    drop_bits = (61 - y_unit_shift) - R
    assert drop_bits >= 0, (y_unit_shift, R, drop_bits)

    inp = load(tag)
    truths = load('truth')
    mask = np.empty(N, np.int64)
    err = np.empty(N, np.int64)
    # Nominal binary angles: bit j of mask has weight 2^{61 - R + j}
    base_exp = 61 - R
    angles = np.array([1 << (base_exp + j) for j in range(R)], dtype=np.int64)

    K = 1 << (27 + amp)
    s_head = 26 - 2 * m + amp
    F_head = s_head + m + 3
    cts = Counter()
    keys = []

    for x in chunks():
        I = idx(x)
        z = inp[I]
        k = main_k(x, tag)
        d = z['d'].astype(np.int64)
        u = z['u'].astype(np.int64)

        if ps == 0:
            M = ((1 << 27) + u + bias) << amp
        else:
            r = (k >> (3 - ps)) & ((1 << ps) - 1) if raw_k else (np.minimum(k, 7) >> (3 - ps))
            val = ((1 << 27) + u + bias) << amp
            if quant == 'center':
                # M = 2^ps * floor((val - r)/2^ps + 1/2) + r = 2^ps * ((val - r + 2^{ps-1}) // 2^ps) + r
                M = (((val - r + (1 << (ps - 1))) >> ps) << ps) + r
            elif quant == 'floor':
                M = ((val >> ps) << ps) + r
            else:
                raise ValueError(quant)

        y, rem = do_div(M, m, d, sh, 0, rule, wrap, cts)
        w_raw = y << k
        if not trunc and y_unit_shift == 27:
            W = (w_raw + 1) >> 1
            eff_drop = drop_bits - 1
        else:
            W = w_raw
            eff_drop = drop_bits

        cm = (W >> eff_drop) & ((1 << R) - 1)
        # Coarse bits (>= 1/8 turn): bit (eff_drop + R) is 1/8 turn (2^61), +1 is 1/4, +2 is 1/2
        lift = (W >> (eff_drop + R)) & 7
        mask[I] = cm
        # Exact phase error modulo 2^64 (signed int64)
        # Nominal value of cm is cm << base_exp; lift is lift << 61
        nom = (cm << base_exp) + (lift << 61)
        err[I] = (nom - truths[I, 0]).astype(np.int64)

        cts['lift_odd'] += int((lift & 1).sum())
        cts['absNmax'] = max(cts['absNmax'], int(np.abs(M - K).max()))
        cts['ymax'] = max(cts['ymax'], int(y.max()))
        if x[0] == 1:
            kk = ((k // 8) << (3 - ps)) + (k & ((1 << (3 - ps)) - 1)) if ps else k
            for i in range(255):
                keys.append((int(d[i]), int(M[i]), int(kk[i])))
        for h in (s_head - 1, s_head, s_head + 1):
            D = d << h
            H = (K + (D >> 1)) // D
            rr = M - H * D
            cts[f'illegal{h}'] += int(np.sum(np.abs(rr) >= D))
            cts[f'headerr{h}'] += int(np.sum((y >> (h + sh)) != H - (rr < 0)))

    cts['small_alias'] = len(keys) - len(set(keys))
    del inp, z

    fitres = solve(mask, err, truths[:, 1], R, bound=1e13)
    fitted = angles + np.array(fitres['adjust'], np.int64)
    tnum = sum(int(i % MOD == 0 and i % (1 << 62) != 0) for i in fitted) + int(cts['lift_odd'] > 0)
    nrot = sum(int(i % MOD != 0) for i in fitted)
    charge = price_rot(nrot, fitres['fit']['margin'], tnum)
    return dict(
        tag=tag, m=m, ps=ps, amp=amp, R=R, sh=sh, rule=rule, quant=quant, wrap=wrap,
        bias=bias, trunc=trunc, s_head=s_head, F_head=F_head,
        margin=int(fitres['fit']['margin']), bad=int(fitres['fit']['bad']),
        worst_x=int(fitres['fit']['margin_x']), bound=round(fitres['numerical_bound'], 1),
        nrot=nrot, baseT=tnum, charge=charge,
        wrap_events=int(cts['wrap_events']), small_alias=int(cts['small_alias']),
        illegal_s=int(cts[f'illegal{s_head}']), illegal_sm1=int(cts[f'illegal{s_head-1}']),
        absNmax=int(cts['absNmax']), ymax=int(cts['ymax']),
        peak_mb=round(psutil.Process().memory_info().peak_wset / 1e6, 1),
    )

def main():
    t0 = time.time()
    cases = [
        # 1) DD4 Binary RPS-2 (Q=34, s=19, F=26, ZERO 9/4 scaling, ZERO L2, ZERO J-lift!)
        ("d4_bin_p2_amp1_R32_trunc_a", dict(tag="d4", ps=2, amp=1, R=32, rule='a', trunc=True, bias=0)),
        ("d4_bin_p2_amp1_R32_late_a",  dict(tag="d4", ps=2, amp=1, R=32, rule='a', trunc=False, bias=0)),
        ("d4_bin_p2_amp1_R32_trunc_r", dict(tag="d4", ps=2, amp=1, R=32, rule='r', trunc=True, bias=0)),
        ("d4_bin_p2_amp1_R33_trunc_a", dict(tag="d4", ps=2, amp=1, R=33, rule='a', trunc=True, bias=0)),
        ("d4_bin_p2_amp1_R33_late_a",  dict(tag="d4", ps=2, amp=1, R=33, rule='a', trunc=False, bias=0)),
        ("d4_bin_p2_amp1_R32_sh3_a",   dict(tag="d4", ps=2, amp=1, R=32, rule='a', trunc=True, sh_override=3, bias=0)),
        ("d4_bin_p2_amp1_R33_sh3_a",   dict(tag="d4", ps=2, amp=1, R=33, rule='a', trunc=True, sh_override=3, bias=0)),

        # 2) DD5 Binary RPS-2 (Q=34, s=17, F=25, ZERO 9/4 scaling!) & RPS-1 (amp=0 physical wrap check!)
        ("d5_bin_p2_amp1_R32_trunc_a", dict(tag="d5", ps=2, amp=1, R=32, rule='a', trunc=True, bias=0)),
        ("d5_bin_p2_amp1_R32_late_a",  dict(tag="d5", ps=2, amp=1, R=32, rule='a', trunc=False, bias=0)),
        ("d5_bin_p2_amp1_R33_trunc_a", dict(tag="d5", ps=2, amp=1, R=33, rule='a', trunc=True, bias=0)),
        ("d5_bin_p2_amp1_R32_sh4_a",   dict(tag="d5", ps=2, amp=1, R=32, rule='a', trunc=True, sh_override=4, bias=0)),
        ("d5_bin_p2_amp1_R33_sh4_a",   dict(tag="d5", ps=2, amp=1, R=33, rule='a', trunc=True, sh_override=4, bias=0)),
        ("d5_bin_p1_amp0_R33_phys_a",  dict(tag="d5", ps=1, amp=0, R=33, rule='a', trunc=True, sh_override=5, bias=0)),
        ("d5_bin_p1_amp0_R32_phys_a",  dict(tag="d5", ps=1, amp=0, R=32, rule='a', trunc=True, sh_override=5, bias=0)),

        # 3) DD6 Binary RPS-2 (Q=34, s=15, F=24 -> MATCHES #38's 73.75-T BM_HEAD!!) & RPS-1 & p=0 (Q=35)
        ("d6_bin_p2_amp1_R32_trunc_a_b-1", dict(tag="d6", ps=2, amp=1, R=32, rule='a', trunc=True, bias=-1)),
        ("d6_bin_p2_amp1_R32_late_a_b-1",  dict(tag="d6", ps=2, amp=1, R=32, rule='a', trunc=False, bias=-1)),
        ("d6_bin_p2_amp1_R33_trunc_a_b-1", dict(tag="d6", ps=2, amp=1, R=33, rule='a', trunc=True, bias=-1)),
        ("d6_bin_p2_amp1_R32_sh5_a_b-1",   dict(tag="d6", ps=2, amp=1, R=32, rule='a', trunc=True, sh_override=5, bias=-1)),
        ("d6_bin_p2_amp1_R33_sh5_a_b-1",   dict(tag="d6", ps=2, amp=1, R=33, rule='a', trunc=True, sh_override=5, bias=-1)),
        ("d6_bin_p2_amp1_R33_sh5_r_b-1",   dict(tag="d6", ps=2, amp=1, R=33, rule='r', trunc=True, sh_override=5, bias=-1)),
        ("d6_bin_p1_amp0_R33_phys_a_b-1",  dict(tag="d6", ps=1, amp=0, R=33, rule='a', trunc=True, sh_override=6, bias=-1)),
        ("d6_bin_p0_amp0_R32_phys_a_b-1",  dict(tag="d6", ps=0, amp=0, R=32, rule='a', trunc=True, sh_override=6, bias=-1)),
        ("d6_bin_p0_amp0_R33_phys_a_b-1",  dict(tag="d6", ps=0, amp=0, R=33, rule='a', trunc=True, sh_override=6, bias=-1)),
    ]
    results = {}
    for name, kw in cases:
        tc = time.time()
        res = eval_binary(**kw)
        res['secs'] = round(time.time() - tc, 1)
        results[name] = res
        print(f"{name:32s} | Q_F={res['F_head']:2d} sh={res['sh']} R={res['R']} | "
              f"bad={res['bad']:5d} margin={res['margin']:12d} C_rot={str(round(res['charge'],2)) if res['charge'] else 'FAIL':>6s} | "
              f"wrap={res['wrap_events']:4d} ill={res['illegal_s']:3d} alias={res['small_alias']} | "
              f"{res['secs']}s {res['peak_mb']}MB", flush=True)
    out_path = OUT_DIR / "r3_exp1_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
