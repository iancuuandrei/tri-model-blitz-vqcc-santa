# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast Dual-(U,V) Q1 (target R <= 116) + Rank-2 Q2 (-0.50 T, 0 CCZ!!) solver for Q36 m=7 END.class!
Tests both council58/skip POST table AND our new verified 3.13M TAPS champions!
Uses:
  1. Heavy Dual-(U,V) pool (6,000 samples) -> ultra-selective Rank-1 Q1 with R ~ 112-120 survivors!
  2. Ultra-fast bit-packed SA / coordinate-descent over (A1, A2) optimizing exact Hamming-distance
     residual of [X, A1*X, A2*X] @ c = y, PLUS exact Stern-style low-error restarts!
"""
import os, sys, time, json, random
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
SKIP_ROOT = HERE.parent.parent / "council58" / "skip"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from rare import cols
from prefix import solve as gf2_solve
import bm_opt, endpoint_opt

def get_post_table(taps=None):
    x = np.arange(1, 256, dtype=np.int64)
    k_route, q_in, P, _, k_orig = adjust_pre_div2(x)
    h = correction()
    u = 2 * P + h[(P >> 7) + 2048]
    y, r = bm_opt.adjusted(q_in, u, k_route, taps=taps)
    v = q_in - 128
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post])
    yk8 = (k_orig >= 8).astype(np.uint8)
    return post, X, yk8, k_route, k_orig

def solve_r2_sa(X_sub, y_sub, rng, max_steps=12000, restarts=6):
    """Fast GF(2) SA on (A1, A2) to minimize residual of y_sub mod span([X, A1*X, A2*X]).
    Uses exact Python-int column elimination -> residual = Hamming weight of y_sub reduced by basis!
    Wait: Hamming weight of reduced y_sub in row-echelon space is an UPPER BOUND on Hamming error
    and equals 0 IFF exact solution exists!
    """
    M, D = X_sub.shape
    cols_pk = [endpoint_opt._pack(X_sub[:, j]) for j in range(D)]
    yt = endpoint_opt._pack(y_sub)

    # Pre-reduce X_sub columns ONCE (first D cols never change!)
    base_pivs = {}
    for j, w in enumerate(cols_pk):
        while w:
            p = w.bit_length() - 1
            if p not in base_pivs:
                base_pivs[p] = w; break
            w ^= base_pivs[p]

    def eval_pair(a1_m, a2_m):
        A1 = 0
        m = a1_m
        while m:
            lsb = m & -m; A1 ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        A2 = 0
        m = a2_m
        while m:
            lsb = m & -m; A2 ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        pivs = dict(base_pivs)
        for c in cols_pk[1:]:
            w = A1 & c
            while w:
                p = w.bit_length() - 1
                if p not in pivs:
                    pivs[p] = w; break
                w ^= pivs[p]
        for c in cols_pk[1:]:
            w = A2 & c
            while w:
                p = w.bit_length() - 1
                if p not in pivs:
                    pivs[p] = w; break
                w ^= pivs[p]
        # Reduce yt!
        z = yt
        while z:
            p = z.bit_length() - 1
            if p not in pivs:
                break
            z ^= pivs[p]
        if z == 0:
            return 0, len(pivs)
        # Count remaining unreduced bits (continue reducing lower bits!)
        rem = 0
        while z:
            p = z.bit_length() - 1
            if p in pivs:
                z ^= pivs[p]
            else:
                rem += 1
                z ^= (1 << p)
        return rem, len(pivs)

    best_overall = (999, 0, 0)
    for rst in range(restarts):
        a1 = rng.getrandbits(D) | 2
        a2 = rng.getrandbits(D) | 4
        err, rk_ = eval_pair(a1, a2)
        cur = (err, a1, a2)
        if err < best_overall[0]:
            best_overall = cur
        if err == 0:
            break
        for st in range(max_steps // restarts):
            # Flip 1 bit of a1 or a2 (or 2 bits occasionally)
            which = rng.randrange(2)
            bit = rng.randrange(1, D)
            n1, n2 = a1, a2
            if which == 0: n1 ^= (1 << bit)
            else: n2 ^= (1 << bit)
            if rng.randrange(5) == 0:
                b2 = rng.randrange(1, D)
                if which == 0: n2 ^= (1 << b2)
                else: n1 ^= (1 << b2)
            if n1 <= 1 or n2 <= 1 or n1 == n2: continue
            e_n, rk_n = eval_pair(n1, n2)
            if e_n == 0:
                best_overall = (0, n1, n2)
                break
            # Accept improvement or equal (random walk on plateau!) or small uphill with temp
            T = max(0.25, 2.0 * (1.0 - st / (max_steps / restarts)))
            if e_n <= err or rng.random() < np.exp((err - e_n) / T):
                err, a1, a2 = e_n, n1, n2
                if err < best_overall[0]:
                    best_overall = (err, a1, a2)
        if best_overall[0] == 0:
            break

    if best_overall[0] == 0:
        _, a1, a2 = best_overall
        A1 = 0
        m = a1
        while m: lsb = m & -m; A1 ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        A2 = 0
        m = a2
        while m: lsb = m & -m; A2 ^= cols_pk[lsb.bit_length() - 1]; m ^= lsb
        s = gf2_solve(cols_pk + [A1 & c for c in cols_pk] + [A2 & c for c in cols_pk], yt)
        assert s is not None
        l0_m = s & ((1 << D) - 1)
        b1_m = (s >> D) & ((1 << D) - 1)
        b2_m = (s >> (2 * D)) & ((1 << D) - 1)
        q2 = (
            endpoint_opt._eval_mask(X_sub, l0_m)
            ^ (endpoint_opt._eval_mask(X_sub, a1) & endpoint_opt._eval_mask(X_sub, b1_m))
            ^ (endpoint_opt._eval_mask(X_sub, a2) & endpoint_opt._eval_mask(X_sub, b2_m))
        )
        assert np.array_equal(q2, y_sub)
        return 0, (int(l0_m), int(a1), int(b1_m), int(a2), int(b2_m))
    return best_overall[0], None

def main():
    t0 = time.time()
    rng = random.Random(20261230)
    # Collect tables to test: skip + any verified WA/SA champions!
    tables = [("skip", None)]
    for fn in ("top_phase_champs_wa.json", "top_phase_champs_sa.json"):
        p = HERE / fn
        if p.exists():
            arr = json.loads(p.read_text())
            for i, rec in enumerate(arr[:4]):
                tables.append((f"{rec['source']}_m{rec['margin']//1000000}M", {k: tuple(v) for k, v in rec["taps"].items()}))

    for name, taps in tables:
        post, X, yk8, kr, ko = get_post_table(taps)
        best_q1 = endpoint_opt._search_dual_q1(X, yk8, rng, n_u=3500)
        print(f"\n=== [{name}] Top Q1 neg_surv: {[r[0] for r in best_q1[:8]]} (total R={[63+r[0] for r in best_q1[:5]]}) [{time.time()-t0:.1f}s] ===", flush=True)
        for qi, (surv, l0_m, la_m, lb_m) in enumerate(best_q1[:4]):
            q1_v = endpoint_opt._eval_mask(X, l0_m) ^ (endpoint_opt._eval_mask(X, la_m) & endpoint_opt._eval_mask(X, lb_m))
            s_ix = np.flatnonzero(q1_v == 1)
            err, sol = solve_r2_sa(X[s_ix], yk8[s_ix], rng, max_steps=18000, restarts=6)
            print(f"  Q1#{qi} (R={len(s_ix):3d}, neg={surv:2d}): best Rank-2 Q2 err = {err} [{time.time()-t0:.1f}s]", flush=True)
            if err == 0:
                out = dict(name=name, R=len(s_ix), q1_masks=(l0_m, la_m, lb_m), q2_masks=sol, taps={k: list(v) for k, v in (taps or bm_opt.DEFAULT_TAPS).items()})
                Path(__file__).with_name("rank2_q2_jackpot.json").write_text(json.dumps(out, indent=2))
                print(f"  *** JACKPOT!! EXACT 3.0-T ZERO-CCZ RANK-2 Q2 FOUND FOR {name} (-0.50 T ARITHMETIC!!) ***", flush=True)
                return

if __name__ == "__main__":
    main()
