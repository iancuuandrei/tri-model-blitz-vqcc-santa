# SPDX-License-Identifier: Apache-2.0
"""Find ULTRA-LOW-SURVIVOR Rank-1 Q1 (target <= 112-118 total survivors, vs skip's 132!)
and solve EXACT Rank-2 Q2 = L0 ^ (A1&B1) ^ (A2&B2) on survivors (saves -0.50 T in END.class, 0 CCZ!).
Method for ultra-low-survivor Q1 on 255 rows (63 k>=8, 192 k=7) in 31 affine cols:
  Q1 = L0 ^ (A & B) == 1 on all 63 hi rows  <=>  ~Q1 = (1 ^ L0) ^ (A & B) == 0 on all 63 hi rows!
  Pick U, V (two affine forms on 31 cols) such that:
    S_U = {hi : U == 1} and S_V = {hi : V == 1} are DISJOINT and |S_U| + |S_V| <= 29!
    Then there exists a 2-dim+ space of affine forms La equal to 1 on S_U and 0 on S_V!
    Wait: set L0 = 1 ^ U, A = La, B = U ^ V!
    Check Q1 = (1 ^ U) ^ (La & (U ^ V)) on ALL 63 hi rows:
      - on S_U: U=1, V=0, La=1 -> Q1 = 0 ^ (1 & 1) = 1!!
      - on S_V: U=0, V=1, La=0 -> Q1 = 1 ^ (0 & 1) = 1!!
      - elsewhere on hi: U=0, V=0 -> Q1 = 1 ^ 0 = 1!!
    AND on lo (192 rows of k=7): Q1 == 0 whenever (U=1 & (La=0 or V=1)) OR (U=0 & La=1 & V=1)!
    If U has high weight on lo (~100/192) and low weight on hi (~14/63), Q1 kills ~135-145/192 of lo!!
  Step 1: Find the top 200 low-weight-on-hi (w_hi <= 16) / high-weight-on-lo affine forms via Stern-ISD!
  Step 2: Pair ALL disjoint (U, V) with w_hi(U) + w_hi(V) <= 30, optimize La in the exact affine solution space
          to MINIMIZE lo survivors!
  Step 3: On the smallest survivor sets (|S| ~ 110-118!), run Joint Rank-2 Q2 solver!
"""
import os, sys, time, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from probe_q2_rank2_joint import get_post_table, _mask_eval

def pk(v):
    return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

def find_low_hi_forms(X_hi, X_lo, n_iters=6000, seed=42):
    """Stern / random-basis ISD to find affine forms with SMALL weight on X_hi (63 rows) and LARGE weight on X_lo (192 rows)!"""
    rng = np.random.default_rng(seed)
    N_hi, C = X_hi.shape
    # Any 30 rows of X_hi define a 1-dim nullspace vector (weight <= 63 - 30 = 33, often 11-18!!)!
    # Even faster: sample 30 rows -> Gaussian elimination on 30 x 31 -> 1 or more null vectors!
    # Pack each row of X_hi as a 31-bit integer!
    rows_hi = [sum(int(X_hi[r, j]) << j for j in range(C)) for r in range(N_hi)]
    hi_cols = [pk(X_hi[:, j]) for j in range(C)]
    lo_cols = [pk(X_lo[:, j]) for j in range(C)]
    ALL_HI = (1 << N_hi) - 1
    ALL_LO = (1 << len(X_lo)) - 1

    def eval_mask(m):
        vh = 0; vl = 0
        for j in range(C):
            if (m >> j) & 1:
                vh ^= hi_cols[j]; vl ^= lo_cols[j]
        return vh, vl

    seen = {}
    for _ in range(n_iters):
        idx = rng.choice(N_hi, size=30, replace=False)
        # RREF on 30 rows of 31 bits to get nullspace mask(s)!
        piv = {}
        for r in idx:
            w = rows_hi[r]
            while w:
                p = (w & -w).bit_length() - 1
                if p not in piv:
                    piv[p] = w; break
                w ^= piv[p]
        free = [j for j in range(C) if j not in piv]
        # Back-substitute for each free bit
        # First fully reduce piv
        pkeys = sorted(piv.keys())
        for p in reversed(pkeys):
            rp = piv[p]
            for q in pkeys:
                if q < p and ((piv[q] >> p) & 1):
                    piv[q] ^= rp
        for fb in free:
            m = 1 << fb
            for p, rp in piv.items():
                if (rp >> fb) & 1:
                    m |= 1 << p
            # Test both m and m ^ 1 (complement)
            for mm in (m, m ^ 1):
                if mm in seen: continue
                vh, vl = eval_mask(mm)
                wh = vh.bit_count()
                if wh <= 19:
                    seen[mm] = (wh, vl.bit_count(), vh, vl)
    # Sort by (wh, -wl)
    forms = sorted([(wh, -wl, mm, vh, vl) for mm, (wh, wl, vh, vl) in seen.items()])
    return forms, hi_cols, lo_cols

def synth_best_q1(X, y_hi):
    X_hi = X[y_hi == 1]
    X_lo = X[y_hi == 0]
    C = X.shape[1]
    forms, hi_cols, lo_cols = find_low_hi_forms(X_hi, X_lo, n_iters=6000, seed=42)
    print(f"Found {len(forms)} low-hi forms (min wh={forms[0][0]}, top5 wh={[f[0] for f in forms[:5]]})", flush=True)
    # Filter to top 350 forms with smallest wh (and best wl/wh)
    pool = forms[:400]
    # Find disjoint (U, V) pairs with wh(U) + wh(V) <= 29!
    # Wait: for each disjoint pair (U, V):
    #   Need La == 1 on S_U and La == 0 on S_V (constraints = wh_u + wh_v <= 29 -> >= 2 free affine dims!).
    #   Solve exact La = La_0 ^ span(null_UV) and test ALL vectors in the small nullspace (dim <= 5 -> <= 32 vectors!)
    #   to pick the EXACT best La minimizing lo survivors!!
    rows_hi = [sum(int(X_hi[r, j]) << j for j in range(C)) for r in range(len(X_hi))]
    ALL_LO = (1 << len(X_lo)) - 1

    best_q1s = []
    checked = 0
    for i in range(len(pool)):
        wh_u, nwl_u, mu, vhu, vlu = pool[i]
        if wh_u > 16: continue
        for j in range(i + 1, len(pool)):
            wh_v, nwl_v, mv, vhv, vlv = pool[j]
            if wh_u + wh_v > 29: continue
            if vhu & vhv: continue  # must be disjoint on hi!
            checked += 1
            # Solve La == 1 on S_U, La == 0 on S_V!
            # Rows = indices in S_U (rhs=1) and S_V (rhs=0)
            piv = {}
            ok = True
            for bit_r in range(len(X_hi)):
                in_u = (vhu >> bit_r) & 1
                in_v = (vhv >> bit_r) & 1
                if not (in_u or in_v): continue
                w = (rows_hi[bit_r] << 1) | in_u
                while w >= 2:
                    wc = w >> 1
                    p = (wc & -wc).bit_length()  # >= 1
                    if p not in piv:
                        piv[p] = w; break
                    w ^= piv[p]
                else:
                    if w == 1:
                        ok = False; break
            if not ok: continue
            # Fully reduce piv!
            pkeys = sorted(piv.keys())
            for p in reversed(pkeys):
                rp = piv[p]
                for q in pkeys:
                    if q < p and ((piv[q] >> p) & 1):
                        piv[q] ^= rp
            # Particular solution (free vars = 0)
            la0 = 0
            for p, rp in piv.items():
                if rp & 1: la0 |= 1 << (p - 1)
            # Nullspace vectors
            free_vars = [b for b in range(C) if (b + 1) not in piv]
            nulls = []
            for fb in free_vars[:5]:  # cap at 5 free dims -> 32 combos
                nm = 1 << fb
                for p, rp in piv.items():
                    if (rp >> (fb + 1)) & 1: nm |= 1 << (p - 1)
                nulls.append(nm)

            # Evaluate lo vector for la0 and each null!
            def lo_of(m):
                vl = 0
                for b in range(C):
                    if (m >> b) & 1: vl ^= lo_cols[b]
                return vl
            vla0 = lo_of(la0)
            vnulls = [lo_of(nm) for nm in nulls]
            # Try BOTH orientations: (U, V) with L0=1^U, B=U^V AND (V, U) with L0=1^V, B=U^V!
            uv_lo = vlu ^ vlv
            for comb in range(1 << len(nulls)):
                vla = vla0; mla = la0
                for bi in range(len(nulls)):
                    if (comb >> bi) & 1:
                        vla ^= vnulls[bi]; mla ^= nulls[bi]
                # Orientation 1: Q1 = (1 ^ U) ^ (La & (U ^ V))
                q1_lo = (ALL_LO ^ vlu) ^ (vla & uv_lo)
                sv = q1_lo.bit_count()
                if sv <= 60:
                    best_q1s.append((sv + 63, sv, (mu ^ 1, mla, mu ^ mv)))
                # Orientation 2: Q1 = (1 ^ V) ^ ((1 ^ La) & (U ^ V))
                q1_lo2 = (ALL_LO ^ vlv) ^ ((ALL_LO ^ vla) & uv_lo)
                sv2 = q1_lo2.bit_count()
                if sv2 <= 60:
                    best_q1s.append((sv2 + 63, sv2, (mv ^ 1, mla ^ 1, mu ^ mv)))
            if checked >= 8000:
                break
        if checked >= 8000:
            break

    best_q1s.sort(key=lambda t: t[0])
    # Deduplicate by mask
    uniq = []
    seen_m = set()
    for row in best_q1s:
        if row[2] not in seen_m:
            seen_m.add(row[2]); uniq.append(row)
    print(f"Checked {checked} disjoint (U,V) pairs -> {len(uniq)} Q1s with <= 123 total survivors!", flush=True)
    for row in uniq[:10]:
        print(f"  total_surv={row[0]} (k7={row[1]}/192), masks={row[2]}")
    return uniq

def search_rank2_q2(X, y_hi, q1_masks, label, restarts=40, steps=500):
    L0, A, B = q1_masks
    q1v = _mask_eval(X, L0) ^ (_mask_eval(X, A) & _mask_eval(X, B))
    assert np.all(q1v[y_hi == 1] == 1), "Q1 failed on k>=8!"
    surv = np.flatnonzero(q1v == 1)
    XS = X[surv]; yS = y_hi[surv]
    R, C = XS.shape
    xcols = [pk(XS[:, j]) for j in range(C)]
    y_pk = pk(yS)

    base_pivs = {}
    for j, w in enumerate(xcols):
        cm = 1 << j
        while w:
            p = (w & -w).bit_length() - 1
            if p not in base_pivs:
                base_pivs[p] = (w, cm); break
            bw, bcm = base_pivs[p]
            w ^= bw; cm ^= bcm

    def eval_ab(a1_pk, a2_pk):
        pivs = dict(base_pivs)
        for blk, apk in ((1, a1_pk), (2, a2_pk)):
            base_j = blk * C
            for j in range(C):
                w = xcols[j] & apk
                cm = 1 << (base_j + j)
                while w:
                    p = (w & -w).bit_length() - 1
                    if p not in pivs:
                        pivs[p] = (w, cm); break
                    bw, bcm = pivs[p]
                    w ^= bw; cm ^= bcm
        z = y_pk; sol_m = 0
        for p in sorted(pivs.keys()):
            if (z >> p) & 1:
                bw, bcm = pivs[p]
                z ^= bw; sol_m ^= bcm
        return z.bit_count(), len(pivs), sol_m

    def m2pk(m):
        v = 0
        for j in range(C):
            if (m >> j) & 1: v ^= xcols[j]
        return v

    rng = np.random.default_rng(777)
    best_err = 999
    for r in range(restarts):
        m1 = int(rng.integers(1, 1 << C))
        m2 = int(rng.integers(1, 1 << C))
        a1 = m2pk(m1); a2 = m2pk(m2)
        ce, cr, cs = eval_ab(a1, a2)
        for st in range(steps):
            if ce == 0:
                L0_m = cs & ((1 << C) - 1)
                B1_m = (cs >> C) & ((1 << C) - 1)
                B2_m = (cs >> (2 * C)) & ((1 << C) - 1)
                pred = (_mask_eval(XS, L0_m)
                        ^ (_mask_eval(XS, m1) & _mask_eval(XS, B1_m))
                        ^ (_mask_eval(XS, m2) & _mask_eval(XS, B2_m)))
                assert np.array_equal(pred, yS)
                print(f"  *** EXACT RANK-2 Q2 FOUND on {label} (R={R})!! ***", flush=True)
                print(f"      Q1={q1_masks}")
                print(f"      Q2_RANK2=(L0={L0_m}, A1={m1}, B1={B1_m}, A2={m2}, B2={B2_m})")
                return (q1_masks, (L0_m, m1, B1_m, m2, B2_m))
            if st > 0 and st % 18 == 0:
                b1 = (cs >> C) & ((1 << C) - 1)
                b2 = (cs >> (2 * C)) & ((1 << C) - 1)
                if b1 and b2:
                    nb1, nb2 = m2pk(b1), m2pk(b2)
                    ne, nr, ns = eval_ab(nb1, nb2)
                    if ne <= ce:
                        m1, m2, a1, a2, ce, cr, cs = b1, b2, nb1, nb2, ne, nr, ns
                        continue
            cand = (999, None)
            for _ in range(12):
                wch = int(rng.integers(0, 2))
                bit = int(rng.integers(0, C))
                if wch == 0:
                    nm1 = m1 ^ (1 << bit); na1 = a1 ^ xcols[bit]
                    ne, nr, ns = eval_ab(na1, a2)
                    if ne < cand[0]: cand = (ne, (nm1, m2, na1, a2, ne, nr, ns))
                else:
                    nm2 = m2 ^ (1 << bit); na2 = a2 ^ xcols[bit]
                    ne, nr, ns = eval_ab(a1, na2)
                    if ne < cand[0]: cand = (ne, (m1, nm2, a1, na2, ne, nr, ns))
            if cand[0] <= ce or (cand[0] == ce + 1 and rng.random() < 0.12):
                m1, m2, a1, a2, ce, cr, cs = cand[1]
                if ce < best_err: best_err = ce
    print(f"  [{label} R={R}] best_err={best_err}", flush=True)
    return None

def main():
    t0 = time.time()
    X, y_hi, _ = get_post_table()
    q1s = synth_best_q1(X, y_hi)
    for idx, (tot, k7, masks) in enumerate(q1s[:5]):
        res = search_rank2_q2(X, y_hi, masks, f"Q1#{idx}_{tot}", restarts=25, steps=350)
        if res is not None:
            Path(__file__).with_name("end_q2_rank2_sol.json").write_text(
                json.dumps({"q1": list(res[0]), "q2_rank2": list(res[1]), "surv": tot}, indent=2)
            )
            break
    print(f"Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
