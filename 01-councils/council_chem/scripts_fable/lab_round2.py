"""Round 2 laboratory batch on the 24-orbital sub-active-space of the real FeMoCo tensor.

Sets (each fit is run to convergence; results are appended to results/lab_round2.json as they finish):
  D  coset (XOR-mask) sharing designs on a miniature address layout  a = 24 + rho*39 + b   (Bridge #1 physics)
  A  Neon's O(RC) Polar-Quartimax initialisation versus unrotated and random initialisation (same optimiser)
  B  the law below B = N at fixed R*B (does small B do better than kappa/(R B^2)? does localisation help there?)
  C  Astra's projector objective: e2^2 versus e2^2 + mu*e_out^2, final e2 / e_out / robustness to frame noise

usage: python lab_round2.py [sets, default DABC] [iters, default 6000]
"""
import json
import sys
import time

import _paths
import fx_common as fx
import numpy as np

from lab_core import Lab, coset_design, design_stats, unshared

sets = sys.argv[1] if len(sys.argv) > 1 else "DABC"
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
lab = Lab(24)
out_file = _paths.RESULTS / "lab_round2.json"
out = json.loads(out_file.read_text()) if out_file.exists() else {}
out.setdefault("meta", {"n_sub": 24, "pairs": lab.npair, "M_norm_Ha": lab.m_norm, "iters": iters})
t0 = time.time()


def record(key, row):
    out.setdefault(key, []).append(row)
    fx.dump_json(out_file, out)
    print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, f"{time.time() - t0:.0f}s", flush=True)


def cc(R, target_rc=90):
    return int(np.ceil(target_rc / R))


if "D" in sets:
    # miniature of the real layout: 24 "one-body" rows, then R groups of B = 31 (odd, not bit-aligned), 8 address bits.
    # mask 224 leaves every one-body row without a valid partner and gives no duplicate slot inside a group:
    # the analogue of (13,127,32) + mask 1856 (57 % of the rows, 82 % of the pairs).
    R, B, n1 = 6, 31, 24
    full = R * B
    bits = int(np.ceil(np.log2(n1 + full)))
    C = cc(R)
    e, _, _ = lab.fit(R, B, C, unshared(R, B), restarts=2, iters=iters)
    record("D_coset", {"tag": "U(6,31) unshared", "R": R, "B": B, "C": C, **design_stats(unshared(R, B)), "e_mHa": 1e3 * e})
    tie, forced = coset_design(R, B, n1, [224])
    e, _, _ = lab.fit(R, B, C, tie, restarts=2, iters=iters)
    record("D_coset", {"tag": "X1 one mask (224)", "masks": [224], "R": R, "B": B, "C": C, "forced": forced, **design_stats(tie), "e_mHa": 1e3 * e})
    two = []
    for k1 in range(1, 1 << bits):
        for k2 in range(k1 + 1, 1 << bits):
            tie, forced = coset_design(R, B, n1, [k1, k2])
            st = design_stats(tie)
            if st["dup_slots"] == 0 and forced <= n1 and 0.28 <= st["n_distinct"] / full <= 0.45:
                two.append((st["distinct_pairs"], st["n_distinct"], forced, (k1, k2)))
    if two:
        best2 = max(two)
        tie, forced = coset_design(R, B, n1, list(best2[3]))
        # slots that share a coset with a one-body row are a separate distinct vector here (conservative: they
        # still cost a row but are not shared), exactly as design_stats counts them
        e, _, _ = lab.fit(R, B, C, tie, restarts=2, iters=iters)
        record("D_coset", {"tag": "X2 two masks (exhaustive best)", "masks": list(best2[3]), "R": R, "B": B, "C": C, "forced": forced,
                           "candidates": len(two), **design_stats(tie), "e_mHa": 1e3 * e})
    for Rr in (4, 3, 2):
        Cc = min(B, cc(Rr))
        e, _, _ = lab.fit(Rr, B, Cc, unshared(Rr, B), restarts=2, iters=iters)
        record("D_coset", {"tag": f"U({Rr},31) unshared reference", "R": Rr, "B": B, "C": Cc, **design_stats(unshared(Rr, B)), "e_mHa": 1e3 * e})

if "A" in sets or "B" in sets:
    loc_cache = {}

    def loc_factors(k):
        if k not in loc_cache:
            lf = lab.factors(k)
            q, hist = lab.polar_quartimax(lf, iters=300)
            loc_cache[k] = (lf, lf @ q, hist)
        return loc_cache[k]

if "A" in sets:
    for (R, B, C) in [(3, 40, 30), (6, 40, 15)]:
        lf, ly, hist = loc_factors(R * C)
        r99_u, ipr_u = lab.localisation_stats(lf)
        r99_l, ipr_l = lab.localisation_stats(ly)
        base = {"R": R, "B": B, "C": C, "RB2": R * B * B, "avg_r99_unrot": r99_u, "sv_ipr_unrot": ipr_u,
                "avg_r99_loc": r99_l, "sv_ipr_loc": ipr_l, "J_gain": hist[-1] / hist[0],
                "factor_change_mHa": 1e3 * float(np.linalg.norm(lf @ lf.T - ly @ ly.T))}
        tie = unshared(R, B)
        for label, yfull in (("polar_quartimax", ly), ("unrotated", lf)):
            v0, w0 = lab.init_from_factors(yfull, R, B, C)
            e0 = lab.e2(v0, w0, tie)
            for steps in (60,):
                e60, _, _ = lab.fit(R, B, C, tie, init=(v0, w0), iters=steps)
            e, _, _ = lab.fit(R, B, C, tie, init=(v0, w0), iters=iters)
            record("A_polar_quartimax", {**base, "init": label, "e_init_mHa": 1e3 * e0, "e_after_60_steps_mHa": 1e3 * e60,
                                         "e_converged_mHa": 1e3 * e})
        e, _, _ = lab.fit(R, B, C, tie, restarts=2, iters=iters)
        record("A_polar_quartimax", {**base, "init": "random (best of 2)", "e_converged_mHa": 1e3 * e})

if "B" in sets:
    for (R, B, C) in [(8, 30, 12), (12, 20, 8), (24, 10, 4)]:
        tie = unshared(R, B)
        e, _, _ = lab.fit(R, B, C, tie, restarts=2, iters=iters)
        row = {"R": R, "B": B, "C": C, "RB": R * B, "RB2": R * B * B, "e_random_mHa": 1e3 * e}
        lf, ly, _ = loc_factors(R * C)
        v0, w0 = lab.init_from_factors(ly, R, B, C)
        e2, _, _ = lab.fit(R, B, C, tie, init=(v0, w0), iters=iters)
        row["e_polar_quartimax_init_mHa"] = 1e3 * e2
        row["e_best_mHa"] = 1e3 * min(e, e2)
        row["product_e_RB2"] = row["e_best_mHa"] * R * B * B
        record("B_small_B", row)

if "C" in sets:
    R, B, C = 3, 40, 30
    tie = unshared(R, B)
    lf = lab.factors(R * C)
    q, _ = lab.polar_quartimax(lf, iters=300)
    v0, w0 = lab.init_from_factors(lf @ q, R, B, C)
    rng = np.random.default_rng(11)
    noise = [rng.normal(size=(R * B, lab.n)) for _ in range(3)]

    def robustness(vd, w, sigma=0.03):
        vals = []
        for z in noise:
            vp = fx.unit(vd + sigma * z / np.sqrt(lab.n))                    # rms |du| = sigma per vector
            e, _ = lab.refit_weights(vp, w, tie)
            vals.append(e)
        return float(np.mean(vals))

    for label, mu, sched in (("e2 only", 0.0, None), ("e2 + 1.0*e_out^2", 1.0, None), ("e2 + 1.0*e_out^2, then e2 only", 1.0, 0.25)):
        if sched is None:
            e, vd, w = lab.fit(R, B, C, tie, init=(v0, w0), iters=iters, mu_out=mu)
        else:
            _, vd1, w1 = lab.fit(R, B, C, tie, init=(v0, w0), iters=int(iters * (1 - sched)), mu_out=mu)
            e, vd, w = lab.fit(R, B, C, tie, init=(vd1, w1), iters=int(iters * sched), mu_out=0.0)
        eo = lab.e_out(vd)
        record("C_e_out_objective", {"objective": label, "R": R, "B": B, "C": C, "e2_mHa": 1e3 * e, "e_out_mHa": 1e3 * eo,
                                     "e_in_mHa": 1e3 * float(np.sqrt(max(e * e - eo * eo, 0.0))),
                                     "e2_after_frame_noise_and_weight_refit_mHa": 1e3 * robustness(vd, w)})
print("lab_round2 done", f"{time.time() - t0:.0f}s", flush=True)
