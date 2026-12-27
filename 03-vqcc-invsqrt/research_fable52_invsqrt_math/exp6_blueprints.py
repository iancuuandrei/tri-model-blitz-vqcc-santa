# SPDX-License-Identifier: Apache-2.0
"""EXP 6 - Bills of materials and scores of the ranked blueprints -> RESULTS.json.

score = Q * (Toffoli + (T_direct + n_rot (0.56 log2(1/eps) + 5.3)) / 4),
eps   = pi * margin / (2^64 n_rot)                       (verify_submission_invsqrt.py)

Two kinds of numbers are kept strictly apart:
  MEASURED   - official/vqk receipts of existing circuits (V30, our wave-11 chassis);
  PROJECTED  - stage ledgers of circuits that do not exist yet.  Rotation charges of projected
               rows come from the full-domain LPs of exp3 (upstream error model e = 3 N-LSB,
               the measured error class of the m=6 direct-division HO); Toffoli deltas of the
               two new identities (RPS, CH) are counted structurally (see DOSSIER section 4, 5).
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def c_rot(n_rot, margin):
    eps = math.pi * margin / 2.0**64 / n_rot
    return n_rot * (0.56 * math.log2(1 / eps) + 5.3) / 4


def load_lp():
    lp = {}
    for f in sorted(HERE.glob("exp3_results_m*.json")):
        lp.update(json.load(open(f)))
    return lp


LP = load_lp()


def lp_charge(m, e, cfg):
    """best (lowest) rotation charge over 32/33 rotations for a configuration tag prefix."""
    best = None
    for key, r in LP.items():
        mm, tag, nr = key.split("|")
        if mm == f"m{m}" and tag.startswith(f"e={e} {cfg}") and r["margin"] > 0:
            if best is None or r["c_rot"] < best[0]:
                best = (r["c_rot"], int(nr), r["margin"])
    return best


rows = []


def add(name, kind, Q, T, crot, t_direct=1.0, note="", stages=None):
    C = T + crot + t_direct / 4
    rows.append(dict(name=name, kind=kind, Q=Q, toffoli=round(T, 2), c_rot=round(crot, 3),
                     t_direct=t_direct, C=round(C, 3), score=round(Q * C, 1),
                     ratio=round(2076774.23 / (Q * C), 2), note=note, stages=stages))


# ----------------------------------------------------------------------------- measured anchors
V30 = dict(NORM=83.78125, ROOT=70, CENTRE=18, DIV1=332.5, DIV2=241, HO=120, MAIN=397.375, END=126)
add("P0  V30 public record (m=7 CR)", "MEASURED", 36, sum(V30.values()), c_rot(33, 44650118), 5.5,
    "stage cuts from FORENSICS.md; margin from the public notebook", V30)
add("P1  our wave-11 certified chassis (m=7 CR)", "MEASURED", 36, 1501.5, 234.491390895, 2.0,
    "3-salt official mean 62,513.67")

# ----------------------------------------------------------------------------- projections
X2 = dict(NORM=83.8, ROOT_CENTRE=70.0, DIV1=246.0, DIV2=236.0, HO=195.0, MAIN=360.0, END=126.0)
X2c = dict(NORM=83.8, ROOT_CENTRE=70.0, DIV1=252.5, DIV2=240.5, HO=215.0, MAIN=368.0, END=126.0)

# structural Toffoli deltas of the new identities (optimistic, conservative)
RPS2 = dict(decode_encode=(18, 22), div2_row=(-13, -10), ho_narrower=(-4, 0), scratch_pressure=(10, 25))
CH = dict(head_delta=(25, 45), end_head_bits=(10, 30))


def tot(dct, i):
    return sum(v[i] for v in dct.values())


def charge(m, cfg, fallback):
    r = lp_charge(m, 3, cfg)
    return (r[0], f"{r[1]} rot, LP margin {r[2]:,} (e=3)") if r else (fallback, "LP pending - fallback value")


b6, nb6 = charge(6, "base", 228.448)
r6, nr6 = charge(6, "RPS-2", 232.0)
b7, nb7 = charge(7, "base", 228.0)
r7, nr7 = charge(7, "RPS-2", 232.0)
r71, nr71 = charge(7, "RPS-1", 230.0)

add("A   m=6 DD, Q=35 (prior dossier X2, V30-grade)", "PROJECTED", 35, sum(X2.values()), b6, 1.0, nb6, X2)
add("A'  m=6 DD, Q=35 (conservative stages)", "PROJECTED", 35, sum(X2c.values()), b6, 1.0, nb6, X2c)
add("B   A + RPS-2  ->  Q=33", "PROJECTED", 33, sum(X2.values()) + tot(RPS2, 0), r6, 1.0, nr6)
add("B'  A' + RPS-2 ->  Q=33 (conservative)", "PROJECTED", 33, sum(X2c.values()) + tot(RPS2, 1), r6, 1.0, nr6)
add("C   B + CH23   ->  Q=32 (needs END to fit)", "PROJECTED", 32,
    sum(X2.values()) + tot(RPS2, 0) + tot(CH, 0), r6, 1.0, nr6)
add("C'  B' + CH23  ->  Q=32 (conservative)", "PROJECTED", 32,
    sum(X2c.values()) + tot(RPS2, 1) + tot(CH, 1), r6, 1.0, nr6)
HO_NOTE = "needs a higher-order block of the +-3 class; with the chassis's present block RPS-2 has no margin"
add("D   V30 stage costs + RPS-2 -> Q=34", "PROJECTED", 34, sum(V30.values()) + tot(RPS2, 1), r7, 5.5,
    nr7 + "; " + HO_NOTE)
add("E   V30 stage costs + RPS-2 + CH22 -> Q=32", "PROJECTED", 32,
    sum(V30.values()) + tot(RPS2, 1) + tot(CH, 1), r7, 5.5, nr7 + "; " + HO_NOTE)
# RPS-1 on our chassis as it is: its own margin 71,998,893 minus the measured RPS-1 margin cost
RPS1_COST = 34_000_000        # 37.0M (e=0), 33.0M (e=2), 34.1M (e=3) in exp3
add("F1  our chassis as is + RPS-1 -> Q=35", "PROJECTED", 35, 1501.5 + 6, c_rot(33, 71_998_893 - RPS1_COST), 2.0,
    "33 rot, chassis margin 71,998,893 - 34M; no arithmetic change except the correction's lowest bit")
add("F2  our chassis + RPS-2 -> Q=34", "PROJECTED", 34, 1501.5 + tot(RPS2, 0), r7, 2.0, nr7 + "; " + HO_NOTE)
add("F2' our chassis + RPS-2 -> Q=34 (conservative)", "PROJECTED", 34, 1501.5 + tot(RPS2, 1), r7, 2.0, nr7 + "; " + HO_NOTE)
add("F3  our chassis + RPS-2 + CH22 -> Q=32", "PROJECTED", 32, 1501.5 + tot(RPS2, 0) + tot(CH, 0), r7, 2.0, nr7 + "; " + HO_NOTE)
add("F3' our chassis + RPS-2 + CH22 -> Q=32 (conservative)", "PROJECTED", 32, 1501.5 + tot(RPS2, 1) + tot(CH, 1), r7, 2.0, nr7 + "; " + HO_NOTE)
add("G   m=5 DD + exact product-form HO + RPS-2 -> Q=32", "PROJECTED", 32,
    83.8 + 54 + 222 + 215 + 373 + 315 + 126 + tot(RPS2, 1), r6, 1.0,
    "HO(m=5) = 173 fwd + ~200 rev by the multiplicative recurrence (section 3.6); no CH needed")
add("H   B + rescaled-root HO at 60% (sibling '2CR' claim, unverified here)", "PROJECTED", 33,
    sum(X2.values()) + tot(RPS2, 0) - 0.4 * 195, r6, 1.0, "stretch")
add("I   C + H  (every stretch item at once)", "PROJECTED", 32,
    sum(X2.values()) + tot(RPS2, 0) + tot(CH, 0) - 0.4 * 195, r6, 1.0, "stretch")

print(f"{'blueprint':58s} {'kind':9s} {'Q':>3s} {'Tof':>8s} {'C_rot':>8s} {'score':>9s} {'x':>6s}")
for r in rows:
    print(f"{r['name']:58s} {r['kind']:9s} {r['Q']:3d} {r['toffoli']:8.1f} {r['c_rot']:8.2f} {r['score']:9,.0f} {r['ratio']:6.2f}")

# what a 48,000 / 46,000 circuit needs
need = {}
for target in (52000, 50000, 48000, 46000):
    need[target] = {Q: round(target / Q - 230.0, 1) for Q in (36, 35, 34, 33, 32, 31, 30)}
print("\nToffoli budget for a target score (C_rot + T = 230):")
for t, dct in need.items():
    print(f"  {t}: " + "  ".join(f"Q={q}: {v:7.1f}" for q, v in dct.items()))

json.dump(dict(blueprints=rows, toffoli_budget_at_crot_230=need, lp=LP,
               deltas=dict(RPS2=RPS2, CH=CH)), open(HERE / "RESULTS.json", "w"), indent=1)
