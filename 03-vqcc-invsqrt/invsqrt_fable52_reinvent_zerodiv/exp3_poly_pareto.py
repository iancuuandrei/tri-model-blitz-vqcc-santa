"""Paradigm 1, step C: Q x T frontier of zero-division piecewise polynomials, all (deg, p)
that pass every input (widths from exp1), priced with the row model that the emitted
circuit of exp2 reproduces exactly (row = addend width + 1 ANDs, no gating ANDs).

Three prices per configuration:
  honest   : every product undone (round trip), coefficient registers and a 3-wire carry
             bank held, product accumulated in place of the accumulator
  no-undo  : products paid once (as if every carry could be kept for free)  -- impossible
  absurd   : no-undo AND zero wires for coefficients / carries (Q = 53)     -- impossible
"""
import json, math
import common

acc = json.load(open("exp1_poly_accuracy.json"))
emit = json.load(open("exp2_emit_poly.json"))
NORM, END = common.NORM_CREDIT, common.END_CREDIT


def rows(Wa, n, g=0):
    """ANDs of a tapered +/- row product: Wa-bit multiplicand, n multiplier bits."""
    return sum(min(Wa, max(Wa - i + g, 2)) + 1 for i in range(n))


def qrom(p):
    return 2 ** p - 2


def unload(p):
    h = p // 2
    return (2 ** h - 2) + (2 ** (p - h) - 2)       # two half decoders, as emitted


# calibration against the emitted p=8 circuit (H=11, 3 guard bits on the slope register)
assert rows(21, 14) == 217 and qrom(8) == 254 and unload(8) == 28
out = {}
print(f"{'config':16s} {'QROM':>5s} {'prod':>5s} {'T_hon':>7s} {'Q_hon':>5s} {'score_hon':>10s} "
      f"{'T_noundo':>8s} {'score_noundo@Qhon':>17s} {'score_absurd@53':>15s}")
for key, r in sorted(acc.items()):
    if r["status"] != "PASS":
        continue
    p, deg, D = r["p"], r["deg"], 22 - r["p"]
    W1g = r["W1"] + 3                      # 3 guard bits once the slope is itself a sum
    prod = rows(W1g, D)                    # outer product  slope x delta
    regs = W1g + 2
    merges = (r["Br"] + 5)                 # final subtraction into the accumulator
    if deg >= 2:
        prod += rows(r["W2"], r["h2"] + 1, g=3)   # Horner inner: A2 x delta_top
        regs += r["W2"]
        merges += W1g + 2
    if deg >= 3:
        prod += rows(r["W3"], r["h3"] + 1, g=3)
        regs += r["W3"]
        merges += r["W2"] + 2
    accw = r["Br"] + 6
    Q_h = 26 + accw + regs + 3
    # in-place accumulation costs a full-width row instead of a tapered one
    wide_factor = 1.0
    T_h = NORM + END + qrom(p) + unload(p) + 2 * (prod + merges)
    T_nu = NORM + END + qrom(p) + unload(p) + (prod + merges)
    crot = r["c_rot"]
    rec = dict(p=p, deg=deg, qrom=qrom(p), products_fwd=prod, merges_fwd=merges,
               T_honest=T_h, Q_honest=Q_h, score_honest=Q_h * (T_h + crot),
               T_no_undo=T_nu, score_no_undo=Q_h * (T_nu + crot),
               score_absurd_Q53=53 * (T_nu + crot), c_rot=crot, margin=r["margin"])
    out[key] = rec
    print(f"{key:16s} {qrom(p):5d} {prod:5d} {T_h:7.1f} {Q_h:5d} {rec['score_honest']:10.0f} "
          f"{T_nu:8.1f} {rec['score_no_undo']:17.0f} {rec['score_absurd_Q53']:15.0f}")
best = min(out.values(), key=lambda v: v["score_honest"])
bestabs = min(out.values(), key=lambda v: v["score_absurd_Q53"])
summary = dict(best_honest=best, best_absurd=bestabs,
               emitted_wide=dict(Q=emit["wide"]["Q"], T=emit["wide"]["T_total"], score=emit["wide"]["score"]),
               emitted_narrow=dict(Q=emit["narrow"]["Q"], T=emit["narrow"]["T_total"], score=emit["narrow"]["score"]),
               record=common.RECORD, v30=common.V30)
print("\nbest honest :", {k: round(v, 1) if isinstance(v, float) else v for k, v in best.items()})
print("best absurd :", round(bestabs["score_absurd_Q53"]), "(p,deg) =", bestabs["p"], bestabs["deg"])
json.dump(dict(configs=out, summary=summary), open("exp3_poly_pareto.json", "w"), indent=1)
