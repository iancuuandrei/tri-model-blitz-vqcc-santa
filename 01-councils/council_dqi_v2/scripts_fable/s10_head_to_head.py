# SPDX-License-Identifier: Apache-2.0
"""Round 2, Question 4: Contender A (Q = 889) against Contender B (Q = 900/901), exact score arithmetic.

Every credit is quoted from the document named beside it; nothing here is a measured score.
Score = R0 * Q^2 * T with R0 = 1.191260464812 (zero observed failures in 102,400 shots).

Run:  python -I -B s10_head_to_head.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fable_common as fc

R0 = 1.191260464812
T47 = 326578.200456            # official 3-draw mean of #47 at Q = 889
PUBLIC_Q, PUBLIC_T = 900, 315395.8


def score(q, t):
    return R0 * q * q * t


def main():
    res = {}
    credits_a = [
        ("#49 Council-3 patches, Astra-audited (273 + 168 + 104 + 2 - 5)", 542.0),
        ("#53 converter leaf (35 forward + 28 return, charged)", 63.0),
        ("Astra R1 shortened Chien checks on inactive columns", 24.811),
        ("Astra R1 hybrid ripple22 repayment", 4.5),
    ]
    t_a = T47 - sum(c for _, c in credits_a)
    print("== Contender A, Q = 889")
    print(f"   #47 official mean                                              {T47:12.3f}   {score(889, T47) / 1e9:8.3f} B")
    run = T47
    for name, c in credits_a:
        run -= c
        print(f"   - {name:62s} {c:8.3f} -> {run:11.3f}   {score(889, run) / 1e9:8.3f} B")
    print(f"   Contender A projected: T = {t_a:,.3f}, score {score(889, t_a) / 1e9:.3f} B  (unbuilt)")
    print(f"   if Neon's node-7 credit (+59, measured as zero by Astra) were real: {score(889, t_a - 59) / 1e9:.3f} B")
    print(f"   if a 15-AND six-bit reciprocal existed (-772, no circuit known): {score(889, t_a - 772) / 1e9:.3f} B")
    res["A"] = dict(T=t_a, score=score(889, t_a))

    print("\n== gaps from Contender A at Q = 889")
    gaps = {}
    for target in (304.332e9, 300e9, 299e9, 290e9, 270e9):
        need = target / (R0 * 889 * 889)
        gaps[target] = t_a - need
        print(f"   below {target / 1e9:7.3f} B needs T < {need:11.1f}: {t_a - need:9.1f} more T")
    res["gaps"] = {f"{k / 1e9:g}B": v for k, v in gaps.items()}

    # ---- wide credits by the width each needs (COMPILER_ARCHITECTURE_DOSSIER.md section 1, BREAKTHROUGH_DOSSIER 2.3)
    wide = [
        (893, "retained-child phase, 6 sites x 15", 90.0),
        (894, "retained-child phase, 8 sites x 15", 120.0),
        (899, "GF12 deferred reciprocal, 40 sites x 7", 280.0),
        (900, "streamed quotient phase, 8 sites x 45", 360.0),
        (900, "hoist7 in extraction (#51)", 1244.0),
        (901, "GF24 deferred reciprocal, 58 sites x 14", 812.0),
        (901, "Hermite return cells, 8 x 106", 848.0),
        (901, "streamed quotient phase, 24 sites x 45", 1080.0),
        (901, "synthesis closings, 33 x 29", 957.0),
    ]
    print("\n== width ladder: wide credits available at each Q, plus 15 T per extra Chien parity lane")
    print("     Q    wide credits   Chien lanes   T          score        vs Contender A")
    ladder = []
    for q in (889, 893, 894, 895, 899, 900, 901):
        w = sum(c for need, _, c in wide if need <= q)
        if q == 895:
            w += 495.0            # six-bit norm copy kept across the closing (#53 section 4); superseded at 901
        elif 895 < q < 901:
            w += 495.0
        lanes = 15.0 * (q - 889)
        t = t_a - w - lanes
        ladder.append(dict(Q=q, wide=w, lanes=lanes, T=t, score=score(q, t)))
        print(f"    {q}   {w:9.0f}      {lanes:7.0f}     {t:10.1f}   {score(q, t) / 1e9:8.3f} B   "
              f"{(score(q, t) - score(889, t_a)) / 1e9:+7.3f} B")
    res["ladder"] = ladder
    for q in (900, 901):
        be = t_a * (1 - (889 / q) ** 2)
        got = next(r for r in ladder if r["Q"] == q)
        print(f"   break-even at Q = {q}: the extra wires must save {be:,.0f} T; they save "
              f"{got['wide'] + got['lanes']:,.0f}.")

    print("\n== the public reference and the S3 difference")
    print(f"   public reference: Q = {PUBLIC_Q}, T = {PUBLIC_T:,.1f} -> {score(PUBLIC_Q, PUBLIC_T) / 1e9:.3f} B")
    s3 = 4307.0
    rows = [
        ("A  (889, no S3 mechanism)", 889, t_a),
        ("A' (889, S3 mechanism also fits at 889)", 889, t_a - s3),
        ("B  (900, wide credits only)", 900, next(r for r in ladder if r["Q"] == 900)["T"]),
        ("B' (900, wide credits + S3 mechanism)", 900, next(r for r in ladder if r["Q"] == 900)["T"] - s3),
        ("B  (901, wide credits only)", 901, next(r for r in ladder if r["Q"] == 901)["T"]),
        ("B' (901, wide credits + S3 mechanism)", 901, next(r for r in ladder if r["Q"] == 901)["T"] - s3),
    ]
    out = []
    for name, q, t in rows:
        out.append(dict(name=name, Q=q, T=t, score=score(q, t)))
        print(f"   {name:42s} T = {t:10.1f}   {score(q, t) / 1e9:8.3f} B")
    res["matrix"] = out
    need900 = PUBLIC_T
    b900 = next(r for r in ladder if r["Q"] == 900)["T"]
    print(f"   to match the public reference at Q = 900 our stack is {b900 - need900:,.0f} T short;")
    print(f"   the S3 difference of {s3:,.0f} T covers about half of that.")
    print("   Q = 889 wins in every row that does not need the unknown S3 mechanism, and wins by more if the")
    print("   mechanism is width-independent.  Q = 900/901 is only better if that mechanism needs the extra wires.")
    fc.finish(res, "s10_head_to_head.json")


if __name__ == "__main__":
    main()
