# SPDX-License-Identifier: Apache-2.0
"""Zero-error score budget and evidence audit, DQI clean-sheet round (target < 290e9).

Pure standard library, one thread, deterministic, no RNG. It does not import or run the
verifier and reads no .kmb. Inputs are the public scoring rule (verifier docstring lines
13-22) and the archived #76 RESULTS.json (read only).

Usage:  python -B zero_error_budget.py [path-to-archived-RESULTS.json]
"""
import json
import math
import os
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction as F

getcontext().prec = 60
TARGET = D(290_000_000_000)
N = 102400
LOG2_DELTA = -128
LN2 = D(2).ln()
BRIEF = {840: "345010.805417", 852: "335360.632125", 860: "329150.384400", 864: "326109.750491",
         865: "325356.175351", 866: "324605.209242", 870: "321627.195538", 875: "317961.958272",
         877: "316513.386314", 879: "315074.690966", 882: "312934.970900", 889: "308026.263129"}
T76 = F(99921998959, 307200)          # archived official charged total / shots
CHAIR_EXPECTED_WEIGHT = 31.046737331746634   # council/chair/projective.json, cross-check only


def eps_plus(k, n, log2_delta=LOG2_DELTA):
    """One-sided Clopper-Pearson upper bound: the eps with P(X <= k | n, eps) = 2^log2_delta."""
    if k == 0:
        return 1 - (D(log2_delta) * LN2 / n).exp()
    delta = (D(log2_delta) * LN2).exp()

    def cdf(e):
        q = 1 - e
        term = q ** n
        tot = term
        for i in range(1, k + 1):
            term = term * (n - i + 1) / i * e / q
            tot += term
        return tot

    lo, hi = D(0), D(1)
    for _ in range(220):
        mid = (lo + hi) / 2
        if cdf(mid) > delta:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def R(eps):
    return LN2 / -(D("0.5") + 2 * eps.sqrt()).ln()


def tstar(q, r):
    return TARGET / (r * q * q)


def section(t):
    print("\n== " + t)


# ---------------------------------------------------------------- A. score budgets
section("A. zero-error budget (VERIFIED arithmetic on the public rule)")
R0 = R(eps_plus(0, N))
print("eps_plus(k=0,N=102400) = %.12e" % eps_plus(0, N))
print("R0 = %.19f   float match 1.1912604648115832: %s" % (R0, abs(float(R0) - 1.1912604648115832) < 2e-16))
t76 = D(T76.numerator) / D(T76.denominator)
print("#76 reproduced score = %.3f (archive 306231705417.759)" % (R0 * 889 * 889 * t76))
print("score per charged T at Q=889 = %.6f" % (R0 * 889 * 889))
print(" Q    T*(Q) exclusive      brief-diff   max int total/102400   saving vs #76   T*(Q-1)-T*(Q)")
for q in sorted(BRIEF):
    ts = tstar(q, R0)
    cmax = int((ts * N).to_integral_value(rounding="ROUND_CEILING")) - 1
    print("%4d  %.6f  %+.1e  %14d  %+14.4f  %10.3f" % (
        q, ts, D(BRIEF[q]) - ts, cmax, t76 - ts, tstar(q - 1, R0) - ts))
qmax = max(q for q in range(840, 1000) if R0 * q * q * t76 < TARGET)
print("largest Q that clears the target at the #76 mean T: %d" % qmax)
print("floor: Q >= 840 inputs, so any design with mean T >= %.3f is out at every width" % tstar(840, R0))
print("inverse table  T -> largest admissible Q:")
for t in (345000, 330000, 320000, 310000, 300000, 290000, 280000, 260000, 240000):
    print("   T=%d  Q<=%d" % (t, max(q for q in range(840, 1200) if R0 * q * q * t < TARGET)))

section("A2. price of failed shots (k>0 is outside the round's policy; shown to size the risk)")
Rk = {k: R(eps_plus(k, N)) for k in (0, 1, 2, 3, 25)}
for k in (1, 2, 3, 25):
    rel = Rk[k] / R0 - 1
    print("k=%2d  R=%.12f  +%.4f%%  = %.3f T at the #76 mean | margin needed under T*(889): %.1f T, under T*(865): %.1f T" % (
        k, Rk[k], rel * 100, rel * t76, tstar(889, R0) * (1 - R0 / Rk[k]), tstar(865, R0) * (1 - R0 / Rk[k])))
m3 = (2 * R0 + Rk[1]) / 3
print("one failure in one of three averaged draws: +%.4f%%, margin %.1f T at Q=889" % (
    (m3 / R0 - 1) * 100, tstar(889, R0) * (1 - R0 / m3)))
print("archive row F-DQI-11 (#55-Full, 2 official errors, 307.785e9): implied mean T under three readings")
for name, r in (("1 error in each of two draws", (R0 + 2 * Rk[1]) / 3),
                ("2 errors in one draw", (2 * R0 + Rk[2]) / 3),
                ("pooled single run 2/307200", R(eps_plus(2, 307200)))):
    print("   %-30s T = %.2f   (expected about 325943.07-24.64 = 325918.43)" % (name, D(307785000000) / (r * 889 * 889)))

section("A3. the multiplier depends on the shot count")
for n in (51200, 102400, 204800, 307200, 512000, 1024000):
    r = R(eps_plus(0, n))
    print("N=%7d  R0=%.9f  T*(889)=%.2f  T*(865)=%.2f" % (n, r, tstar(889, r), tstar(865, r)))

# ---------------------------------------------------------------- B. weight law
section("B. sampler weight law w_k^2 (m=4095, q=4096, r=2016, l=35)")
L = 35
a = [D(k) * 64 / (D(2016) * D(2080)).sqrt() for k in range(L + 1)]
b = [D(0)] + [(D(k) * (4096 - k)).sqrt() for k in range(1, L + 1)]


def count_below(x):
    c, d = 0, None
    for i in range(L + 1):
        d = a[i] - x - (b[i] * b[i] / d if i else 0)
        if d < 0:
            c += 1
    return c


lo, hi = D(0), D(2000)
for _ in range(220):
    mid = (lo + hi) / 2
    if count_below(mid) == L + 1:
        hi = mid
    else:
        lo = mid
lam = (lo + hi) / 2
v = [D(1), (lam - a[0]) / b[1]]
for k in range(1, L):
    v.append(((lam - a[k]) * v[k] - b[k] * v[k - 1]) / b[k + 1])
resid = abs(b[L] * v[L - 1] + (a[L] - lam) * v[L]) / abs(v[L])
s = sum(x * x for x in v)
p = [x * x / s for x in v]
ew = sum(k * p[k] for k in range(L + 1))
print("lambda_max = %.12f  last-row residual = %.1e  all components positive: %s" % (lam, resid, all(x > 0 for x in v)))
print("expected weight = %.15f  (chair file: %.15f, diff %.1e)" % (ew, CHAIR_EXPECTED_WEIGHT, abs(float(ew) - CHAIR_EXPECTED_WEIGHT)))
for cut in (18, 20, 22, 24, 26):
    pc = sum(p[:cut + 1])
    print("P(k<=%d) = %.3e   expected shots in 102400: %.3e   in 512000: %.3e   P(seen at least once in 102400) = %.3e" % (
        cut, pc, pc * N, pc * 512000, 1 - (1 - pc) ** N))
print("lowest weight w0 a design may leave unproved, by tolerated chance of meeting k<w0 in three draws:")
for tol in (0.05, 0.01, 0.001):
    w0 = max(w for w in range(L + 2) if 1 - (1 - sum(p[:w])) ** 307200 <= tol)
    print("   tolerance %.3f -> every k >= %d must be exact (P(k<%d) = %.2e)" % (tol, w0, w0, sum(p[:w0])))
print(" k   p_k        E[count|102400]")
for k in range(19, L + 1):
    print("%2d  %.4e  %10.2f" % (k, p[k], p[k] * N))

# ---------------------------------------------------------------- C. rare events
section("C. chance that a rare exceptional set is never drawn")
plist = (("2^-12", F(1, 4096)), ("1e-4", F(1, 10**4)), ("3e-5", F(3, 10**5)), ("1e-5", F(1, 10**5)),
         ("2/307200 (#55-Full)", F(2, 307200)), ("1/512000 (#55-Clean,#63)", F(1, 512000)),
         ("1e-6", F(1, 10**6)), ("2^-24", F(1, 2**24)))
print("%-26s %12s %12s %12s %14s" % ("per-shot p", "miss@102400", "miss@307200", "miss@512000", "n for 95% hit"))
for name, pr in plist:
    pf = float(pr)
    print("%-26s %12.4e %12.4e %12.4e %14d" % (
        name, math.exp(102400 * math.log1p(-pf)), math.exp(307200 * math.log1p(-pf)),
        math.exp(512000 * math.log1p(-pf)), math.ceil(math.log(0.05) / math.log1p(-pf))))
ub = -math.expm1(math.log(0.05) / 512000)
print("0/512000: one-sided 95%% upper bound p <= %.4e ; 99%%: %.4e" % (ub, -math.expm1(math.log(0.01) / 512000)))
print("   at that 95%% bound, P(>=1 failure in a fresh 102400) = %.3f, in a fresh 307200 = %.3f" % (
    1 - 0.05 ** (102400 / 512000), 1 - 0.05 ** (307200 / 512000)))
print("   uniform-prior predictive P(>=1 failure): next 102400 = %.3f, next 307200 = %.3f" % (
    102400 / (512000 + 102400 + 1), 307200 / (512000 + 307200 + 1)))
print("   likelihood ratio of p=0 against p=1/512000 given 0/512000 = %.3f" % math.exp(-512000 * math.log1p(-1 / 512000)))
for conf in (0.95, 0.99):
    for n in (102400, 307200):
        pm = -math.expm1(math.log(conf) / n)
        print("P(no failure in %d) >= %.2f needs p <= %.3e = 2^%.2f = %.2f events of the 2^-24 class" % (
            n, conf, pm, math.log2(pm), pm * 2**24))

# ---------------------------------------------------------------- D. archive
section("D. archived #76 stage table: noise floor and accounting identities")
default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                       "dqi_astra76_grandfusion_q889", "RESULTS.json")
path = sys.argv[1] if len(sys.argv) > 1 else default
with open(path, "r", encoding="utf-8") as fh:
    J = json.load(fh)
off, nat = J["official"], J["native"]
draws = nat["draws"]
assert all(abs(d["charged_total"] / 102400 - d["toffoli_count"]) < 1e-9 for d in draws)
ts = [d["charged_total"] / 102400 for d in draws]
mean = sum(ts) / len(ts)
sd = math.sqrt(sum((x - mean) ** 2 for x in ts) / (len(ts) - 1))
print("five native draws: mean T = %.6f, sd of a draw mean = %.4f T, implied per-shot sd about %.1f T" % (mean, sd, sd * math.sqrt(102400)))
print("official draws equal native draws 1-3 exactly: %s" % all(
    o["charged_total"] == n_["charged_total"] and o["salt"] == n_["salt"] for o, n_ in zip(off["draws"], draws)))
print("unique random shots = %d (official %d is a subset); historical %d are selected fixtures, not random draws" % (
    nat["verified_shots"], off["verified_shots"], J["historical"]["verified_shots"]))
sm = off["stage_means"]
stages = [k for k in sm if k != "total"]
print("stage sum - verifier total = %.3e ; static T - charged mean = %.6f (%.3f%% of static)" % (
    sum(sm[k] for k in stages) - off["mean_T"], J["static_T"] - off["mean_T"], 100 * (J["static_T"] - off["mean_T"]) / J["static_T"]))
sv = J["baseline_comparisons"]["63"]["stage_savings"]
print("%-18s %14s %14s %12s %12s" % ("dynamic stage", "draws 1-3", "draws 4-5", "4-5 minus 1-3", "#63->#76"))
for k in ("chien", "converter_return", "synthesis_return", "terminal_return", "extract_return"):
    cd = (5 * nat["stage_means"][k] - 3 * sm[k]) / 2
    print("%-18s %14.6f %14.6f %+12.6f %+12.6f" % (k, sm[k], cd, cd - sm[k], sv[k]))
se = sd * math.sqrt(2 / 3)
print("unpaired three-draw difference of totals: standard error about %.3f T (total saving quoted 492.4815)" % se)
fwd = sm["extract"] + sm["terminal"] + sm["synthesis"] + sm["converter"]
ret = sm["extract_return"] + sm["terminal_return"] + sm["synthesis_return"] + sm["converter_return"]
print("forward %.6f, return %.6f, return premium %.6f, chien residual %.6f" % (fwd, ret, ret - fwd, sm["chien"]))
need = float(t76 - tstar(889, R0))
print("saving needed at Q=889: %.4f = %.2f%% of total = %.1f%% of the return premium = %.1f%% of the chien residual" % (
    need, 100 * need / off["mean_T"], 100 * need / (ret - fwd), 100 * need / sm["chien"]))
