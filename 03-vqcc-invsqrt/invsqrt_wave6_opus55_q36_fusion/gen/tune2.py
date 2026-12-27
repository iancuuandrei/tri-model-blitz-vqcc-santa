# SPDX-License-Identifier: Apache-2.0
"""Orientation search with general complement masks.

tune.py tries masks built from an 11-bit index (rotations 11..32 always complemented). Here the mask
is any subset of the 33 rotations: a meet-in-the-middle subset sum finds the complement sets whose
fixed bias lies closest to the free fit's bias, with and without the extra T gate, and each candidate
is re-fitted exactly on every x. The best passing candidate is written to analysis/oriented_best.json.
"""

import os
import bisect

os.environ.setdefault("T", r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools")
from angles import *

MOD = 1 << 64
source = ROOT / "analysis/angles_0132n.json"
d = json.loads(source.read_text())
k, q, P, target, tol = load()
P[:255] ^= np.array(d["codes"])[k[:255] - 7]
u = 2 * P + correction()[(P >> 7) + 2048]
y, _ = main(q, u)
w = y << k
v = w | (w >> 26)
A = np.empty((34, len(P)), np.int8)
for i in range(33):
    A[i] = (v >> i) & 1
A[33] = 1
e = (((w + ((w >> 26) & ~127)).astype(np.uint64) << 28) - target).view(np.int64)
for j, dd in enumerate(d["delta"]):
    e += np.int64(dd) * A[j]
f, ix = fit(A, e, tol)
print("free", f["margin"], flush=True)
B = [a + b for a, b in zip(d["angles"], f["delta"])]
want = f["delta"][-1]


def sums(idx):
    out = [(0, 0)]
    for j in idx:
        out = out + [(s + B[j], m | (1 << j)) for s, m in out]
    return out


lo = sums(range(0, 17))
hi = sums(range(17, 33))
cands = []
for base in (0, 1 << 61):
    # bias = base - sum_mask B ; want bias ~ want (as signed 64-bit) -> sum_mask ~ base - want
    goal = base - want
    los = sorted(lo)
    keys = [s for s, _ in los]
    for sh, mh in hi:
        r = goal - sh
        p = bisect.bisect_left(keys, r)
        for t in (p - 1, p):
            if 0 <= t < len(los):
                s, m = los[t]
                tot = s + sh
                gap = abs(goal - tot)
                cands.append((gap, base, m | mh))
cands.sort()
seen = set()
best = None
tried = 0
for gap, base, m in cands:
    if (base, m) in seen or m == 0:
        continue
    seen.add((base, m))
    tried += 1
    if tried > int(os.environ.get("TUNE_TRIES", "24")):
        break
    mask = [bool((m >> j) & 1) for j in range(33)]
    b0 = base - sum(qq for j, qq in enumerate(d["angles"]) if mask[j])
    a = A[:33].copy()
    for j in range(33):
        if mask[j]:
            a[j] -= 1
    fp, _ = fit(a, e + b0, tol, seed=ix, stop_if_infeasible=True)
    print("candidate", tried, "gap", gap, "add_t", bool(base), "margin", fp.get("margin"), flush=True)
    if fp.get("margin", -1) > 0 and (best is None or fp["margin"] > best[0]["margin"]):
        fp.update(
            codes=d["codes"],
            charge=charge(33, fp["margin"]),
            angles=[x + y for x, y in zip(d["angles"], fp["delta"])],
            delta=[x + y for x, y in zip(d["delta"], fp["delta"])],
            mask=mask,
            add_t=bool(base),
            bias=b0 - sum(qq for j, qq in enumerate(fp["delta"]) if mask[j]),
            complement=False,
            free=f,
        )
        best = (fp, m)
        (ROOT / "analysis" / "oriented_best.json").write_text(json.dumps(fp, indent=2) + "\n")
        if fp["margin"] >= f["margin"] - 100:
            break
print("best", best[0]["margin"] if best else None, flush=True)
