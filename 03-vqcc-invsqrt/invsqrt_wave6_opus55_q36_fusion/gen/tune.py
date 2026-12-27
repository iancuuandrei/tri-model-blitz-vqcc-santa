# SPDX-License-Identifier: Apache-2.0
"""Search orientations in the 26-slot ring using the known binary phase chart."""

from angles import *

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
print("free", f, flush=True)
B = [a + b for a, b in zip(d["angles"], f["delta"])]
z = (1 << 61) - sum(B)
print("gap", z, flush=True)
# A complement mask implements c = D - sum_{i complemented} weight_i.
options = []
for i in range(2048):
    base = (1 << 61) if i else 0
    mask = [int((i >> j) & 1) == 0 if i else False for j in range(33)]
    bias = base - sum(q for j, q in enumerate(B) if mask[j])
    options.append((abs(bias - f["delta"][-1]), i, bias, mask))
direct = [
    (
        abs(-sum(x for j, x in enumerate(B) if i >> j & 1) - f["delta"][-1]),
        -i,
        -sum(x for j, x in enumerate(B) if i >> j & 1),
        [bool(i >> j & 1) for j in range(33)],
    )
    for i in range(1, 10)
]
for gap, i, bias, mask in sorted(options + direct)[:5]:
    if not i:
        continue
    print("candidate", gap, i, bias, flush=True)
    b0 = ((1 << 61) if i > 0 else 0) - sum(q for j, q in enumerate(d["angles"]) if mask[j])
    a = A[:33].copy()
    for j in range(33):
        if mask[j]:
            a[j] -= 1
    fp, _ = fit(a, e + b0, tol, seed=ix, stop_if_infeasible=True)
    print(fp, flush=True)
    if fp.get("margin", -1) > 0:
        fp.update(
            codes=d["codes"],
            charge=charge(33, fp["margin"]),
            angles=[x + y for x, y in zip(d["angles"], fp["delta"])],
            delta=[x + y for x, y in zip(d["delta"], fp["delta"])],
            mask=mask,
            add_t=i > 0,
            bias=b0 - sum(q for j, q in enumerate(fp["delta"]) if mask[j]),
            complement=False,
            free=f,
        )
        (ROOT / "analysis" / f"oriented{i}.json").write_text(json.dumps(fp, indent=2) + "\n")
        if fp["margin"] >= f["margin"] - 100:
            break
