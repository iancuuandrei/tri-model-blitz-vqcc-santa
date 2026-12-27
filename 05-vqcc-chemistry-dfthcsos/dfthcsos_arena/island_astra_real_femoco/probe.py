# SPDX-License-Identifier: Apache-2.0
import numpy as np
from model import get_reference, load_sample, projectors, decode, encode, summary, factors, P

t, h0, g0 = get_reference()
u, w, h, tree = load_sample()
a = projectors(u)
x = w.swapaxes(1, 2) @ a
ev, q = np.linalg.eigh(x @ x.swapaxes(1, 2))
print(
    "tail per C",
    " ".join(
        "%d:%.6g" % (i, np.linalg.norm(ev[:, : 60 - i]))
        for i in [20, 25, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50]
    ),
    flush=True,
)
print("r leverage", np.sort(np.linalg.norm(ev, axis=1))[:10])
print("cumulative norms", np.sort(np.linalg.norm(x, axis=(1, 2)))[:10])
print("lambda2", 0.25 * np.sum(np.square(np.sum(abs(w), axis=1) + abs(h))))
p0 = x.reshape(-1, len(P))
r0 = p0.T @ p0 - t
for b in (12, 11, 10):
    v = decode(encode(u, tree, b), tree, b).reshape(u.shape)
    x = factors(v, w)
    da = x - p0
    r = x.T @ x - t
    print("b", b, "eps", np.linalg.norm(r), "d2", np.linalg.norm(r - r0))
    sub = np.random.default_rng(42).standard_normal((len(P), 100))
    for i in range(3):
        sub = np.linalg.qr((r - r0) @ sub, mode="reduced")[0]
    sv = np.linalg.svd((r - r0) @ sub, compute_uv=False)
    print(
        "svs",
        sv[:12],
        "tail",
        [
            (i, np.sqrt(abs(np.sum((r - r0) ** 2) - np.sum(sv[:i] ** 2))))
            for i in (2, 4, 8, 16, 32, 64, 100)
        ],
        flush=True,
    )
    if b == 12:
        for c in (48, 44, 40, 36, 32):
            o = q[:, :, ::-1][:, :, :c]
            ww = w @ o
            hh = (h[:, None, :] @ o)[:, 0]
            summary(t, h0, g0, u, ww, hh, tree, b)
    print("rel h2 w", np.linalg.norm(h), np.linalg.norm(w), flush=True)
