# SPDX-License-Identifier: Apache-2.0
"""Which cheap functional of tree and h1' predicts the measured one-body error?

Forecast with finite travel: an angle can absorb errors only while its leverage sqrt(H) is above some
sqrt(cut). With n useful angles, the first n - 2926 locked angles are absorbed; later ones leave
the share 1 - (free useful angles) / 2926 of their rounding error.
"""
import guard
import femoco as f
import trees

import json

import numpy as np

I, J = np.tril_indices(76)
FAC = np.sqrt(2.0 - (I == J))


def unpack(v):
    m = np.zeros((76, 76))
    m[I, J] = m[J, I] = v / FAC
    return m


ham = np.load(guard.WORK / "hamiltonian.npz")
exact = ham["base"] + unpack(ham["M"] @ ham["dens"])
z = np.load(guard.ROOT / "runs" / "r15-cpu" / "submission.npz")
w, u = np.asarray(z["W"], float), np.asarray(z["U"], float)
y = np.concatenate([w[r].T @ (u[r][:, I] * u[r][:, J] * FAC) for r in range(len(w))])
r15 = ham["base"] - unpack((np.asarray(z["H2_I"], float) - w.sum(1)).ravel() @ y)
load = lambda n: trees.starter() if n == "starter" else z["tree_edges"] if n == "own" else np.load(guard.WORK / f"tree-{'pow-pooled' if n == 'default' else n}.npy")

data = [("exact", exact, load(r["tree"]), r["tree"], r["e1"]) for r in map(json.loads, open(guard.WORK / "tree_candidates.jsonl"))]
data += [("r15", r15, load(t), t, e) for t, e in (("starter", 12.70), ("own", 16.24), ("default", 22.0))]
spec = {}
for tag, h in (("exact", exact), ("r15", r15)):
    ev, vec = np.linalg.eigh(h)
    spec[tag] = (ev, vec)
    print(tag, "||h||_F", np.linalg.norm(h).round(4), "sum |e|", abs(ev).sum().round(3), "negative", int((ev < 0).sum()), "|e|<0.05:", int((abs(ev) < .05).sum()))
H = []
for tag, h, e, name, e1 in data:
    ev, vec = spec[tag]
    a = f.amplitudes(vec.T.copy(), e)
    H.append(np.sort((2 * ev[:, None] ** 2 * a**2).ravel())[::-1])
H = np.array(H)
e1 = np.array([d[4] for d in data])
step2 = (2 * np.pi / 128) ** 2 / 12


def forecast(h, cut):
    n = int((h > cut).sum())
    k = np.arange(5700)
    left = np.clip(1.0 - (n - 1 - k) / 2926.0, 0.0, 1.0)
    return 1e3 * np.sqrt(step2 * np.sum(h * left))


print("measured", e1)
for cut in (0, 1e-7, 1e-6, 3e-6, 1e-5, 2e-5, 3e-5, 5e-5, 1e-4, 2e-4, 5e-4):
    p = np.array([forecast(h, cut) for h in H])
    print(f"cut {cut:.0e}: corr {np.corrcoef(p, e1)[0, 1]:+.3f} exact only {np.corrcoef(p[:9], e1[:9])[0, 1]:+.3f}", p.round(2), "useful", (H > cut).sum(1)[[0, 1, 9, 10, 11]])
# Simple descriptions of the amplitude distributions
for q in (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500):
    v = np.sqrt(H[:, q]) * 1e3
    print(f"sqrt H at rank {q}: corr {np.corrcoef(v, e1)[0, 1]:+.3f}", v.round(2))
