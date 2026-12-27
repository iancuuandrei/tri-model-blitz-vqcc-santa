# SPDX-License-Identifier: Apache-2.0
"""Exact sign gauge of Givens-tree angle words, and what it does to loader ranks.

Per row, every choice of radius signs s in GF(2)^75 (plus a global sign) gives an
encoding of +-u. For edge k=(p,q): a_k = s_k ^ s_first(q) negates sin, b_k = s_k ^ s_next(p,k)
negates cos, so the word maps to w, -w, 64-w or w+64 (mod 128) for (a,b)=(0,0),(1,0),(0,1),(1,1).
"""
import sys, json
import numpy as np
sys.path.insert(0, 'eg')
from ranks import ranks
d = np.load('../chem_astra_fullxor_sub3200/guarded.npz')
W = d['angle_words'].astype(np.int64); E = d['tree_edges']; A, K = W.shape
step = np.pi / 64
def decode(w):
    u = np.zeros((len(w), 76)); u[:, 0] = 1
    c, s = np.cos(w * step), np.sin(w * step)
    for k, (p, q) in enumerate(E):
        up = u[:, p].copy(); u[:, q] = up * s[:, k]; u[:, p] = up * c[:, k]
    return u
first = np.full(K, -1); nxt = np.full(K, -1)
for k, (p, q) in enumerate(E):
    f = [j for j in range(k + 1, K) if E[j][0] == q]
    first[k] = f[0] if f else -1
    n = [j for j in range(k + 1, K) if E[j][0] == p]
    nxt[k] = n[0] if n else -1
def apply(w, s, sigma=None):
    """w (A,75), s (A,75) in {0,1}; sigma (A,) global sign bit."""
    if sigma is None: sigma = np.zeros(len(w), np.int64)
    sf = np.where(first >= 0, s[:, np.maximum(first, 0)], sigma[:, None])
    sn = np.where(nxt >= 0, s[:, np.maximum(nxt, 0)], sigma[:, None])
    a = s ^ sf; b = s ^ sn
    out = np.where((a == 0) & (b == 0), w, 0)
    out = np.where((a == 1) & (b == 0), (-w) % 128, out)
    out = np.where((a == 0) & (b == 1), (64 - w) % 128, out)
    out = np.where((a == 1) & (b == 1), (w + 64) % 128, out)
    return out
def solve_s_for_alpha(alpha):
    """s with s_k ^ s_first(k) = alpha_k (unitriangular: solve from the last edge)."""
    s = np.zeros_like(alpha)
    for k in range(K - 1, -1, -1):
        s[:, k] = alpha[:, k] ^ (s[:, first[k]] if first[k] >= 0 else 0)
    return s
u0 = decode(W)
def check(w2):
    u = decode(w2)
    return float(np.max(np.minimum(np.abs(u - u0).max(1), np.abs(u + u0).max(1))))
rep = {}
r = ranks(W); rep['original'] = dict(ranks=r, sum=sum(r))
b6 = (W >> 6) & 1; b5 = (W >> 5) & 1
rep['original_b65_ones_per_position'] = sorted(set(int(x) for x in ((b6 ^ b5).sum(0))))
# canonical: bit 6 = 0 everywhere it can be cleared (alpha = bit6 on generic words)
s = solve_s_for_alpha(b6); w2 = apply(W, s)
rep['canonical_bit6_zero'] = dict(ranks=ranks(w2), sum=sum(ranks(w2)), max_vector_change=check(w2),
                                  words_changed=int((w2 != W).sum()))
# bit6 = bit5 everywhere (needs b-flips: choose s from beta = b6^b5)
def solve_s_for_beta(beta):
    s = np.zeros_like(beta)
    for k in range(K - 1, -1, -1):
        s[:, k] = beta[:, k] ^ (s[:, nxt[k]] if nxt[k] >= 0 else 0)
    return s
s = solve_s_for_beta(b6 ^ b5); w3 = apply(W, s)
rep['bit6_equals_bit5'] = dict(ranks=ranks(w3), sum=sum(ranks(w3)), max_vector_change=check(w3),
                              words_changed=int((w3 != W).sum()))
rng = np.random.default_rng(2026)
sums = []
for t in range(8):
    s = rng.integers(0, 2, size=W.shape); w4 = apply(W, s)
    assert check(w4) < 1e-12
    sums.append(sum(ranks(w4)))
rep['random_gauges'] = dict(trials=8, sums=sums)
# per-row gauge restricted to one residue class: flip beta on all 15 positions of class j for random rows
s0 = solve_s_for_beta(np.zeros_like(W))
print(json.dumps(rep, indent=1))
json.dump(rep, open('runs/gauge_evidence.json', 'w'), indent=1)
