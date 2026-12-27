# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for the wave-7 invsqrt work (own code). Uses manwithacat's qhdl_bitsim (Apache-2.0) as a library."""
import os
import sys

import numpy as np

QHDL = os.environ.get('QHDL_SCRIPTS', 'D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts')
sys.path.insert(0, QHDL)
import qhdl_bitsim as B  # noqa: E402

MAX_X = B.MAX_X
X = np.arange(1, MAX_X + 1, dtype=np.int64)


def norm_k():
    n = X.copy()
    k = np.zeros_like(X)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k = k + sh
    return n, k


N_NORM, K = norm_k()
K3 = K >= 8


def load(path):
    return B.load(path)


def vals(sim, w):
    return B.unpack_bits(sim.q[w], sim.n)


def pack(b):
    return B.pack_bits(np.asarray(b, bool))


def constancy(ops, nq, xq, outcome='zero', stop=None):
    """int8 array (n_ops+1, nq): state BEFORE op i: 0 const 0, 1 const 1, -1 varying (all legal x)."""
    sim = B.BitSim(ops, num_qubits=nq, x_qubits=xq, outcome=outcome)
    n = len(ops) if stop is None else stop
    out = np.full((n + 1, nq), -1, np.int8)
    cur = np.zeros(nq, np.int8)
    for w in range(nq):
        cur[w] = _cls(sim, w)
    out[0] = cur
    for i in range(n):
        o = ops[i]
        sim.run(i + 1)
        for w in set(o.q):
            cur[w] = _cls(sim, w)
        out[i + 1] = cur
    return out


def _cls(sim, w):
    v = sim.q[w]
    if not v.any():
        return 0
    if np.array_equal(v, sim.valid):
        return 1
    return -1
