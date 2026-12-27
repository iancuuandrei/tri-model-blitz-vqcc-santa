# SPDX-License-Identifier: Apache-2.0
"""GF(2) affine-rank analysis of simulated qubit states at snapshot ops.

For each snapshot: rows = shots, columns = qubits. Reports per snapshot: number of non-constant wires, constant-1
wires, and the affine rank of (a) the 840 register wires, (b) the non-register wires, (c) all wires. A rank deficit
means affine relations among the live bits over the sampled shots: candidates for CNOT-only (0-T) compression.
"""
import sys, numpy as np

def gf2_rank(M):
    """Rank of a 0/1 matrix (rows x cols) over GF(2) using packed uint64 rows."""
    M = np.ascontiguousarray(M.astype(np.uint8))
    rows, cols = M.shape
    packed = np.packbits(M, axis=1, bitorder='little')
    pad = (-packed.shape[1]) % 8
    if pad: packed = np.concatenate([packed, np.zeros((rows, pad), np.uint8)], axis=1)
    A = packed.view(np.uint64).copy()
    r = 0
    for c in range(cols):
        w, b = divmod(c, 64)
        col = (A[r:, w] >> np.uint64(b)) & np.uint64(1)
        nz = np.flatnonzero(col)
        if len(nz) == 0: continue
        p = r + nz[0]
        if p != r: A[[r, p]] = A[[p, r]]
        mask = ((A[:, w] >> np.uint64(b)) & np.uint64(1)).astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows: break
    return r

def load(path, nq, nsnap, nbatch, W=4):
    raw = np.fromfile(path, np.uint64)[ (12+7)//8 * 0 : ]
    data = np.fromfile(path, dtype=np.uint8)[12:].view(np.uint64)
    data = data.reshape(nbatch, nsnap, nq, W)
    out = []
    for s in range(nsnap):
        words = data[:, s]  # batch, nq, W
        bits = np.unpackbits(words.view(np.uint8).reshape(nbatch, nq, W * 8), axis=2, bitorder='little')  # batch,nq,256
        bits = bits.transpose(0, 2, 1).reshape(nbatch * 256, nq)
        out.append(bits)
    return out

if __name__ == '__main__':
    path, ops = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
    nq, nbatch = 889, int(sys.argv[3])
    snaps = load(path, nq, len(ops), nbatch)
    reg = np.arange(840)
    nonreg = np.arange(840, nq)
    for op, B in zip(ops, snaps):
        const0 = np.flatnonzero(B.sum(0) == 0); const1 = np.flatnonzero(B.sum(0) == B.shape[0])
        ones = np.ones((B.shape[0], 1), np.uint8)
        nonconst = np.setdiff1d(np.arange(nq), np.concatenate([const0, const1]))
        rr = gf2_rank(np.hstack([B[:, reg], ones])) - 1
        rn = gf2_rank(np.hstack([B[:, nonreg], ones])) - 1
        ra = gf2_rank(np.hstack([B, ones])) - 1
        nn_live = len(np.setdiff1d(nonreg, np.concatenate([const0, const1])))
        nr_live = len(np.setdiff1d(reg, np.concatenate([const0, const1])))
        print(f'op {op:9d}: reg nonconst {nr_live:3d} rank {rr:3d} | nonreg nonconst {nn_live:2d} rank {rn:2d} | all nonconst {len(nonconst):3d} rank {ra:3d} | const1 {list(const1)[:12]}')
