# Analysis only: GF(2) structure of the external public table's XOR deltas (to learn what a compiler-friendly table looks like).
import numpy as np
p = np.load(r"../chem_astra_8_127_50/public.npz")
w = p["angle_words"].astype(np.int64)  # 1219 x 75
A = w.shape[0]
a = np.arange(A); lo = a & 15; hi = a >> 4
def purity(bits):
    # is bits(a) = f(lo) ^ g(hi)?  test: rank of matrix M[hi, lo] mod 2 after removing row/col effects
    M = np.full((hi.max()+1, 16), -1)
    M[hi, lo] = bits
    # pure iff for all h,h' and l,l' with all 4 defined: M[h,l]^M[h,l']^M[h',l]^M[h',l'] = 0
    # compute via: choose reference row h0 full, ref col; check consistency on defined entries
    full_rows = [h for h in range(M.shape[0]) if (M[h] >= 0).all()]
    h0 = full_rows[0]
    viol = 0; tot = 0
    for h in range(M.shape[0]):
        d = M[h] >= 0
        if not d.any(): continue
        l0 = np.argmax(d)
        pred = M[h0] ^ M[h0, l0] ^ M[h, l0]
        viol += int((pred[d] != M[h][d]).sum()); tot += int(d.sum())
    return viol
def gf2rank(rows):
    rows = [int(''.join(map(str, r)), 2) for r in rows]
    rank = 0
    basis = []
    for r in rows:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r); rank += 1
    return rank
batches = np.zeros((A, 15, 5), np.int64)
wp = np.concatenate([w, np.zeros((A, 0), np.int64)], 1)
for k in range(15): batches[:, k, :] = w[:, 5*k:5*k+5]
deltas = batches.copy()
deltas[:, 1:] = batches[:, 1:] ^ batches[:, :-1]
for bit in range(7):
    line = []
    for k in range(15):
        bits = (deltas[:, k, :] >> bit) & 1
        nz = sum(int(bits[:, j].any()) for j in range(5))
        pv = [purity(bits[:, j]) for j in range(5)]
        line.append(f"{nz}:{sum(1 for x in pv if x == 0)}")
    print("bit", bit, "nonzero:pure per loader", " ".join(line))
# LSB equalities: LSB(w_j) == LSB(w_{j-5})?
eq = [(int(((w[:, j] ^ w[:, j-5]) & 1).sum())) for j in range(5, 75)]
print("LSB(w_j)^LSB(w_j-5) ones count per j>=5:", eq)
