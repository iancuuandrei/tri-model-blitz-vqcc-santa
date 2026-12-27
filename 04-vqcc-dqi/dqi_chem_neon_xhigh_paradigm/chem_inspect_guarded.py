"""Inspect guarded.npz: angle_words, tree_edges, mixed ranks, dead cells, and exact commuting edge permutations."""
import json
import sys
from pathlib import Path
import numpy as np

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_dualsubspace_sub3250\guarded.npz")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors


def gf2_rank(mat: np.ndarray) -> int:
    """Exact rank over GF(2) of binary matrix (m, n)."""
    A = (mat.copy().astype(np.uint8) & 1)
    m, n = A.shape
    r = 0
    for c in range(n):
        piv = -1
        for i in range(r, m):
            if A[i, c]:
                piv = i
                break
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        mask = A[:, c] == 1
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == m:
            break
    return r


def batch_mixed_ranks(words: np.ndarray, brot: int = 7, J: int = 5):
    """Compute mixed output rank of f_k(a) = B_k(a) ^ B_{k-1}(a) for each k=0..K-1.

    Using standard 4+7 split: low = a & 15 (0..15), high = a >> 4 (0..75 complete banks: 76*16=1216, partial bank 76 has 3 rows).
    Remove pure high (row l=0) and pure low (col h=0) -> 15 x 75 mixed matrix per output bit (35 bits total).
    Compute rank of the 35 flattened mixed matrices (each length 15*75=1125) over GF(2).
    """
    A, M = words.shape
    K = (M + J - 1) // J
    # Complete banks for 4+7: h in 0..75 (1216 rows)
    n_banks = A // 16  # 76
    ranks = []
    bit_nonzero = []
    for k in range(K):
        cur = words[:, k * J:(k + 1) * J]
        if k == 0:
            delta = cur.copy()
        else:
            prev = words[:, (k - 1) * J:k * J]
            delta = cur ^ prev
        # Extract 35 bits
        bits = np.zeros((A, J * brot), dtype=np.uint8)
        for j in range(J):
            for b in range(brot):
                bits[:, j * brot + b] = (delta[:, j] >> b) & 1
        # Complete banks: shape (n_banks, 16, 35)
        B = bits[:n_banks * 16].reshape(n_banks, 16, J * brot)
        # Mixed part: B[h, l] ^ B[h, 0] ^ B[0, l] ^ B[0, 0] for h=1..n_banks-1, l=1..15
        mixed = B[1:, 1:, :] ^ B[1:, :1, :] ^ B[:1, 1:, :] ^ B[:1, :1, :]
        # Flatten to (35, (n_banks-1)*15)
        mat = mixed.transpose(2, 0, 1).reshape(J * brot, -1)
        r = gf2_rank(mat)
        # Also count per-word bit rank
        nz = int((mat.any(axis=1)).sum())
        ranks.append(r)
        bit_nonzero.append(nz)
    return ranks, bit_nonzero


def main():
    d = np.load(GUARDED, allow_pickle=False)
    print("Keys in guarded.npz:", list(d.keys()))
    for k in d.keys():
        arr = d[k]
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}")

    edges = d["tree_edges"]
    print("\nFirst 20 tree_edges:", edges[:20].tolist())
    # Check depth / structure of tree
    depth = {0: 0}
    children = {i: [] for i in range(76)}
    for idx, (p, c) in enumerate(edges):
        depth[int(c)] = depth[int(p)] + 1
        children[int(p)].append((int(c), idx))
    print("Max tree depth:", max(depth.values()))
    from collections import Counter
    print("Depth histogram:", dict(sorted(Counter(depth.values()).items())))
    print("Out-degree histogram:", dict(sorted(Counter(len(v) for v in children.values()).items())))

    # Check if angle_words is directly in guarded.npz or needs extraction
    if "angle_words" in d:
        words = d["angle_words"].astype(np.int64)
        print("angle_words min/max:", words.min(), words.max())
        ranks, nz = batch_mixed_ranks(words)
        print(f"Original order mixed ranks (sum={sum(ranks)}): {ranks}")
        print(f"Nonzero mixed bits per batch: {nz}")
        # Check bit-by-bit patterns across the 75 columns!
        print("\nPer-column bit-6 vs bit-5 equality and zero counts:")
        eq56 = []
        zeros = []
        for col in range(75):
            b5 = (words[:, col] >> 5) & 1
            b6 = (words[:, col] >> 6) & 1
            eq56.append(int(np.all(b5 == b6)))
            zeros.append(int(np.sum(words[:, col] == 0)))
        print("Columns where bit6 == bit5 everywhere:", sum(eq56), "/ 75")
        print("Which cols have bit6 != bit5:", [i for i, v in enumerate(eq56) if not v])
        # Check bit6 == bit5 ^ 1 or constant bit6!
        for b in range(7):
            const_cols = [col for col in range(75) if len(np.unique((words[:, col] >> b) & 1)) == 1]
            print(f"Bit {b} constant in cols ({len(const_cols)}): {const_cols[:20]}")
        # Check exact GF(2) relations among the 7*75 = 525 columns of angle_words (RAW, BEFORE XOR!)
        raw_bits = np.zeros((words.shape[0], 75 * 7), dtype=np.uint8)
        for col in range(75):
            for b in range(7):
                raw_bits[:, col * 7 + b] = (words[:, col] >> b) & 1
        # Mixed part of raw_bits!
        n_banks = words.shape[0] // 16
        Br = raw_bits[:n_banks * 16].reshape(n_banks, 16, 75 * 7)
        Mr = Br[1:, 1:, :] ^ Br[1:, :1, :] ^ Br[:1, 1:, :] ^ Br[:1, :1, :]
        Mflat = Mr.transpose(2, 0, 1).reshape(75 * 7, -1)
        # Check rank of EACH individual column's 7 bits!
        col_ranks = [gf2_rank(Mflat[c * 7:(c + 1) * 7]) for c in range(75)]
        print(f"\nPer-column raw mixed rank (sum={sum(col_ranks)}):", col_ranks)
        # Check pairwise rank(col_i, col_j) < rank(col_i) + rank(col_j)!!
        print("\nChecking ALL 75*74/2 = 2,775 pairs of columns for GF(2) mixed-rank sharing!")
        shared_pairs = []
        for i in range(75):
            Mi = Mflat[i * 7:(i + 1) * 7]
            ri = col_ranks[i]
            for j in range(i + 1, 75):
                Mj = Mflat[j * 7:(j + 1) * 7]
                rij = gf2_rank(np.vstack([Mi, Mj]))
                sav = ri + col_ranks[j] - rij
                if sav > 0:
                    shared_pairs.append((i, j, ri, col_ranks[j], rij, sav))
        print(f"Total column pairs with shared mixed rank: {len(shared_pairs)}")
        for p in shared_pairs[:30]:
            print("  pair:", p)

        # Also check rank of ALL 525 bits simultaneously!
        global_r = gf2_rank(Mflat)
        print(f"\nGLOBAL mixed rank of all 75*7=525 bit-columns simultaneously: {global_r} (vs sum of col ranks={sum(col_ranks)})")

        # Check consecutive batch-slot correlations: rank(col_{k-1, j} ^ col_{k, j})!
        print("\nChecking ALL 75*74/2 pairs for rank(col_i ^ col_j) < 7 (i.e. XOR-cancellation!):")
        xor_saves = []
        for i in range(75):
            Mi = Mflat[i * 7:(i + 1) * 7]
            for j in range(i + 1, 75):
                Mj = Mflat[j * 7:(j + 1) * 7]
                rx = gf2_rank(Mi ^ Mj)
                if rx < max(col_ranks[i], col_ranks[j]):
                    xor_saves.append((i, j, col_ranks[i], col_ranks[j], rx))
        print(f"Pairs where rank(col_i ^ col_j) < max(r_i, r_j): {len(xor_saves)}")
        for x in xor_saves[:40]:
            print("  xor_save:", x)

        # Check EXACT Hamming weight / bit-level similarity of Mflat rows!
        # Even better: check if ANY column pair shares identical bits (up to pure h/l)!
        # Group identical rows in Mflat!
        row_bytes = [Mflat[r].tobytes() for r in range(525)]
        from collections import defaultdict
        groups = defaultdict(list)
        for idx, rb in enumerate(row_bytes):
            groups[rb].append((idx // 7, idx % 7))
        dup_groups = [v for v in groups.values() if len(v) > 1]
        print(f"\nExact duplicate mixed bit-functions across (col, bit): {len(dup_groups)} groups")
        for g in dup_groups[:25]:
            print("  dup:", g)
    else:
        print("No angle_words key! Available keys:", list(d.keys()))


if __name__ == "__main__":
    main()
