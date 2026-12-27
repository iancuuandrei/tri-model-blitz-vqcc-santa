# SPDX-License-Identifier: Apache-2.0
"""Optimize commuting-DAG tree_edges + legal (one-body, rho, b) row permutation to:
  1. Maximize full all-5-dead 8-row banks across all 15 batches (saving -1 high CCX each!).
  2. Maximize Theorem 9 Dead-Cell Nullspace Expansion (banks with >= 5 dead cells -> huge d_phi!).
  3. Test ACTUAL paired-plane W on Target A J=5 M=8 and J=6 M=8 with Theorem 9!
"""
from __future__ import annotations
import ctypes, math, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

DLL = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\involution59.dll")
lib = ctypes.CDLL(str(DLL))
lib.solve_pairs_64.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int),
]
lib.solve_pairs_64.restype = ctypes.c_int


def exact_deadmask(words: np.ndarray, edges: np.ndarray, brot: int = 7) -> np.ndarray:
    denom = float(1 << (brot - 1))
    u_base = reconstruct_u_vectors(words.astype(np.float64) / denom, edges)
    A, m = words.shape
    dead = np.zeros((A, m), dtype=bool)
    for k in range(m):
        w2 = words.copy()
        w2[:, k] = (w2[:, k] + 1) & ((1 << brot) - 1)
        u2 = reconstruct_u_vectors(w2.astype(np.float64) / denom, edges)
        dead[:, k] = np.max(np.abs(u2 - u_base), axis=1) < 1e-13
    return dead


def optimize_commuting_topo(edges: np.ndarray, dead: np.ndarray, J: int = 5) -> list[int]:
    """Greedy commuting-DAG topological ordering maximizing batch all-J-dead rows!"""
    m = len(edges)
    inc = defaultdict(list)
    for idx, (p, c) in enumerate(edges):
        inc[int(p)].append(idx); inc[int(c)].append(idx)
    deps = defaultdict(set); rdeps = defaultdict(set)
    for v, lst in inc.items():
        for a_i, b_i in zip(lst, lst[1:]):
            deps[b_i].add(a_i); rdeps[a_i].add(b_i)

    # Beam / greedy construction batch by batch: when building a J-angle batch, pick next available edge
    # maximizing overlap of dead rows with the current batch!
    best_order = None
    best_score = -1
    rng = np.random.default_rng(42)

    for trial in range(40):
        indeg = {i: len(deps[i]) for i in range(m)}
        avail = {i for i in range(m) if indeg[i] == 0}
        order = []
        while avail:
            pos_in_batch = len(order) % J
            if pos_in_batch == 0:
                # Start new batch: prefer edge with high dead count (or small noise for diversity)
                cand_list = sorted(avail)
                if trial == 0:
                    pick = max(cand_list, key=lambda i: (int(dead[:, i].sum()), -i))
                elif trial == 1:
                    pick = min(cand_list, key=lambda i: (int(dead[:, i].sum()), i))
                else:
                    # Pick edge that maximizes sum of pairwise overlaps with other available/child edges
                    scores = [int(dead[:, i].sum()) + float(rng.uniform(0, 60)) for i in cand_list]
                    pick = cand_list[int(np.argmax(scores))]
                cur_and = dead[:, pick].copy()
            else:
                cand_list = sorted(avail)
                pick = max(cand_list, key=lambda i: (int(np.sum(cur_and & dead[:, i])), int(dead[:, i].sum()), -i))
                cur_and = cur_and & dead[:, pick]
            order.append(pick)
            avail.remove(pick)
            for nxt in rdeps[pick]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    avail.add(nxt)
        # Score = total all-J-dead rows across all batches
        d_ord = dead[:, order]
        sc = sum(int(np.all(d_ord[:, k*J : min(m, (k+1)*J)], axis=1).sum()) for k in range(math.ceil(m / J)))
        if sc > best_score:
            best_score = sc
            best_order = order
    return best_order


def optimize_row_perm_targetA(dead_ord: np.ndarray, R: int = 11, B: int = 127, J: int = 5) -> np.ndarray:
    """Optimize (rho_order, within-block row order) to pack dead rows face-to-face across block boundaries
    into complete 8-row high banks!
    """
    A, m = dead_ord.shape
    K = math.ceil(m / J)
    # Compute per-row batch-all-dead bitmask (15-bit int)
    b_dead = np.zeros((A, K), dtype=np.uint8)
    for k in range(K):
        b_dead[:, k] = np.all(dead_ord[:, k*J : min(m, (k+1)*J)], axis=1)
    row_score = b_dead.sum(axis=1)  # how many batches this row is all-J-dead in

    # Notice: rho blocks with many heavy rows should be placed ADJACENT with heavy rows at the boundary!
    # Block ranges: block 0 = [0:76], rho r = [76 + r*B : 76 + (r+1)*B].
    # First choose rho permutation: pair heavy rho blocks back-to-back!
    rho_heavy = []
    for r in range(R):
        s = 76 + r * B
        rho_heavy.append((int((row_score[s:s+B] > 0).sum()), int(row_score[s:s+B].sum()), r))
    rho_heavy.sort(reverse=True)
    # Arrange rho_order so heaviest blocks sit together: e.g. [r0, r1, r2, r3, ...]
    rho_order = [r for _, _, r in rho_heavy]

    # Build row permutation:
    # For each pair of consecutive blocks, put dead rows of block 2i at END and dead rows of block 2i+1 at START,
    # OR even better: put dead rows at END of block 0 (one-body, 76 rows -> 76%8=4, so 4 rows at end align with 4 at start of rho_0!),
    # then rho_0 puts ALL dead rows at START (merging with one-body's end -> continuous dead zone!),
    # wait: if a block has 38 dead rows and 89 live rows, putting dead at START leaves live at END; then next block puts live at START and dead at END,
    # then the block AFTER puts dead at START (merging two blocks' dead zones into 1 continuous zone!!)!
    # Alternating [LIVE | DEAD] and [DEAD | LIVE] merges EVERY PAIR of blocks' dead zones across their shared boundary!!
    # Let's check both parities of alternation + optimal rho pairing!
    def build_perm(r_ord, flip_start=False):
        blocks = [("ob", list(range(0, 76)))] + [(f"r{r}", list(range(76 + r * B, 76 + (r + 1) * B))) for r in r_ord]
        perm = []
        for bi, (_, idxs) in enumerate(blocks):
            # Sort idxs by (has_any_bdead, primary signature)
            # Inside the dead cluster, keep rows with IDENTICAL batch-dead signatures adjacent!
            def sig(r):
                # Group by most common batch-dead mask
                bs = tuple(int(b_dead[r, k]) for k in range(K))
                return (int(row_score[r] > 0), -int(row_score[r]), bs)
            dead_idxs = [r for r in idxs if row_score[r] > 0]
            live_idxs = [r for r in idxs if row_score[r] == 0]
            # Sort dead_idxs by (number of dead batches desc, signature) so multi-batch dead rows cluster together!
            dead_idxs.sort(key=lambda r: (tuple(-int(b_dead[r, k]) for k in range(K)), -int(dead_ord[r].sum())))
            # Put dead at END for even bi (if not flip) and START for odd bi (so bi=0 end merges with bi=1 start!)
            put_end = ((bi % 2) == (0 if not flip_start else 1))
            if put_end:
                # Reverse dead_idxs so highest-weight dead rows sit right at the boundary!
                perm.extend(live_idxs + dead_idxs[::-1])
            else:
                perm.extend(dead_idxs + live_idxs)
        return np.array(perm, dtype=np.int64), r_ord

    best_banks = -1
    best_p = None
    best_ro = None
    rng = np.random.default_rng(123)
    # Try sorted + 500 random rho orders (pairing heavy blocks!)
    cand_orders = [rho_order]
    for _ in range(500):
        ro = rho_order.copy()
        rng.shuffle(ro)
        cand_orders.append(ro)
    for ro in cand_orders:
        for fl in (False, True):
            p, _ = build_perm(ro, fl)
            bd = b_dead[p[:1472]].reshape(184, 8, K)
            full_b = int(np.all(bd, axis=1).sum())
            if full_b > best_banks:
                best_banks = full_b
                best_p = p
                best_ro = (ro, fl)
    return best_p, best_ro, best_banks


def gf2_nullspace(M: np.ndarray) -> np.ndarray:
    R, C = M.shape
    piv = {}
    for r in range(R):
        v = 0
        for c in np.flatnonzero(M[r]): v |= 1 << int(c)
        while v:
            b = (v & -v).bit_length() - 1
            if b in piv: v ^= piv[b]
            else: piv[b] = v; break
    pb = sorted(piv.keys())
    for b in reversed(pb):
        for b2 in pb:
            if b2 < b and ((piv[b2] >> b) & 1): piv[b2] ^= piv[b]
    free = [c for c in range(C) if c not in piv]
    ns = np.zeros((len(free), C), dtype=np.uint8)
    for idx, fb in enumerate(free):
        ns[idx, fb] = 1
        for k, pv in piv.items():
            if (pv >> fb) & 1: ns[idx, k] = 1
    return ns


def test_theorem9_on_batch(aw_p, dead_p, k, J=5):
    """Test Theorem 9 (Dead-Cell Nullspace Expansion) on batch k!"""
    A = aw_p.shape[0]
    sl = slice(k * J, (k + 1) * J)
    prev = np.zeros((A, J), dtype=np.int64) if k == 0 else aw_p[:, (k - 1) * J : k * J]
    cur = aw_p[:, sl].copy()
    d_blk = dead_p[:, sl]  # (A, J) bool
    D_k = prev ^ cur
    m = 6 * J
    D_act = np.stack([(D_k[:1472, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    G = D_act.reshape(184, 8, m)
    Mix = (G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]  # (183, 7, m)

    # Count dead angles per high bank h in 1..183 (considering rows l=1..7, or l=0..7)
    d_banks = d_blk[:1472].reshape(184, 8, J)
    full_all5 = [h for h in range(1, 184) if np.all(d_banks[h])]
    # Banks with >= 5 dead cells in l=1..7 (>= 30 free bits in Mix[h]!)
    # Note: each dead cell (h, l, j) for l>=1 independently flips the 6 bits Mix[h-1, l-1, 6*j : 6*j+6]!
    free_bits_per_h = [int(d_banks[h, 1:, :].sum()) * 6 for h in range(1, 184)]
    flex_banks = [h for h in range(1, 184) if free_bits_per_h[h - 1] >= 26]
    rigid_banks = [h for h in range(1, 184) if free_bits_per_h[h - 1] < 26]

    # Build nullspace of Mix restricted to ONLY `rigid_banks`!
    M_rigid = Mix[[h - 1 for h in rigid_banks]].reshape(len(rigid_banks), 7 * m)
    phi0 = gf2_nullspace(M_rigid)
    d_phi = phi0.shape[0]
    phi_7 = np.zeros((d_phi, 7), dtype=np.uint64)
    wts = np.uint64(1) << np.arange(m, dtype=np.uint64)
    for l in range(7):
        phi_7[:, l] = (phi0[:, l * m : (l + 1) * m].astype(np.uint64) @ wts).astype(np.uint64)
    phi_c = np.ascontiguousarray(phi_7, dtype=np.uint64)
    out_s = np.zeros(256, dtype=np.uint64)
    out_y = np.zeros(256, dtype=np.uint32)
    out_z = np.zeros(256, dtype=np.uint32)
    npv = ctypes.c_int(0)
    best_dt = -1; best_W = -1
    for dt in [26, 24, 22, 20, 18]:
        if dt > d_phi: continue
        ok = lib.solve_pairs_64(
            7, m, d_phi, dt, phi_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            777 + 131 * k + 1000 * dt, 16, 8,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_y.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(npv),
        )
        if ok:
            best_dt = dt; best_W = int(npv.value); break
    return len(full_all5), len(flex_banks), d_phi, best_dt, best_W


def main():
    z = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz", allow_pickle=False)
    aw = np.asarray(z["angle_words"], dtype=np.int64)
    edges = np.asarray(z["tree_edges"], dtype=np.int64)
    dead = exact_deadmask(aw, edges)

    topo = optimize_commuting_topo(edges, dead, J=5)
    u_orig = reconstruct_u_vectors(aw.astype(np.float64) / 64.0, edges)
    u_topo = reconstruct_u_vectors(aw[:, topo].astype(np.float64) / 64.0, edges[topo])
    assert np.max(np.abs(u_topo - u_orig)) < 1e-15

    dead_ord = dead[:, topo]
    perm, ro_info, tot_banks = optimize_row_perm_targetA(dead_ord, R=11, B=127, J=5)
    aw_p = aw[perm][:, topo]
    dead_p = dead[perm][:, topo]

    print(f"Optimized commuting-DAG topo + legal row perm: TOTAL full all-5-dead banks = {tot_banks} (rho_order={ro_info[0]}, flip={ro_info[1]})")
    tot_W = 0
    tot_full = 0
    for k in range(15):
        n_full, n_flex, d_phi, dt, W = test_theorem9_on_batch(aw_p, dead_p, k, J=5)
        tot_W += W; tot_full += n_full
        print(f"  Batch {k:2d}: full_dead_banks={n_full:2d} | flex_banks(>=26 free bits)={n_flex:2d} | d_phi_rigid={d_phi:3d} -> hit d={dt:2d} W={W:2d}", flush=True)
    print(f"TOTAL across 15 batches: full_dead_banks={tot_full}, sum_W={tot_W} (vs 1440 in #59 -> -{1440-tot_W} writes!)")


if __name__ == "__main__":
    main()
