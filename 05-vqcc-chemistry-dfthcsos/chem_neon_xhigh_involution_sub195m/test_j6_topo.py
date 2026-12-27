import math
import numpy as np

GUARDED = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
d = np.load(GUARDED)
aw = d["angle_words"].astype(np.int64)
edges = d["tree_edges"].astype(np.int64)
A, E = aw.shape  # 1219, 75

# Exact DAG dependencies between edges
last_on_v = {0: -1}
deps = [set() for _ in range(E)]
for e, (p, c) in enumerate(edges):
    p, c = int(p), int(c)
    if last_on_v[p] != -1:
        deps[e].add(last_on_v[p])
    last_on_v[p] = e
    last_on_v[c] = e

# Check block-level dependencies between the 15 original 5-col blocks B_0..B_14
print("=== Block-level DAG among original 15 J=5 blocks B_0..B_14 ===")
for b in range(15):
    b_deps = set()
    for e in range(5*b, 5*b+5):
        for p in deps[e]:
            if p // 5 != b:
                b_deps.add(p // 5)
    print(f"  B_{b:2d} (cols {5*b:2d}..{5*b+4:2d}): depends on blocks {sorted(b_deps)}")

# Check earliest/latest batch for each edge!
# Try packing J=6 (K=13):
# Idea: keep chains B1->B2->B3->B4, B7->B8->B9->B10, B11->B12->B13->B14 intact in slots 0..4!
# And fold B0 (5 cols) + B5->B6 (10 cols, 5 pairs of bit-0!) into Batch 0 and slot 5!
# Wait: check dependencies of B5 and B6 vs B7..B14!
anc = [set() for _ in range(E)]
for e in range(E):
    for p in deps[e]:
        anc[e].add(p)
        anc[e] |= anc[p]
desc = [set() for _ in range(E)]
for e in range(E):
    for a_ in anc[e]:
        desc[a_].add(e)

print("\n=== Check if B5/B6 cols can sit in slot 5 of batches 0..12 ===")
for e in range(25, 35):
    a_blk = sorted(set(x // 5 for x in anc[e]))
    d_blk = sorted(set(x // 5 for x in desc[e]))
    print(f"  col {e:2d} (B_{e//5}): anc_blocks={a_blk}, desc_blocks={d_blk}")

# Helper to evaluate any topological order at J=6
def gf2_rank(M):
    A_m = M.astype(np.uint8).copy()
    r, c = A_m.shape
    piv = 0
    for j in range(c):
        idx = np.where(A_m[piv:, j])[0]
        if len(idx) == 0: continue
        i = piv + idx[0]
        if i != piv: A_m[[piv, i]] = A_m[[i, piv]]
        rows = np.where(A_m[:, j])[0]; rows = rows[rows != piv]
        A_m[rows] ^= A_m[piv]; piv += 1
    return piv

def mixed_part(bits_2d):
    G = bits_2d[:1216].reshape(76, 16, -1)
    M = G ^ G[:, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :]
    return M[1:, 1:, :].reshape(-1, bits_2d.shape[1]).astype(np.uint8)

def check_order(order, J):
    assert len(order) == E and len(set(order)) == E
    pos = {e: i for i, e in enumerate(order)}
    viols = [(p, e) for e in range(E) for p in deps[e] if pos[p] >= pos[e]]
    if viols:
        return None, None, viols
    K = math.ceil(E / J)
    pad = np.zeros((A, K * J), dtype=np.int64)
    pad[:, :E] = aw[:, order]
    ranks = []
    invs = []
    for k in range(K):
        B = np.stack([(pad[:, k*J+j] >> b) & 1 for j in range(J) for b in range(7)], axis=1).astype(np.uint8)
        D = B if k == 0 else (B ^ B_prev)
        B_prev = B
        ranks.append(gf2_rank(mixed_part(D)))
        if k > 0:
            invs.append(7 * J - gf2_rank(D))
    return ranks, invs, []

# Build J=6 schedule:
# Batch 0: B_0 (cols 0..4) + col 25 (B5[0])
# Batch 1: B_1 (cols 5..9) + col 30 (B6[0])  <-- bit-0 chain 25->30 preserved in slot 5!
# Batch 2: B_2 (cols 10..14) + col 26 (B5[1])
# Batch 3: B_3 (cols 15..19) + col 31 (B6[1]) <-- 26->31 preserved!
# Batch 4: B_4 (cols 20..24) + col 27 (B5[2])
# Batch 5: B_7 (cols 35..39) + col 32 (B6[2]) <-- 27->32 preserved!
# Batch 6: B_8 (cols 40..44) + col 28 (B5[3])
# Batch 7: B_9 (cols 45..49) + col 33 (B6[3]) <-- 28->33 preserved!
# Batch 8: B_10 (cols 50..54) + col 29 (B5[4])
# Batch 9: B_11 (cols 55..59) + col 34 (B6[4]) <-- 29->34 preserved!
# Wait: then Batches 10, 11, 12 only have 5 cols each (15 cols total -> fits in 2.5 batches?!)
# Wait: 13 batches * 6 = 78 slots! Only Batch 12 can have the 3 zero-padding slots!
# Let's check: 12 full batches of 6 = 72 cols + 3 cols in Batch 12!
# So slot 5 MUST be filled in Batches 0..11 (12 cols)!
# Wait: we have B_5 (5 cols), B_6 (5 cols), and 2 cols of B_14 (or 3 cols of B_14 go to Batch 12)!
# Let's test placing the 5 chains (25->30, 26->31, 27->32, 28->33, 29->34) in slot 5 of Batches 0..9,
# and checking exact DAG feasibility!
slot5_cand = [25, 30, 26, 31, 27, 32, 28, 33, 29, 34]
# Try ordering the 10 B5/B6 pairs respecting anc_blocks!
# Check which pairs (25+j, 30+j) have ancestors in B1..B4!
for j in range(5):
    e1, e2 = 25 + j, 30 + j
    print(f"  pair ({e1}, {e2}): anc({e1})={sorted(anc[e1])}, desc({e1})={sorted(desc[e1])}, anc({e2})={sorted(anc[e2])}, desc({e2})={sorted(desc[e2])}")

# Build an automated valid J=6 schedule keeping B1..B4, B7..B10, B11..B13 intact in slots 0..4!
# Wait: slots 0..4 of Batches 0..11 = 12 blocks: B0, B1, B2, B3, B4, B7, B8, B9, B10, B11, B12, B13!
# That uses 60 cols! Remaining 15 cols = B5 (5) + B6 (5) + B14 (5)!
# Put 12 of those 15 cols into slot 5 of Batches 0..11, and the last 3 cols (from B14!) into Batch 12!
# Wait: B14 has bit-0 chains from B13 (cols 65..69 -> 70..74)! So putting 3 cols of B14 in Batch 12
# aligned with their B13 partners in Batch 11 preserves 3 of those 5 bit-0 chains!
# Let's test topological legality of putting pairs (25+j, 30+j) in slot 5!
main_blocks = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13] # 12 batches of 5 cols in slots 0..4
# For each pair (25+j, 30+j), compute earliest batch index where 25+j is valid, and latest batch index where 30+j is valid!
blk_to_batch = {b: idx for idx, b in enumerate(main_blocks)}
print("\n=== Window of valid batch indices for B5/B6 pairs when main_blocks = B0..B4, B7..B13 ===")
for j in range(5):
    e1, e2 = 25 + j, 30 + j
    e1_min = max([blk_to_batch[a // 5] + 1 for a in anc[e1] if a // 5 in blk_to_batch] + [0])
    e1_max = min([blk_to_batch[x // 5] - 1 for x in desc[e1] if x // 5 in blk_to_batch] + [11])
    e2_min = max([blk_to_batch[a // 5] + 1 for a in anc[e2] if a // 5 in blk_to_batch] + [0])
    e2_max = min([blk_to_batch[x // 5] - 1 for x in desc[e2] if x // 5 in blk_to_batch] + [11])
    print(f"  pair ({e1},{e2}): e1 in [{e1_min}, {e1_max}], e2 in [{e2_min}, {e2_max}]")
