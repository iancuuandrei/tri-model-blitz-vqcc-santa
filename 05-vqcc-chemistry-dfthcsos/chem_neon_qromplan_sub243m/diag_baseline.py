import json
import sys
from pathlib import Path
import numpy as np

GUARDED = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50\guarded.npz")
VERIF_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIF_ROOT))

d = np.load(GUARDED)
print("Keys in guarded.npz:", list(d.keys()))
for k in d.keys():
    print(f"  {k}: shape={d[k].shape}, dtype={d[k].dtype}")

aw = d["angle_words"].astype(np.int64)
te = d["tree_edges"].astype(np.int64)
R, B, C = d["W"].shape
N = d["U"].shape[2]
print(f"\nShape: R={R}, B={B}, C={C}, N={N}, rows={len(aw)}, H={(len(aw)+15)//16}, pad_rows={((len(aw)+15)//16)*16 - len(aw)}")
print(f"angle_words min={aw.min()}, max={aw.max()}")

# Tree structure
children = {i: [] for i in range(N)}
for idx, (p, c) in enumerate(te):
    children[int(p)].append((idx, int(c)))
leaves = [i for i in range(N) if len(children[i]) == 0]
internal = [i for i in range(N) if len(children[i]) > 0]
print(f"Tree: root=0, internal={len(internal)}, leaves={len(leaves)}")
edge_is_leaf = [len(children[int(c)]) == 0 for p, c in te]
print(f"Leaf edges count: {sum(edge_is_leaf)}")

# Signed gauge check: for brot=7, bit6 == bit5 means word in [0..31] U [96..127] (signed [-32..31] mod 128)
bit5 = (aw >> 5) & 1
bit6 = (aw >> 6) & 1
off_signed = (bit5 != bit6).sum(axis=0)
print("\nPer-column off_signed count (bit6 != bit5):")
for k in range(15):
    cols = list(range(5*k, 5*k+5))
    offs = [int(off_signed[c]) for c in cols]
    lfs = [int(edge_is_leaf[c]) for c in cols]
    # active bits of delta[k]
    blk = aw[:, 5*k:5*k+5]
    if k == 0:
        dl = blk.copy()
    else:
        dl = blk ^ aw[:, 5*(k-1):5*(k-1)+5]
    # check bit6==bit5 in delta
    dl_b5 = (dl >> 5) & 1
    dl_b6 = (dl >> 6) & 1
    dl_off = [int((dl_b5[:, j] != dl_b6[:, j]).sum()) for j in range(5)]
    active_bits = sum(6 if dl_off[j] == 0 else 7 for j in range(5))
    # check constant or zero bits in delta
    const_bits = 0
    for j in range(5):
        for b in range(7):
            colb = (dl[:, j] >> b) & 1
            if colb.min() == colb.max():
                const_bits += 1
    # check coded (bit 0 affine in each 16-row block)
    H = (len(aw) + 15) // 16
    coded_cols = []
    for j in range(5):
        col0 = (aw[:, 5*k+j] & 1)
        is_coded = True
        for h in range(H):
            seg = col0[16*h : min(len(aw), 16*h+16)]
            if len(seg) < 16:
                continue
            # Mobius transform on 4 bits
            a = seg.copy()
            for bit in range(4):
                step = 1 << bit
                for m in range(0, 16, 2*step):
                    a[m+step:m+2*step] ^= a[m:m+step]
            # affine iff all weight>=2 monomials are 0
            for mask in range(16):
                if bin(mask).count("1") >= 2 and a[mask]:
                    is_coded = False
                    break
            if not is_coded:
                break
        if is_coded:
            coded_cols.append(j)
    print(f"  slot {k:2d}: leaf={lfs} off_signed={offs} delta_off={dl_off} active={active_bits:2d} const={const_bits:2d} coded={coded_cols}")
