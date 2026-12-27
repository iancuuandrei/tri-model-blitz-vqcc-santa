"""Stage 1: spectral structure of G_target, Eckart-Young floors, diagonal/off-diagonal
block-Schur split, and the implied rank lower bounds on (R, B, C)."""
from nla_common import *  # noqa: F401,F403  (sets thread env before numpy)

lam, V = load_eig()
P = load_problem()
G = P["G"]
print("||G||_F =", np.linalg.norm(G), " asym =", np.abs(G - G.T).max())
neg = lam[lam < 0]
print(f"positive eigs {np.sum(lam > 0)}, negative part ||.||_F = {np.linalg.norm(neg)*1e3:.4f} mHa")

tot = float(np.sum(lam**2))
cum = np.cumsum(np.maximum(lam, 0.0) ** 2)
tail = np.sqrt(np.maximum(tot - cum, 0.0)) * 1e3  # error of best rank-L PSD approx, mHa
for thr in (20.0, 19.5, 19.0, 18.5, 15.0):
    L = int(np.argmax(tail <= thr)) + 1
    print(f"Eckart-Young: minimal rank for error <= {thr} mHa : L = {L}  (tail {tail[L-1]:.4f})")
for L in (280, 289, 290, 296, 300, 315, 320, 336, 340, 348, 400, 500, 600, 800, 1000):
    print(f"  rank {L:4d}: best possible error_2 = {tail[L-1]:9.4f} mHa")
min_rank_19 = int(np.argmax(tail <= 19.0)) + 1
min_rank_20 = int(np.argmax(tail <= 20.0)) + 1

# ---- block Schur split: diagonal pairs (p,p) vs off-diagonal pairs -------------------
J = G[np.ix_(DIAG_IDX, DIAG_IDX)]
E = G[np.ix_(DIAG_IDX, OFF_IDX)]
GOO = G[np.ix_(OFF_IDX, OFF_IDX)]
print(f"||J||_F={np.linalg.norm(J):.4f}  ||E||_F={np.linalg.norm(E):.4f}  ||G_OO||_F={np.linalg.norm(GOO):.4f}")
print("  fraction of ||G||^2 in J block:", np.linalg.norm(J) ** 2 / np.linalg.norm(G) ** 2)
oo_w, oo_V = np.linalg.eigh(GOO)
results = {"min_rank_err19": min_rank_19, "min_rank_err20": min_rank_20, "schur": {}}
for rcond in (1e-6, 1e-4, 1e-3, 1e-2):
    keep = oo_w > rcond * oo_w.max()
    Zi = (oo_V[:, keep] / oo_w[keep]) @ oo_V[:, keep].T
    SJ = J - E @ Zi @ E.T
    SJ = 0.5 * (SJ + SJ.T)
    sw, sv = np.linalg.eigh(SJ)
    sw_p = np.maximum(sw, 0.0)
    SJp = (sv * sw_p) @ sv.T
    G_off = G.copy()
    G_off[np.ix_(DIAG_IDX, DIAG_IDX)] -= SJp
    off_w = np.linalg.eigvalsh(G_off)[::-1]
    off_tot = np.sum(off_w**2)
    off_cum = np.cumsum(np.maximum(off_w, 0.0) ** 2)
    off_tail = np.sqrt(np.maximum(off_tot - off_cum, 0.0)) * 1e3
    srt = np.sort(sw_p)[::-1]
    s_tail = np.sqrt(np.maximum(np.sum(srt**2) - np.cumsum(srt**2), 0.0)) * 1e3
    r_s = lambda t: int(np.argmax(s_tail <= t)) + 1
    r_o = lambda t: int(np.argmax(off_tail <= t)) + 1
    print(
        f"rcond={rcond:g}: kept {keep.sum()} G_OO modes; ||S_J||={np.linalg.norm(SJp):.4f} "
        f"min eig(S_J)={sw.min():.2e}; rank(S_J) for tail<=5/10/15 mHa = {r_s(5)}/{r_s(10)}/{r_s(15)}; "
        f"rank(G_off) for tail<=10/15/19 = {r_o(10)}/{r_o(15)}/{r_o(19)}; neg(G_off)={np.linalg.norm(off_w[off_w<0])*1e3:.3f} mHa"
    )
    results["schur"][f"{rcond:g}"] = {
        "kept_GOO_modes": int(keep.sum()),
        "norm_SJ": float(np.linalg.norm(SJp)),
        "SJ_rank_tail5": r_s(5),
        "SJ_rank_tail10": r_s(10),
        "SJ_rank_tail15": r_s(15),
        "Goff_rank_tail10": r_o(10),
        "Goff_rank_tail15": r_o(15),
        "Goff_rank_tail19": r_o(19),
        "Goff_neg_mHa": float(np.linalg.norm(off_w[off_w < 0]) * 1e3),
    }
dump_json(WORK / "s01_structure.json", results)
print("saved s01_structure.json")
