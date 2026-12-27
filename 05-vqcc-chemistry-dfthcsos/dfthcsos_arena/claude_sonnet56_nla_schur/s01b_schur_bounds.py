"""Rigorous lower bounds for architectures with a dedicated canonical 1-hot (diagonal) group.

If one group uses the atoms e_0..e_75 it can only touch the diagonal-pair block of G
(vec(e_p e_p^T) spans exactly that block). Every column of the approximation that belongs
to an off-diagonal pair therefore comes from the remaining groups alone, whose total rank
is at most (R-1)*C. Hence
    error_2 >= sqrt( sum_{k > (R-1)C} sigma_k( G[:, offdiag] )^2 ).
"""
from nla_common import *  # noqa: F401,F403

P = load_problem()
G = P["G"]
s = np.linalg.svd(G[:, OFF_IDX], compute_uv=False)
tail = np.sqrt(np.maximum(np.sum(s**2) - np.cumsum(s**2), 0.0)) * 1e3
rows = []
for R, B, C in [(5, 76, 68), (4, 76, 90), (6, 76, 58), (5, 76, 80), (3, 76, 150)]:
    k = (R - 1) * min(C, B)
    lb = float(tail[k - 1])
    rows.append({"shape": [R, B, C], "rank_of_other_groups": k, "lower_bound_mHa": lb})
    print(f"(R,B,C)=({R},{B},{C}) with 1-hot group: error_2 >= {lb:.3f} mHa   (other groups rank <= {k})")
for k in (200, 250, 270, 272, 280, 290, 300):
    print(f"  sigma-tail of G[:,off] at rank {k}: {tail[k-1]:.3f} mHa")
need = int(np.argmax(tail <= 20.0)) + 1
print("minimal (R-1)*min(B,C) for error_2 <= 20 mHa:", need)
dump_json(WORK / "s01b_schur_bounds.json", {"bounds": rows, "min_other_rank_for_20mHa": need})
