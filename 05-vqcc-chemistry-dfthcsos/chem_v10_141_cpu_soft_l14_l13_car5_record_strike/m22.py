# SPDX-License-Identifier: Apache-2.0
# Adaptation of #140 coset DP. One parity bit on each of the two strongest lanes.
import chem_feasibility_140 as f
from chem_feasibility_140 import np,LUT2,_joint_lane_64_costs,_dp_xor_group,QUADS_L12
LUT1=f._build_lane_lut(np.ones((1,6),'u1'),np.eye(6,dtype='u1')[:5])
def project22(
    q: np.ndarray,
    w: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    batches: list[int],
    m_target: int,
    L_target: int,
    allow_perm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Apples-to-apples Exact Joint (B_{k-1}, B_k) Coset DP for L in {15, 14, 13, 12} & m=22!"""
    assert m_target == 22 and L_target in (15, 14, 13, 12)
    n = len(q)
    r, b, c = w.shape
    H = (n + 15) // 16
    n_full = n // 16
    blocks = [slice(0, 76)] + [slice(76 + i * b, 76 + (i + 1) * b) for i in range(r)]

    # Compute exact 64-cost tables for every lane of every target batch
    batch_lane_data = []
    for k_b in batches:
        lane_w = [float(h[:, 5 * k_b + l].sum() + h[:, 5 * (k_b - 1) + l].sum()) for l in range(5)]
        heaviest = int(np.argmax(lane_w))
        kl_list = [1 if l in np.argsort(lane_w)[-2:] else 2 for l in range(5)]
        lanes = []
        for l in range(5):
            ci, pi = 5 * k_b + l, 5 * (k_b - 1) + l
            cost_d, bwp, bwc = _joint_lane_64_costs(q[:, pi], g[:, pi], h[:, pi], q[:, ci], g[:, ci], h[:, ci])
            kl = kl_list[l]
            _, _, inv_lut = LUT2 if kl == 2 else LUT1
            # Reshape cost_d into (n, 2^kl, 2^(6-kl))
            c_sf = cost_d[:, inv_lut]  # (n, S_syn, S_free)
            lanes.append((pi, ci, kl, inv_lut, c_sf, bwp, bwc))
        batch_lane_data.append(lanes)

    # Optimize bank syndrome h_syn[bank] + within-block row permutation (using L=15 relaxed lane cost = min_f c_sf)
    ix = np.arange(n)
    n_iter = 3 if allow_perm else 1
    syn_choices = []
    for _ in range(n_iter):
        syn_choices = []
        pr_list, T_list = [], []
        for lanes in batch_lane_data:
            for _, _, kl, _, c_sf, _, _ in lanes:
                min_s = c_sf.min(axis=2)  # (n, S_syn)
                S_syn = 1 << kl
                part = np.zeros((H, S_syn), dtype=np.float64)
                for l_row in range(16):
                    rows = ix[l_row::16]
                    part[: len(rows)] += min_s[rows]
                hs = part.argmin(axis=1)
                y = np.repeat(hs, 16)[:n]
                syn_choices.append(hs)
                pr_list.append(min_s)
                T_list.append(y)
        ix, _ = f._permute_within_blocks(pr_list, T_list, blocks, allow_perm, n)

    # Apply exact row permutation ix and run exact L_target DP per bank on every lane!
    q_out = q[ix].copy()
    w_out = w.reshape(-1, c)[ix[76:] - 76].reshape(w.shape)
    flat_idx = 0
    for lanes in batch_lane_data:
        for pi, ci, kl, inv_lut, c_sf, bwp, bwc in lanes:
            hs = syn_choices[flat_idx]
            flat_idx += 1
            c_sf_p = c_sf[ix]
            bwp_p = bwp[ix]
            bwc_p = bwc[ix]
            # For each bank h_i, pick free cosets f[row] in 0..S_free-1 subject to L_target parity!
            chosen_d = np.empty(n, dtype=np.int32)
            for h_i in range(H):
                s_h = int(hs[h_i])
                lo = 16 * h_i
                hi = min(n, lo + 16)
                blk_c = c_sf_p[lo:hi, s_h, :]  # (len, S_free)
                if L_target == 15:
                    f_ix = blk_c.argmin(axis=1)
                elif L_target == 14:
                    f_ix = blk_c.argmin(axis=1) if h_i >= n_full else _dp_xor_group(blk_c, goal=0)
                elif L_target == 13:
                    if h_i >= n_full:
                        f_ix = blk_c.argmin(axis=1)
                    else:
                        f_ix = np.empty(16, dtype=np.int32)
                        f_ix[0::2] = _dp_xor_group(blk_c[0::2], goal=0)
                        f_ix[1::2] = _dp_xor_group(blk_c[1::2], goal=0)
                elif L_target == 12:
                    f_ix = blk_c.argmin(axis=1)
                    for q_rows in QUADS_L12:
                        if int(q_rows.max()) < len(blk_c):
                            f_ix[q_rows] = _dp_xor_group(blk_c[q_rows], goal=0)
                chosen_d[lo:hi] = inv_lut[s_h, f_ix]
            ar = np.arange(n)
            q_out[:, pi] = bwp_p[ar, chosen_d]
            q_out[:, ci] = bwc_p[ar, chosen_d]
    return q_out, w_out



