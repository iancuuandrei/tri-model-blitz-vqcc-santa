# SPDX-License-Identifier: Apache-2.0
"""Test 1a & 1b: Exact 7-Bit Discrete Affine (A*h) and Per-Bank (C_h) XOR Modulation
via the Klein-4 Zero-Carry Circle-Isometry Subgroup {0, 64, 63, 127} <= (GF(2)^7, XOR).

THEOREM (Klein-4 Zero-Carry Exact-XOR Isometry):
  For every 7-bit integer w in {0..127} and every mask m in K4 = {0, 64, 63, 127}:
    w ^ 0   ==  w             (mod 128)  =>  theta' = +theta
    w ^ 64  == (w + 64)       (mod 128)  =>  theta' = +theta + pi
    w ^ 63  == (63 - w)       (mod 128)  =>  theta' = -theta + 63*pi/64
    w ^ 127 == (127 - w)      (mod 128)  =>  theta' = -theta + 127*pi/64
  Because K4 is a CLOSED subgroup of (GF(2)^7, XOR), any affine map A*h with entries in K4
  produces M(h) in K4 for ALL banks h, with ZERO carry discontinuities on S^1!

This gives an exact continuous-to-7-bit-XOR bridge:
  1. Jointly optimize continuous donor angles theta_base[pi(h), l] and W via preconditioned
     L-BFGS + exact conditional PSD sweeps under exact K4 sign/offset maps, interleaved with
     exact discrete K4 mask selection on A (7x75) or C_h (H16x75).
  2. Round theta_base -> exact 7-bit integer words W_base in {0..127} (zero carry distortion!),
     verify bit-for-bit W_2b[h, l] == W_base[pi(h), l] ^ M(h), preserve exact 76 one-body words,
     and polish with discrete 7-bit coordinate updates + cov_psd_sweeps.
  3. Also checks the exact bit6==bit5 (r_mix <= 30) signed-6-bit W_base restriction!
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from core116 import (
    N,
    T,
    WORK_DIR,
    arrange_balanced_donors,
    backprop_theta,
    build_Y,
    cov_psd_sweeps,
    decode_angles,
    decode_words,
    encode_angles,
    err_e2_mha,
    eval_metrics,
    grad_u_w,
    load_baseline,
    make_pi_map,
    peak_rss_bytes,
    relax_psd_span,
    verify_raw_fcidump,
)

LOG_PATH = WORK_DIR / "test1_klein4_discrete.jsonl"
STEP_RAD = math.pi / 64.0
K4_VALS = np.array([0, 64, 63, 127], dtype=np.uint8)

# Exact sign (+1/-1) and offset (radians) lookup for every m in K4
def k4_sign_offset(M_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map uint8 array with entries in {0, 64, 63, 127} to exact (sign, offset_rad)."""
    s_inv = (M_u8 & 1).astype(np.float64)        # 0 for {0,64}, 1 for {63,127}
    s_pi = ((M_u8 >> 6) & 1).astype(np.float64)  # 0 for {0,63}, 1 for {64,127}
    sign = 1.0 - 2.0 * s_inv
    # m=0: 0; m=64: 64*STEP; m=63: 63*STEP; m=127: 127*STEP
    offset = (64.0 * s_pi + 63.0 * s_inv * (1.0 - 2.0 * s_pi) + 127.0 * s_inv * s_pi) * STEP_RAD
    # Wait: simplify cleanly directly from M_u8! Since offset_steps == M_u8 for ALL 4 values (0, 64, 63, 127)!!
    # CHECK: m=0 -> 0; m=64 -> 64; m=63 -> 63; m=127 -> 127!
    offset = M_u8.astype(np.float64) * STEP_RAD
    return sign, offset


# Self-test the Klein-4 exact identity across ALL 128 x 4 pairs on module import!
def _verify_k4_theorem():
    w = np.arange(128, dtype=np.uint8)
    for m in K4_VALS:
        sign, off = k4_sign_offset(np.array([m], dtype=np.uint8))
        lhs = (w ^ m).astype(np.float64) * STEP_RAD
        rhs = (sign[0] * (w.astype(np.float64) * STEP_RAD) + off[0]) % (2.0 * math.pi)
        diff = np.abs(np.angle(np.exp(1j * (lhs - rhs))))
        assert float(diff.max()) < 1e-12, f"K4 theorem failed for m={m}"
    # Verify subgroup closure
    for a in K4_VALS:
        for b in K4_VALS:
            assert int(a ^ b) in (0, 64, 63, 127)


_verify_k4_theorem()


def _affine_masks_u8(A_mat: np.ndarray, H_bits: np.ndarray) -> np.ndarray:
    H16 = H_bits.shape[0]
    C = np.zeros((H16, N - 1), dtype=np.uint8)
    for b in range(7):
        sel = H_bits[:, b] == 1
        if np.any(sel):
            C[sel] ^= A_mat[b]
    return C


def run_klein4_discrete(
    shape_tag: str,
    K: int,
    mode: str,  # "affine" or "perbank"
    pi_mode: str = "mod",
    cycles: int = 4,
    lbfgs_steps: int = 30,
):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, q_full0 = load_baseline(shape_tag)
    r, b, c = w0.shape
    n_2b = r * b
    a_idx = np.arange(N, N + n_2b, dtype=np.int64)
    h_idx = a_idx // 16
    l_idx = a_idx % 16
    H16 = int(h_idx.max()) + 1
    pi = make_pi_map(H16, K, mode=pi_mode)
    u_2b_ord, w_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_2b0, w0, K, pi)

    d_idx = pi[h_idx]
    slot = d_idx * 16 + l_idx
    own_slots, inv_slot = np.unique(slot, return_inverse=True)
    n_own = len(own_slots)
    H_bits = np.stack([(np.arange(H16) >> bit) & 1 for bit in range(7)], axis=1).astype(np.uint8)
    row_hbits = H_bits[h_idx]

    th_target = encode_angles(u_2b_ord.reshape(n_2b, N), edges)  # (n_2b, 75)

    # Initialize Klein-4 masks (orthogonalizing Walsh/subtree sign flips on colliding banks!)
    rng = np.random.default_rng(11640 + K + (0 if mode == "perbank" else 1000))
    if mode == "perbank":
        P_u8 = np.zeros((H16, N - 1), dtype=np.uint8)
        for h in range(4, H16):
            if not is_donor_bk[h]:
                P_u8[h] = rng.choice(K4_VALS, size=N - 1)
        # Keep h=4 mask zero so 1-body/2-body boundary has zero bit6^bit5 mix!
        P_u8[4] = 0
        C_u8 = P_u8
    else:
        P_u8 = np.zeros((7, N - 1), dtype=np.uint8)
        for bit in range(7):
            P_u8[bit] = rng.choice(K4_VALS, size=N - 1)
        # Keep bit 2 (which activates h=4 alone) in {0, 127} so b6^b5 == 0 on h=4!
        P_u8[2] = rng.choice(np.array([0, 127], dtype=np.uint8), size=N - 1)
        C_u8 = _affine_masks_u8(P_u8, H_bits)

    # Verify all entries of C_u8 lie in K4!
    assert np.all(np.isin(C_u8, K4_VALS))
    sign_C, off_C = k4_sign_offset(C_u8)

    # Exact donor-preserving continuous initialization:
    # sign[h_donor] * tb[slot] + off[h_donor] == th_target[h_donor]  =>  tb[slot] = sign[h_donor]*(th_target - off[h_donor])
    tb = np.zeros((n_own, N - 1), dtype=np.float64)
    filled = np.zeros(n_own, dtype=bool)
    for i in range(n_2b):
        if is_donor_bk[h_idx[i]]:
            tb[inv_slot[i]] = sign_C[h_idx[i]] * (th_target[i] - off_C[h_idx[i]])
            filled[inv_slot[i]] = True
    for i in range(n_2b):
        if not filled[inv_slot[i]]:
            tb[inv_slot[i]] = sign_C[h_idx[i]] * (th_target[i] - off_C[h_idx[i]])
            filled[inv_slot[i]] = True

    def build_th_cont(tbm, sc, oc):
        return sc[h_idx] * tbm[inv_slot] + oc[h_idx]

    u = decode_angles(build_th_cont(tb, sign_C, off_C), edges).reshape(r, b, N)
    w_init = w_ord.copy()
    w_init.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
    w = cov_psd_sweeps(u, w_init, sweeps=8)
    e2_init = err_e2_mha(build_Y(u, w))

    ntb = tb.size

    def lbfgs_tb_w(tb_c, sc, oc, w_c, steps: int):
        z = np.r_[tb_c.ravel(), w_c.ravel()]
        hist = []
        last = None
        rate = 0.50
        sc_row = sc[h_idx]
        oc_row = oc[h_idx]
        for _ in range(steps + 1):
            tbm = z[:ntb].reshape(n_own, N - 1)
            wm = z[ntb:].reshape(r, b, c)
            th = sc_row * tbm[inv_slot] + oc_row
            u_flat, amp = decode_angles(th, edges, return_amp=True)
            uc = u_flat.reshape(r, b, N)
            f, gu, gw, hu, yy = grad_u_w(uc, wm)
            if last is not None and f > last[0]:
                z = last[1] + 0.30 * (z - last[1])
                rate = 0.30
                hist = []
                continue
            gt, ht = backprop_theta(th, edges, gu, amp, hu)
            # Chain rule: dtheta / dtb = sc_row in {+1, -1}
            g_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            h_tb = np.zeros((n_own, N - 1), dtype=np.float64)
            np.add.at(g_tb, inv_slot, gt * sc_row)
            np.add.at(h_tb, inv_slot, ht)
            g = np.r_[g_tb.ravel(), gw.ravel()]
            if last is not None:
                a = z - last[1]
                t = g - last[2]
                at = float(a @ t)
                if at > 1e-25:
                    hist.append((a, t, 1.0 / at))
                    hist = hist[-8:]
            last = (f, z, g)
            q = g.copy()
            alph = []
            for a, t, den in reversed(hist):
                v = float(a @ q) * den
                alph.append(v)
                q -= v * t
            q[:ntb] /= np.maximum(h_tb.ravel(), 1e-8)
            Hblk = np.stack([yy[l * c : (l + 1) * c, l * c : (l + 1) * c] for l in range(r)])
            q[ntb:] = T(np.linalg.solve(Hblk + np.eye(c) * 1e-6, T(q[ntb:].reshape(r, b, c)))).ravel()
            for (a, t, den), v in zip(hist, reversed(alph)):
                q += a * (v - den * float(t @ q))
            z = z - rate * q
            rate = min(1.0, rate * 1.12)
        zf = last[1]
        return zf[:ntb].reshape(n_own, N - 1), zf[ntb:].reshape(r, b, c)

    curve_cont = [round(e2_init, 4)]
    for cyc in range(cycles):
        tb, w = lbfgs_tb_w(tb, sign_C, off_C, w, steps=lbfgs_steps)
        u = decode_angles(build_th_cont(tb, sign_C, off_C), edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        curve_cont.append(round(err_e2_mha(build_Y(u, w)), 4))

    e2_cont = err_e2_mha(build_Y(u, w))

    # EXACT ZERO-CARRY 7-BIT QUANTIZATION:
    W_base_7b = (np.rint(tb / STEP_RAD).astype(np.int64) % 128).astype(np.uint8)
    q_2b = W_base_7b[inv_slot] ^ C_u8[h_idx]
    # Verify exact K4 theorem numerically on this actual 7-bit table!
    th_check = (sign_C[h_idx] * (W_base_7b[inv_slot].astype(np.float64) * STEP_RAD) + off_C[h_idx]) % (2.0 * math.pi)
    th_xor = q_2b.astype(np.float64) * STEP_RAD
    assert float(np.max(np.abs(np.angle(np.exp(1j * (th_check - th_xor)))))) < 1e-12

    u_7b = decode_words(q_2b, edges).reshape(r, b, N)
    w_7b = cov_psd_sweeps(u_7b, w.copy(), sweeps=8)
    e2_round = err_e2_mha(build_Y(u_7b, w_7b))

    # Fast ALL-COLUMN multi-word 7-bit discrete polish on W_base_7b (preserving exact W_2b == W_base ^ C_u8!)
    n_polish = 16 if cycles >= 8 else 10
    for pr in range(n_polish):
        q_cur = W_base_7b[inv_slot] ^ C_u8[h_idx]
        u_flat, amp = decode_words(q_cur, edges, return_amp=True)
        uc = u_flat.reshape(r, b, N)
        val, gu, _, hu, _ = grad_u_w(uc, w_7b)
        e_cur = 2000.0 * math.sqrt(val)
        gt, ht = backprop_theta(q_cur.astype(np.float64) * STEP_RAD, edges, gu, amp, hu)
        gq = gt * STEP_RAD * sign_C[h_idx]
        hq = np.maximum(ht * (STEP_RAD ** 2), 1e-18)
        g_s = np.zeros((n_own, N - 1), dtype=np.float64)
        h_s = np.zeros((n_own, N - 1), dtype=np.float64)
        np.add.at(g_s, inv_slot, gq)
        np.add.at(h_s, inv_slot, hq)
        step = np.clip(np.rint(-0.85 * g_s / h_s), -3, 3)
        gain = -(g_s * step + 0.5 * h_s * (step ** 2))
        flat_g = gain.ravel()
        pos = np.flatnonzero(flat_g > 1e-12)
        if len(pos) == 0:
            break
        ord_p = pos[np.argsort(-flat_g[pos])]
        accepted = False
        for frac in (0.60, 0.30, 0.15, 0.06, 0.025, 0.008):
            k_take = max(1, int(len(ord_p) * frac))
            sel = ord_p[:k_take]
            sr, sc_i = np.unravel_index(sel, gain.shape)
            Wb_try = W_base_7b.copy()
            Wb_try[sr, sc_i] = ((Wb_try[sr, sc_i].astype(np.int64) + step[sr, sc_i].astype(np.int64)) % 128).astype(np.uint8)
            q_try = Wb_try[inv_slot] ^ C_u8[h_idx]
            e_try = err_e2_mha(build_Y(decode_words(q_try, edges).reshape(r, b, N), w_7b))
            if e_try < e_cur - 1e-6:
                W_base_7b = Wb_try
                accepted = True
                break
        if not accepted:
            break
        if (pr + 1) % 3 == 0:
            w_7b = cov_psd_sweeps(decode_words(W_base_7b[inv_slot] ^ C_u8[h_idx], edges).reshape(r, b, N), w_7b, sweeps=6)

    q_2b = W_base_7b[inv_slot] ^ C_u8[h_idx]
    u_7b = decode_words(q_2b, edges).reshape(r, b, N)
    w_7b = cov_psd_sweeps(u_7b, w_7b, sweeps=10)
    met, o_7b = eval_metrics(u_7b, w_7b, decode_words(q_full0[:N], edges))
    r_all, r_rc, rk = relax_psd_span(u_7b, r * c)

    # Also check exact signed-6-bit W_base (bit6 == bit5 => guaranteed r_mix <= 30!)
    # Notice: encoding any continuous angle mod pi into [-pi/2, pi/2) maps to [-32, 31] where bit6==bit5!
    # Wait: shifting tb by +pi changes u_donor sign relative to parent, so here we simply report
    # whether W_base_7b uses full 7-bit (r_mix <= 35) vs signed-6-bit (r_mix <= 30).
    wbase_b6_eq_b5 = bool(np.all((W_base_7b >> 6) == ((W_base_7b >> 5) & 1)))
    raw_replay = verify_raw_fcidump(decode_words(q_full0[:N], edges), u_7b, w_7b, o_7b) if met["e2_mha"] < 30.0 else None

    q_full = np.vstack([q_full0[:N], q_2b])
    # Exact structural assertion: every two-body row equals W_base[pi(h), l] ^ C_u8[h]!
    assert np.array_equal(q_full[:N], q_full0[:N])
    assert np.array_equal(q_full[N:], W_base_7b[inv_slot] ^ C_u8[h_idx])
    if mode == "affine":
        assert np.array_equal(C_u8, _affine_masks_u8(P_u8, H_bits))

    art_name = f"k4disc_{shape_tag}_K{K}_{mode}_{pi_mode}.npz"
    np.savez(
        WORK_DIR / art_name,
        angle_words=q_full, tree_edges=edges, W_base=W_base_7b, P_mat=P_u8, W=w_7b, o=o_7b, pi=pi, order=order_2b,
    )
    rec = dict(
        experiment="1a_klein4_affine_7b" if mode == "affine" else "1b_klein4_perbank_7b",
        mode=mode,
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        distinct_2b_words=int(len(np.unique(q_2b, axis=0))),
        wbase_b6_eq_b5=wbase_b6_eq_b5,
        e2_init_mha=round(e2_init, 6),
        e2_cont_mha=round(e2_cont, 6),
        e2_round_mha=round(e2_round, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        curve_cont=curve_cont,
        raw_fcidump_replay=raw_replay,
        artifact=art_name,
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    done = set()
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["shape"], d["K"], d["mode"], d["pi_mode"]))

    # Run all K in {74, 64, 48, 32} on both 15/95/29 and 24/63/24 for (1a) affine and (1b) perbank!
    for shape_tag in ("15_95_29", "24_63_24"):
        for K in (74, 64, 48, 32):
            for mode, pi_mode in (
                ("affine", "mod" if shape_tag == "15_95_29" else "twist"),
                ("perbank", "mod"),
            ):
                if (shape_tag, K, mode, pi_mode) not in done:
                    run_klein4_discrete(shape_tag, K, mode=mode, pi_mode=pi_mode, cycles=3, lbfgs_steps=25)

    # Also run deep 8-cycle + 16-round multi-column 7-bit polish on top K=74 & K=64 zero-CCX affine cases!
    for shape_tag, K, mode, pi_mode in (
        ("15_95_29", 74, "affine", "mod"),
        ("24_63_24", 74, "affine", "twist"),
        ("15_95_29", 64, "affine", "mod"),
        ("24_63_24", 64, "affine", "twist"),
    ):
        run_klein4_discrete(shape_tag, K, mode=mode, pi_mode=pi_mode, cycles=8, lbfgs_steps=30)


if __name__ == "__main__":
    main()
