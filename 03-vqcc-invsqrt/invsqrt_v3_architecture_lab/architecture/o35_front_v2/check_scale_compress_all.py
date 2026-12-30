# SPDX-License-Identifier: Apache-2.0
"""10-second check of compressed SCALE_rev cost across ALL our winning frontends!
Checks for each DB:
  1. Does [k == 9] on the 63 k>=8 inputs separate by a SINGLE affine hyperplane L(p, v)?
     (If YES -> saves -1.00 T in SCALE_rev: 9.50 -> 8.50 T, 10.50 -> 9.50 T!)
  2. Does [k >= 8] on the 255 k>=7 inputs separate by Q1(rank-1) & Q2(rank-1)?
     (If YES -> saves -1.50 T in SCALE_rev: 9.50 -> 8.00 T!)
  3. Does [k >= 8] separate by L1(affine) & Q2(stump/rank-1)?
     (If YES -> saves -1.00 T in SCALE_rev!)
"""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"o35_div2", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from round_lp import analyze
import class_opt as CO


def make_sigs(db255):
    p = db255["p"].astype(np.int64)
    v = db255["q"].astype(np.int64) - 64
    k = db255["k"].astype(np.int64)
    # 27 cols: col 0 = 1, cols 1..20 = p[0..19], cols 21..26 = v[0..5]
    X = np.zeros((255, 27), dtype=np.uint8)
    X[:, 0] = 1
    for i in range(20):
        X[:, 1 + i] = (p >> i) & 1
    for i in range(6):
        X[:, 21 + i] = (v >> i) & 1
    return X, k


def check_1_hyp(X, y):
    _, mask, _ = analyze(X, y)
    return mask is not None


def check_db(name, path):
    db = np.load(path, mmap_mode="r")[:255]
    X, k = make_sigs(db)
    # 1. Check k==9 vs k==8 (first 63 inputs: x=1..15 have k=9, x=16..63 have k=8)
    m63 = (k >= 8)
    X63 = X[m63]
    y9 = (k[m63] == 9).astype(np.uint8)
    # Check 1 hyperplane for y9 (exact equality on all 63):
    h1_k9 = check_1_hyp(X63, y9)
    # Also check if ONE hyperplane L gives L=1 on all 15 k=9 and L=0 on all 48 k=8 (same as exact equality!)
    # 2. Check 1 hyperplane for Q1 (L=1 on all 63 k>=8, L=0 on as many k=7 as possible -> i.e. rank-0 Q1!)
    y8 = (k >= 8).astype(np.uint8)
    # Check if there exists ANY nontrivial affine hyperplane = 1 on all 63 k>=8!
    # That is: X[k>=8] @ w = 1 (mod 2). Find nullspace of X[k>=8] augmented with 1!
    # Wait: analyze(X63, ones(63)) gives affine hyperplanes equal to 1 on all k>=8!
    _, m_q1_lin, null_q1 = analyze(X63, np.ones(63, dtype=np.uint8))
    # All hyperplanes = 1 on all k>=8 have the form (m_q1_lin ^ u) for u in span(null_q1) (Wait: col 0 is constant 1, so m_q1_lin=1 is trivial!).
    # Non-trivial hyperplanes = 1 on all k>=8 exist iff len(null_q1) > 0!
    n_lin_q1 = len(null_q1)
    # Check best survival count among non-trivial linear Q1 (if any):
    best_lin_surv = 192
    if n_lin_q1 > 0:
        for nv in null_q1:
            # Test both nv (0 on all k>=8 -> ~nv = 1 on all k>=8) and 1^nv!
            for msk in (nv ^ 1,):
                vals = (X @ np.array([(msk >> c) & 1 for c in range(27)], dtype=np.uint8)) & 1
                assert np.all(vals[m63] == 1)
                surv = int(np.sum(vals[~m63] == 1))
                best_lin_surv = min(best_lin_surv, surv)
    # 3. Check if 2-hyperplane (L1 & L2) separates k==9 on all 63 using class_opt.one_product!
    # Notice: compact requires target to have weight <= half; k==9 has 15/63 (or k==8 has 48/63)
    cols63 = [X63[:, c] for c in range(1, 27)]
    try:
        lo_res = CO.one_product(cols63, y9)
    except Exception:
        lo_res = None
    try:
        lo_res8 = CO.one_product(cols63, 1 - y9)
    except Exception:
        lo_res8 = None
    n_lo = 1 if h1_k9 else (2 if (lo_res is not None or lo_res8 is not None) else 3)
    print(f"  {name:26s} | k9_1hyp={str(h1_k9):5s} (k9_hyps={n_lo}) | lin_Q1_dim={n_lin_q1:2d} (min_surv={best_lin_surv:3d}/192)", flush=True)


for name, path in [
    ("j6_1 (REF)",               ARCH / "o35_curve/p_j6_1.npy"),
    ("a14_d2base",               HERE / "p_f5_a14_d2base.npy"),
    ("a15_d2base",               HERE / "p_f5_a15_d2base.npy"),
    ("a17_d2base",               HERE / "p_f5_a17_d2base.npy"),
    ("aall_d2m18",               HERE / "p_aall_d2m18.npy"),
    ("a17_d2m18",                HERE / "p_a17_d2m18.npy"),
    ("j61_d2m18",                HERE / "p_j61_d2m18.npy"),
    ("a15_d2m18",                HERE / "p_a15_d2m18.npy"),
    ("a14_d2m18",                HERE / "p_a14_d2m18.npy"),
    ("a17_d2m17",                HERE / "p_a17_d2m17.npy"),
    ("j61_d2m17",                HERE / "p_j61_d2m17.npy"),
    ("aall_dm1_s1ms",            HERE / "p_aall_dm1_s_1ms_n13v0_e13.npy"),
    ("k10_17_d2base",            HERE / "p_k10_17_d2base.npy"),
]:
    if path.exists():
        check_db(name, path)
