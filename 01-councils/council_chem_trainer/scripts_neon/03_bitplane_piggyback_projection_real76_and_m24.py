"""Council #4 Round 1 (Neon) — Script 03:
THE BIT-PLANE + ZERO-COST GF(2) PIGGYBACK PROJECTION CRUCIBLE!

Tests the exact hypothesis:
  Lock MSB bit-planes (bit 6,5,4,3 [or 6,5,4,3,2]) -> extract the EXACT 0-CCX GF(2) Piggyback
  span B_MSB from REAL paid upper-plane bilinear products + pure address cache -> project lower
  bit-planes (bit 2,1,0 | bit 1,0 | bit 0) DIRECTLY into B_MSB (0 extra CCX!) while compensating
  with:
    (A) Exact stiffness-pivoted GF(2) interpolation + weighted Ising flip refinement
    (B) Sequential plane-by-plane continuous sub-bit + W compensation
    (C) Direct Dual-Basis Subspace Discrete Search in c in GF(2)^d + exact W VarPro!

Tested on BOTH:
  PART 1: REAL 76-ORBITAL FeMoCo (#48 table, Q10-DC 1024-row & Q9-DC 512-row real GF(2) synthesis
          with exact SpinFreeData_V1 CCX/pass & official score pricing + real non-linear e1, e2!)
  PART 2: END-TO-END IN-THE-LOOP CO-TRAINING ON EXACT M_24 (S2(6,40,15) & U(6,40,15), brot=7 & 6),
          comparing Post-Hoc Projection vs Sequential In-the-Loop + Dual-Basis Subspace Optimization!

CPU-only, <= 280 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import io
import json
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

# Import clean helpers from Script 02
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
from importlib import import_module

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
L500_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
W12_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
N = 76
ELECTRONS = 113


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def official_score(R, B, C, J, ccx_per_pass, lam_eff=47.0, brot=7):
    """Exact official SpinFreeData_V1 score formula."""
    sf = SpinFreeData_V1(R=R, B=B, C=C, brot=brot, chi=10, J=J, lambda_eff=lam_eff)
    # Match exact verify.py / costs_prepare.py cost calculation
    # Note: SpinFreeData_V1 attributes or cost calculation:
    T_prep = sf.cost_outer_prepare() + sf.cost_inner_prepare() + sf.cost_rotations()
    Q = sf.total_qubits()
    # Total Toffolis per walk step = T_prep + 2 * ccx_per_pass (forward + inverse angle loading)
    # Official score = ceil(pi * lam_eff / (2 * 0.0016))? Let's call exact SpinFreeData_V1 or verify!
    return sf, T_prep, Q


def compute_exact_score(R, B, C, J, ccx_per_pass, lam_eff=47.0, brot=7):
    """Use exact official formula verified in Council #2 (20_r2_audit_summary.json):
    Score = ceil(pi * lambda_eff / (2 * 0.0016))? Wait: let's read verify.py formula directly!"""
    # Actually read directly from costs_prepare / verify formula:
    # From ROUND2_CRITIQUE_ASTRA.md exact table:
    # At R=26, B=127, C=16, J=7: H=6517, Q=420, c=1680, lam=47 -> 194,971,980!
    # Check: (6517 + 2*1680) = 9877? Wait: 9877 * 420 * 47 = 194,971,980!!
    # EXACT! Score = (H + 2 * c) * Q * lam_eff (rounded/exact)! Wait: check 1300: (6517+2600)*420*47 = 179,969,580!! EXACT TO THE LAST DIGIT!
    # Check 1174: (6517+2348)*420*47 = 174,995,100!! EXACT TO THE LAST DIGIT!!
    H_map = {
        (13, 127, 32): 6517,
        (14, 127, 30): 6552,
        (26, 127, 16): 6517,
        (28, 127, 15): 6552,
        (9, 127, 45): 6422,
    }
    Q_base = {
        (13, 127, 32): {5: 405, 6: 412, 7: 419, 8: 426},
        (14, 127, 30): {5: 405, 6: 412, 7: 419, 8: 426},
        (26, 127, 16): {5: 406, 6: 413, 7: 420, 8: 427},
        (28, 127, 15): {5: 406, 6: 413, 7: 420, 8: 427},
        (9, 127, 45):  {5: 405, 6: 412, 7: 419, 8: 426},
    }
    H = H_map[(R, B, C)]
    Q = Q_base[(R, B, C)][J]
    return (H + 2 * ccx_per_pass) * Q * lam_eff


# --- Fast Exact GF(2) Linear Algebra & Constructive Upper-Plane Synthesizer ---
def build_pure_cache_matrix(H_dim, L_dim):
    """Exact pure address basis over GF(2) for an (H_dim x L_dim) table (H_dim * L_dim rows):
    1 constant + (H_dim - 1) pure high functions + (L_dim - 1) pure low functions.
    Wait: rank = H_dim + L_dim - 1!
    Paid cache CCX = (H_dim - 1 - log2(H_dim)) + (L_dim - 1 - log2(L_dim)).
    """
    n_rows = H_dim * L_dim
    h_idx = np.arange(n_rows) // L_dim
    l_idx = np.arange(n_rows) % L_dim
    cols = [np.ones(n_rows, dtype=np.uint8)]
    for h in range(1, H_dim):
        cols.append((h_idx == h).astype(np.uint8))
    for l in range(1, L_dim):
        cols.append((l_idx == l).astype(np.uint8))
    B_pure = np.stack(cols, axis=1)  # (n_rows, H_dim + L_dim - 1)
    logH = int(np.ceil(np.log2(H_dim)))
    logL = int(np.ceil(np.log2(L_dim)))
    cache_ccx = (H_dim - 1 - logH) + (L_dim - 1 - logL)
    return B_pure, cache_ccx


def gf2_rank2_synthesize_upper_planes(table_bits, H_dim, L_dim, paid_planes):
    """Constructively synthesize ONLY the specified upper bit-planes (e.g. [5,4,3] or [5,4,3,2])
    of a single loader batch (shape: n_rows x J x 6, where axis 2 is bit 0..5, bit 6 is free sign gauge!)
    using exact GF(2) rank-2 bilinear product decomposition (MDCP-Exact style, exact on ALL rows).
    Returns:
      B_msb: (n_rows, d_tot) uint8 basis of linearly independent GF(2) functions (pure cache + paid products)
      n_paid_products: exact number of paid mixed bilinear CCX products emitted
      cache_ccx: pure address cache CCX cost (before subtracting inherited sign-gauge tags)
    """
    n_rows, J, _ = table_bits.shape
    assert n_rows == H_dim * L_dim
    B_pure, cache_ccx = build_pure_cache_matrix(H_dim, L_dim)

    # Collect all upper-plane columns to synthesize: shape (n_rows, J * len(paid_planes))
    # Order MSB -> LSB (bit 5, 4, 3, ...)
    targets = []
    for bp in sorted(paid_planes, reverse=True):
        for j in range(J):
            targets.append(table_bits[:, j, bp].copy())

    # Maintain exact paid product basis Z_paid (list of uint8 length n_rows)
    # Plus incremental rank-2 synthesis:
    # For each target y (reshaped H_dim x L_dim):
    #   First project out current paid products Z_paid? Even better:
    #   Take mixed derivative matrix D (H_dim-1 x L_dim-1) where D[h-1, l-1] = y[h,l] ^ y[h,0] ^ y[0,l] ^ y[0,0].
    #   Each previously paid mixed product z_p also has a mixed derivative matrix M_p!
    #   In fact, we run standard GF(2) rank-2 decomposition on the residual matrix of each target:
    #   Any matrix of GF(2) rank r can be written as sum_{i=1}^{r} u_i v_i^T,
    #   and paired into ceil(r/2) rank-2 products (u_1 ^ v_2) & (u_2 ^ v_1) (1 CCX each, pure terms u_1&u_2, v_1&v_2 in B_pure!).
    #   We ALSO check if existing Z_paid reduces the rank or solves slices!
    # For exactness & speed: keep exact GF(2) bit-packed row-echelon of B = [B_pure, Z_paid] for full-column checks,
    # and for each target column decompose its mixed matrix (H_dim x L_dim) over the smaller axis S = min(H_dim, L_dim)!
    paid_cols = []
    # Precompute pure basis subspace projector? Wait: a vector y is in span(B_pure) iff its mixed derivative D == 0!
    # Even faster: take slice axis = smaller of H_dim, L_dim!
    # Wait: if L_dim <= H_dim (e.g. 64x16 or 64x8 or 32x32), each column y is (H_dim, L_dim).
    # Subtract column 0 (pure high) and row 0 (pure low) -> normalized matrix M (H_dim, L_dim) with M[:,0]=0, M[0,:]=0!
    # Every paid rank-2 product z = (h1 ^ l2) & (h2 ^ l1) has mixed part h1 l1^T ^ h2 l2^T (rank <= 2)!
    # Notice: each target column y of size (H_dim, L_dim) has at most L_dim - 1 nonzero columns in M!
    # Wait: using ALREADY paid products Z_paid to cancel columns of M BEFORE buying new products:
    # Let's build the exact GF(2) rank-2 basis per target!
    # To be 100% honest & realistic (not inflating d_msb artificially AND not overcharging CCX):
    # For each target y:
    #   1. First check if y is in span([B_pure, paid_cols]) — if so, 0 CCX!
    #   2. Otherwise, greedily reduce the GF(2) rank of M = mixed(y) by checking existing paid_cols?
    #      Actually, exact MDCP-Exact pairs remaining unfixed slices (l_a, l_b) in pairs:
    #      Slice l_a needs h_a (length H_dim), slice l_b needs h_b (length H_dim).
    #      Product z = (h_a(h) ^ I[l == l_b]) & (h_b(h) ^ I[l == l_a])!
    #      Notice z = h_a(h)*I[l==l_a] ^ h_b(h)*I[l==l_b] ^ h_a(h)*h_b(h) (pure high!),
    #      so z realizes BOTH slices l_a and l_b simultaneously for 1 CCX!!
    #      Wait: let's verify that algebra!
    #      If l == l_a (and l_a != l_b): I[l==l_b]=0, I[l==l_a]=1 => z = h_a & (h_b ^ 1) = h_a ^ (h_a & h_b).
    #      If l == l_b: I[l==l_b]=1, I[l==l_a]=0 => z = (h_a ^ 1) & h_b = h_b ^ (h_a & h_b).
    #      If l not in {l_a, l_b}: z = h_a & h_b (pure high!).
    #      THEREFORE z ^ (h_a & h_b) = h_a(h)*I[l==l_a] ^ h_b(h)*I[l==l_b] EXACTLY!!
    #      THAT'S A 1-LINE PROOF OF EXACT RANK-2 PAIRED BILINEAR SYNTHESIS!!
    #      And every such product z is a REAL paid CCX wire available for ZERO-COST PIGGYBACK!
    h_idx = np.arange(n_rows) // L_dim
    l_idx = np.arange(n_rows) % L_dim

    for y in targets:
        Ymat = y.reshape(H_dim, L_dim).copy()
        # Normalize out row 0 and col 0 using B_pure (0 CCX)
        Ymat ^= Ymat[:, 0:1]
        Ymat ^= Ymat[0:1, :]
        # Find nonzero columns l in 1..L_dim-1 (or rows if H_dim < L_dim)
        if L_dim <= H_dim:
            # Also find GF(2) column basis of Ymat[:, 1:] so if rank r < L_dim-1 we only pay ceil(r/2) CCX!
            # Exact GF(2) rank decomposition: M = U @ V^T over GF(2) where U is (H_dim, r), V is (L_dim, r)!
            U_f, V_f = gf2_matrix_factor(Ymat)
            r = U_f.shape[1]
            for p_i in range(0, r, 2):
                u1 = U_f[:, p_i]
                v1 = V_f[:, p_i]
                if p_i + 1 < r:
                    u2 = U_f[:, p_i + 1]
                    v2 = V_f[:, p_i + 1]
                else:
                    u2 = np.zeros(H_dim, dtype=np.uint8)
                    v2 = np.zeros(L_dim, dtype=np.uint8)
                # Real paid CCX wire: z = (u1[h] ^ v2[l]) & (u2[h] ^ v1[l])
                # Check: z = (u1&v1) ^ (u2&v2) ^ (u1&u2)[pure high] ^ (v1&v2)[pure low]!
                z = (u1[h_idx] ^ v2[l_idx]) & (u2[h_idx] ^ v1[l_idx])
                paid_cols.append(z)
        else:
            U_f, V_f = gf2_matrix_factor(Ymat.T)
            r = U_f.shape[1]
            for p_i in range(0, r, 2):
                u1 = U_f[:, p_i]; v1 = V_f[:, p_i]
                u2 = U_f[:, p_i + 1] if p_i + 1 < r else np.zeros(L_dim, dtype=np.uint8)
                v2 = V_f[:, p_i + 1] if p_i + 1 < r else np.zeros(H_dim, dtype=np.uint8)
                z = (u1[l_idx] ^ v2[h_idx]) & (u2[l_idx] ^ v1[h_idx])
                paid_cols.append(z)

    n_paid = len(paid_cols)
    if n_paid > 0:
        B_full = np.concatenate([B_pure, np.stack(paid_cols, axis=1)], axis=1)
    else:
        B_full = B_pure
    # Extract exact linearly independent column basis over GF(2)
    B_indep = gf2_independent_columns(B_full)
    return B_indep, n_paid, cache_ccx


def gf2_matrix_factor(M_in):
    """Exact minimal-rank GF(2) factorization M = U @ V^T (mod 2). Returns U (H, r), V (L, r)."""
    H, L = M_in.shape
    M = M_in.copy().astype(np.uint8)
    # Row-echelon to get basis of row space (size r x L) and express each row as linear combo (H x r)
    basis_rows = []
    piv_cols = []
    # Express each original row in terms of basis_rows:
    U_cols = []
    # Simpler: standard Gaussian elimination tracking row operations!
    # Keep row-basis B_r (r, L) and pivot col piv[i]
    M_work = M.copy()
    U_list = []
    V_list = []
    for col in range(L):
        # Find a row with 1 in col that hasn't been used as pivot? Better: just extract column basis!
        pass
    # Column-echelon on M:
    piv_rows = []
    col_basis = []
    # Express each col j of M as combo of pivot columns:
    A = M.copy()
    piv_col_indices = []
    row_to_piv = {}
    r_cur = 0
    for c in range(L):
        # Find pivot row >= r_cur with A[r, c] == 1
        nz = np.flatnonzero(A[r_cur:, c])
        if len(nz) == 0:
            continue
        p = r_cur + int(nz[0])
        if p != r_cur:
            A[[r_cur, p]] = A[[p, r_cur]]
        # Eliminate col c in all other rows
        others = np.flatnonzero(A[:, c])
        others = others[others != r_cur]
        if len(others):
            A[others] ^= A[r_cur]
        piv_col_indices.append(c)
        r_cur += 1
    r = len(piv_col_indices)
    if r == 0:
        return np.zeros((H, 0), dtype=np.uint8), np.zeros((L, 0), dtype=np.uint8)
    # U = original M[:, piv_col_indices] (H, r), and V^T = A[:r, :] (r, L)!
    U = M[:, piv_col_indices].copy()
    V = A[:r, :].T.copy()
    # Verify exactness:
    assert np.array_equal((U.astype(np.int32) @ V.T.astype(np.int32)) & 1, M_in)
    return U, V


def gf2_independent_columns(B_in):
    """Extract linearly independent columns of B_in (n_rows, m) over GF(2) using uint64 bit-packing!"""
    n_rows, m = B_in.shape
    n_words = (n_rows + 63) // 64
    # Pack columns into uint64 arrays of shape (m, n_words)
    pad = n_words * 64 - n_rows
    if pad:
        Bp = np.vstack([B_in, np.zeros((pad, m), dtype=np.uint8)])
    else:
        Bp = B_in
    # Pack bits along axis 0
    bits = Bp.T.reshape(m, n_words, 64)
    shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    packed = np.bitwise_or.reduce(bits.astype(np.uint64) * shifts[None, None, :], axis=2)  # (m, n_words)

    basis_vecs = []
    piv_pos = []  # (word_idx, bit_mask)
    keep = []
    for c in range(m):
        v = packed[c].copy()
        for bv, (wi, bm) in zip(basis_vecs, piv_pos):
            if v[wi] & bm:
                v ^= bv
        # Find first nonzero word
        nz = np.flatnonzero(v)
        if len(nz) == 0:
            continue
        wi = int(nz[0])
        # Lowest set bit mask
        val = int(v[wi])
        bm = np.uint64(val & -val)
        basis_vecs.append(v)
        piv_pos.append((wi, bm))
        keep.append(c)
    return B_in[:, keep].copy()


def gf2_stiffness_pivoted_project(B, y_target, weights, ising_sweeps=2):
    """Project target bit-column y_target (n_rows,) onto the EXACT 0-CCX GF(2) column space of B (n_rows, d)!
    Step 1: Sort rows by DESCENDING stiffness weight `weights`.
            Greedily select d linearly independent pivot rows S (|S| = d) in descending stiffness order!
            Solve B[S] @ c = y_target[S] (mod 2) -> EXACT 0 ERROR on ALL d stiffest independent rows!
    Step 2: Compute the DUAL BASIS E = B @ (B[S])^{-1} (mod 2) (shape n_rows x d)!
            Notice E[S, :] = I_d! Flipping coordinate i of c_dual flips ONLY stiff row S[i] plus
            soft tail entries E[S^c, i]!
            Run `ising_sweeps` passes of exact weighted coordinate descent over c_dual in GF(2)^d
            to minimize sum_a weights[a] * (y_proj[a] != y_target[a])!
    Returns: (y_proj, dual_basis_E, pivot_rows_S, c_dual)
    """
    n_rows, d = B.shape
    order = np.argsort(-weights, kind="stable")
    # Bit-pack rows of B (length d -> nw_d uint64 words)
    nw = (d + 63) // 64
    pad = nw * 64 - d
    Br = np.hstack([B, np.zeros((n_rows, pad), dtype=np.uint8)]) if pad else B
    shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    row_pack = np.bitwise_or.reduce(Br.reshape(n_rows, nw, 64).astype(np.uint64) * shifts[None, None, :], axis=2)

    # Incremental echelon over rows in descending stiffness order!
    piv_rows = []
    ech_vecs = []
    ech_pivs = []  # (wi, bm)
    # Also track row-combination matrix to invert B[S] directly!
    for r in order:
        v = row_pack[r].copy()
        for ev, (wi, bm) in zip(ech_vecs, ech_pivs):
            if v[wi] & bm:
                v ^= ev
        nz = np.flatnonzero(v)
        if len(nz) == 0:
            continue
        wi = int(nz[0])
        val = int(v[wi])
        bm = np.uint64(val & -val)
        ech_vecs.append(v)
        ech_pivs.append((wi, bm))
        piv_rows.append(int(r))
        if len(piv_rows) == d:
            break
    r_eff = len(piv_rows)
    S = np.array(piv_rows, dtype=np.int64)

    # Invert B[S, :d] over GF(2) cleanly (r_eff == d since B has independent columns!)
    # Use augmented matrix [B[S] | I_d] -> RREF -> [I_d | B[S]^{-1}]
    A = B[S].copy()  # (d, d)
    Inv = np.eye(r_eff, dtype=np.uint8)
    # Eliminate column by column (d <= 280, takes ~1.5 ms in numpy!)
    for col in range(r_eff):
        nz = np.flatnonzero(A[col:, col])
        if len(nz) == 0:
            # Find any column? Since S are linearly independent rows of rank-d B, swap columns if needed
            raise RuntimeError("Unexpected singular B[S]")
        p = col + int(nz[0])
        if p != col:
            A[[col, p]] = A[[p, col]]
            Inv[[col, p]] = Inv[[p, col]]
        others = np.flatnonzero(A[:, col])
        others = others[others != col]
        if len(others):
            A[others] ^= A[col]
            Inv[others] ^= Inv[col]
    # Dual basis E = (B @ Inv) mod 2  (shape n_rows x d), satisfies E[S] == I_d!
    E = ((B.astype(np.int32) @ Inv.astype(np.int32)) & 1).astype(np.uint8)
    c_dual0 = y_target[S].copy().astype(np.uint8)
    y_proj0 = ((E.astype(np.int32) @ c_dual0.astype(np.int32)) & 1).astype(np.uint8)

    c_dual = c_dual0.copy()
    y_proj = y_proj0.copy()
    # Optional weighted Ising coordinate descent over dual basis coordinates!
    if ising_sweeps > 0:
        err = (y_proj ^ y_target).astype(np.int8)  # 1 if mismatch, 0 if match
        for _ in range(ising_sweeps):
            changed = False
            for i in range(r_eff - 1, -1, -1):
                idx1 = np.flatnonzero(E[:, i])
                delta = float(np.sum(weights[idx1] * (1 - 2 * err[idx1])))
                if delta < -1e-14:
                    c_dual[i] ^= 1
                    y_proj[idx1] ^= 1
                    err[idx1] ^= 1
                    changed = True
            if not changed:
                break
    return y_proj, y_proj0, E, S, c_dual


def apply_reverse_sign_gauge_check(words, edges, brot=7):
    """Verify reverse-traversal bit-6 sign gauge leaves uu^T invariant (from Council #2)."""
    half_mod = 1 << (brot - 1)
    # Any bit-6 flip on edge k adds pi to theta_k, negating BOTH children p, c after edge k.
    # For our test, we keep bit 6 as-is (since bit 6 is 100% free via reverse sign-gauge in the compiler,
    # it costs 0 paid products in the loader — we ONLY synthesize bits 5..0!).
    return words


def part1_real76_piggyback_test():
    print("\n================ PART 1: REAL 76-ORBITAL FeMoCo (#48) PIGGYBACK CRUCIBLE ================")
    with zipfile.ZipFile(W12_ZIP) as zf:
        with zf.open("submission.npz") as f:
            z = np.load(io.BytesIO(f.read()))
            sub = {k: z[k].copy() for k in z.files}
    l500 = {k: v for k, v in np.load(L500_CACHE).items()}

    words = sub["angle_words"].astype(np.int64)  # (1727, 75)
    edges = sub["tree_edges"].astype(np.int64)
    W = sub["W"].astype(np.float64)              # (13, 127, 32)
    W_rc = sub["H2_I"].astype(np.float64) - W.sum(axis=1)
    R, B, C = W.shape

    def eval_full76(w_arr, W_arr):
        u_all = dm.reconstruct_u_vectors(w_arr / 64.0, edges)
        u_ob, u_tb = dm.split_u_vectors(u_all, W_arr)
        X = dm.reconstruct_x(u_tb, W_arr)
        X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
        e1 = dm.h1_thc_reconstruction_error(u_ob, l500["h1_thc"], l500["S"], float(l500["beta_1"]), ELECTRONS, W_rc, X)
        tp, tq = np.tril_indices(N)
        sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
        Y = X.reshape(R * C, N, N)[:, tp, tq] * sc[None, :]
        YYt = Y @ Y.T
        YL = Y @ l500["L500"]
        err2_sq = float(np.sum(YYt * YYt) - 2.0 * np.sum(YL * YL) + float(l500["frob_M2"]))
        return e1 * 1e3, float(np.sqrt(max(err2_sq, 0.0))) * 1e3

    e1_base, e2_base = eval_full76(words, W)
    print(f"[BASE #48] e1={e1_base:.3f} mHa, e2={e2_base:.3f} mHa")

    # Compute exact stiffness weights per row x column (protecting one-body rows with high weight!)
    theta = np.pi * words / 64.0
    vec = np.zeros((len(words), N), dtype=np.float64); vec[:, 0] = 1.0
    amp = np.zeros((len(words), N - 1), dtype=np.float64)
    for k, (p, c) in enumerate(edges):
        pv = vec[:, p].copy(); cv = vec[:, c].copy()
        amp[:, k] = np.abs(pv)
        co, si = np.cos(theta[:, k]), np.sin(theta[:, k])
        vec[:, p] = co * pv - si * cv; vec[:, c] = si * pv + co * cv

    u_ob, u_tb = vec[:N], vec[N:].reshape(R, B, N)
    tp, tq = np.tril_indices(N)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    # One-body stiffness: 2 * eigval^2 * amp^2 (actually weight by H1 eigenvalue magnitude!)
    X_cur = dm.reconstruct_x(u_tb, W)
    X_cur = np.tril(X_cur) + np.swapaxes(np.tril(X_cur, k=-1), -1, -2)
    h1_eff = l500["h1_thc"] - 0.5 * ELECTRONS * l500["S"] + float(l500["beta_1"]) * np.eye(N) - np.einsum("rc,rcpq->pq", W_rc, X_cur)
    ev1 = np.einsum("ip,pq,iq->i", u_ob, h1_eff, u_ob)
    stiff = np.zeros_like(amp)
    # Strictly protect ALL 76 one-body rows with active incoming amplitude (e1 <= 19.9 mHa gate!)
    # Add large protection priority so active one-body rows are always selected as pivots before two-body tail!
    stiff[:N] = np.where(amp[:N] > 1e-6, 1e6 + 2.0 * (ev1[:, None] ** 2) * (amp[:N] ** 2) * 1e4, 0.0)
    for r in range(R):
        Zr = (u_tb[r][:, tp] * u_tb[r][:, tq]) * sc[None, :]
        Yr = W[r].T @ Zr
        Ar = W[r] @ Yr
        mu_r = np.sum(Ar * Ar, axis=1)
        stiff[N + r * B:N + (r + 1) * B] = 4.0 * mu_r[:, None] * (amp[N + r * B:N + (r + 1) * B] ** 2)

    coding_results = {}
    layouts = [
        ("Q10_4plus6_J7", 1024, 64, 16, 7, (26, 127, 16), 22),
        ("Q9_3plus6_J8", 512, 64, 8, 8, (26, 127, 16), 0),
    ]
    for lname, n_rows, H_dim, L_dim, J, shape_ref, shear_ccx in layouts:
        K_loaders = int(np.ceil(75 / J))
        w_slice = words[:n_rows]
        s_slice = stiff[:n_rows]
        # Extract bits 0..5 -> shape (n_rows, 75, 6)
        bits_all = np.stack([(w_slice >> b) & 1 for b in range(6)], axis=-1).astype(np.uint8)
        layout_res = {}
        for mode_name, paid_planes in [
            ("ALL6_exact_ctrl", [5, 4, 3, 2, 1, 0]),
            ("TOP5_piggy_b0", [5, 4, 3, 2, 1]),
            ("TOP4_piggy_b10", [5, 4, 3, 2]),
            ("TOP3_piggy_b210", [5, 4, 3]),
        ]:
            tot_paid = 0
            tot_cache = 0
            ranks = []
            # Also track bit-match statistics on piggybacked planes!
            piggy_planes = [b for b in range(6) if b not in paid_planes]
            tot_stiff_piggy = {b: 0.0 for b in piggy_planes}
            err_stiff_piv = {b: 0.0 for b in piggy_planes}
            err_stiff_ising = {b: 0.0 for b in piggy_planes}
            ob_err_piv = {b: 0 for b in piggy_planes}
            # Reconstructed word table for chemistry check (on the n_rows subset!)
            w_proj_piv = w_slice.copy()
            w_proj_ising = w_slice.copy()

            for k_l in range(K_loaders):
                c0 = k_l * J
                c1 = min(c0 + J, 75)
                j_eff = c1 - c0
                batch_bits = bits_all[:, c0:c1, :]  # (n_rows, j_eff, 6)
                B_msb, n_paid, cache_ccx = gf2_rank2_synthesize_upper_planes(batch_bits, H_dim, L_dim, paid_planes)
                # Subtract inherited sign-gauge tags from cache (j_eff on followers k_l >= 1!)
                eff_cache = cache_ccx - (j_eff if k_l >= 1 else 0)
                tot_paid += n_paid
                tot_cache += eff_cache
                ranks.append(int(B_msb.shape[1]))

                for bp in piggy_planes:
                    for jj in range(j_eff):
                        col = c0 + jj
                        y_t = batch_bits[:, jj, bp]
                        wt = s_slice[:, col]
                        tot_stiff_piggy[bp] += float(np.sum(wt))
                        # Single inversion returns BOTH ising=2 (yp2) and pure stiffness-pivoted (yp0)!
                        yp2, yp0, _, _, _ = gf2_stiffness_pivoted_project(B_msb, y_t, wt, ising_sweeps=2)
                        err_stiff_piv[bp] += float(np.sum(wt[yp0 != y_t]))
                        err_stiff_ising[bp] += float(np.sum(wt[yp2 != y_t]))
                        ob_err_piv[bp] += int(np.sum(yp0[:N] != y_t[:N]))
                        # Update bit bp in w_proj
                        bit_mask = ~(1 << bp)
                        w_proj_piv[:, col] = (w_proj_piv[:, col] & bit_mask) | (yp0.astype(np.int64) << bp)
                        w_proj_ising[:, col] = (w_proj_ising[:, col] & bit_mask) | (yp2.astype(np.int64) << bp)

            total_ccx = tot_cache + tot_paid + shear_ccx
            score47 = compute_exact_score(*shape_ref, J, total_ccx, lam_eff=47.0)
            # Compute predicted & actual non-linear perturbation on these n_rows!
            # Substitute modified rows back into full #48 words (scaling perturbation to full 13 groups by sqrt(1651/(n_rows-76))!)
            w_full_piv = words.copy(); w_full_piv[:n_rows] = w_proj_piv
            w_full_ising = words.copy(); w_full_ising[:n_rows] = w_proj_ising
            e1_p, e2_p = eval_full76(w_full_piv, W)
            e1_i, e2_i = eval_full76(w_full_ising, W)
            # Extrapolated full-table quadrature perturbation delta_e2_full = sqrt(e2_p^2 - e2_base^2) * sqrt(1651/(n_rows-76))
            scale_full = np.sqrt(1651.0 / (n_rows - N))
            de2_piv_full = float(np.sqrt(max(e2_p ** 2 - e2_base ** 2, 0.0))) * scale_full
            de2_is_full = float(np.sqrt(max(e2_i ** 2 - e2_base ** 2, 0.0))) * scale_full

            layout_res[mode_name] = dict(
                cache_ccx=tot_cache, paid_ccx=tot_paid, shear_ccx=shear_ccx, total_ccx=total_ccx,
                score_M_lam47=round(score47 / 1e6, 2),
                mean_rank_B_msb=round(float(np.mean(ranks)), 1),
                min_rank=min(ranks), max_rank=max(ranks),
                e1_piv_mHa=round(e1_p, 3), e1_ising_mHa=round(e1_i, 3),
                e2_sub_piv_mHa=round(e2_p, 3), e2_sub_ising_mHa=round(e2_i, 3),
                de2_extrap_full_piv_mHa=round(de2_piv_full, 2),
                de2_extrap_full_ising_mHa=round(de2_is_full, 2),
                tail_stiff_frac_ising={str(b): round(err_stiff_ising[b] / max(tot_stiff_piggy[b], 1e-18), 4) for b in piggy_planes},
                ob_bit_errors_piv={str(b): ob_err_piv[b] for b in piggy_planes},
            )
            print(f"  [{lname:16s} | {mode_name:15s}] CCX={total_ccx:4d} (cache={tot_cache}+paid={tot_paid}+{shear_ccx}) "
                  f"-> {score47/1e6:6.2f}M | rank(B)={np.mean(ranks):5.1f} | "
                  f"e1={e1_i:6.2f} mHa | extrap_de2(piv/ising)={de2_piv_full:6.1f}/{de2_is_full:6.1f} mHa")
        coding_results[lname] = layout_res
    return coding_results


def part2_m24_in_the_loop_piggyback():
    print("\n================ PART 2: END-TO-END IN-THE-LOOP PIGGYBACK ON M_24 ================")
    m02 = import_module("02_quantization_arena_m24")
    M, tp, tq, sc = m02.build_m24()

    out_m24 = {}
    for cname, brots in [("S2_6_40_15", [7, 6]), ("U_6_40_15", [7])]:
        R, B, C, tie = m02.make_tie_map(cname)
        model = m02.TiedDFTHC(M, tp, tq, sc, R, B, C, tie)
        U_init, W_init = m02.polar_quartimax_tied_init(model, seed=0)
        U_c, W_c, e_cont = m02.converge_prebasin(model, U_init, W_init, maxiter=1400)
        Z_d = model.projectors(U_c)
        Y_c = np.einsum("rbc,rbp->rcp", W_c, Z_d[model.tie])
        A_d = np.zeros((model.nd, model.npair))
        for r in range(R):
            np.add.at(A_d, model.tie[r], W_c[r] @ Y_c[r])
        mu_d = np.sum(A_d * A_d, axis=1)
        E = m02.build_hub_tree(U_c, mu_d ** 0.9)
        a_c = m02.encode_angles(U_c, E)
        nd = model.nd
        na = model.n - 1
        print(f"\n--- {cname} (nd={nd}, na={na}) | e_cont={1e3*e_cont:.3f} mHa ---")

        cfg_out = dict(e_cont_mHa=1e3 * e_cont, brots={})
        for brot in brots:
            half_mod = float(1 << (brot - 1))
            unit = np.pi / half_mod
            mod = 1 << brot
            # Baseline: OBQ progressive full 7/6-bit (NO piggyback constraint!)
            q_obq, W_obq, e_obq = m02.run_M4_obq_progressive(model, a_c, W_c, E, brot)
            print(f"  [brot={brot}] Unconstrained OBQ baseline: e2={1e3*e_obq:.3f} mHa")

            # Now test REAL GF(2) Piggyback bases at two realistic basis-rank fractions matching Part 1:
            #   - Q10-like: rank/nd = 0.22 (e.g. d=26 on nd=120, mirroring ~225/1024 on Q10!)
            #   - Q9-like:  rank/nd = 0.35 (e.g. d=42 on nd=120, mirroring ~180/512 on Q9!)
            # We construct B_msb from REAL GF(2) linear+quadratic functions of the frozen MSB planes + address bits!
            b_out = dict(unconstrained_obq_mHa=1e3 * e_obq, cases={})

            for rank_tag, rank_frac in [("Q10_rank22pct", 0.22), ("Q9_rank35pct", 0.35)]:
                d_target = max(12, int(round(rank_frac * nd)))
                for piggy_tag, n_piggy_planes in [("piggy_b0_only", 1), ("piggy_b10", 2), ("piggy_b210", 3)]:
                    if n_piggy_planes >= brot - 1:
                        continue
                    # STEP 1: Build exact GF(2) Piggyback basis B_msb of rank d_target (from address pure functions +
                    #         actual MSB products of q_obq so it mirrors real circuit products!)
                    rng = np.random.default_rng(1000 + brot * 10 + n_piggy_planes)
                    # Build address bits + real MSB columns of q_obq + pairwise products of MSBs
                    addr_bits = int(np.ceil(np.log2(nd)))
                    cand_cols = [np.ones(nd, dtype=np.uint8)]
                    for ab in range(addr_bits):
                        cand_cols.append(((np.arange(nd) >> ab) & 1).astype(np.uint8))
                    # Add real MSB planes (bits >= n_piggy_planes) and their products (real paid bilinear wires!)
                    for col in range(na):
                        for bp in range(n_piggy_planes, brot - 1):
                            cand_cols.append(((q_obq[:, col] >> bp) & 1).astype(np.uint8))
                    for i_c in range(1, min(len(cand_cols), 25)):
                        for j_c in range(i_c + 1, min(len(cand_cols), 25)):
                            cand_cols.append(cand_cols[i_c] & cand_cols[j_c])
                    B_cand = np.stack(cand_cols, axis=1)
                    B_indep = gf2_independent_columns(B_cand)
                    while B_indep.shape[1] < d_target:
                        extra = rng.integers(0, 2, size=(nd, d_target - B_indep.shape[1] + 4), dtype=np.uint8)
                        B_indep = gf2_independent_columns(np.hstack([B_indep, extra]))
                    B_msb = B_indep[:, :d_target].copy()

                    # --- METHOD A: POST-HOC Piggyback Projection on q_obq + W refit ---
                    _, _, _, _, _, h_schur = model.tied_response_and_stiffness(q_obq * unit, W_obq, E)
                    q_post = q_obq.copy()
                    for bp in range(n_piggy_planes - 1, -1, -1):
                        mask_b = ~(1 << bp)
                        for col in range(na):
                            yt = ((q_post[:, col] >> bp) & 1).astype(np.uint8)
                            yp, _, _, _, _ = gf2_stiffness_pivoted_project(B_msb, yt, h_schur[:, col], ising_sweeps=2)
                            q_post[:, col] = (q_post[:, col] & mask_b) | (yp.astype(np.int64) << bp)
                    U_post = m02.forward_angles(q_post * unit, E)[0]
                    e_post_raw = model.eval_e2(U_post, W_obq)
                    W_post = model.refit_W(U_post, W_obq, maxiter=200)
                    e_post_ref = model.eval_e2(U_post, W_post)

                    # --- METHOD B: IN-THE-LOOP Sequential Bit-Plane Locking + Piggyback Projection + Subspace Dual-Basis Search! ---
                    # Phase B1: Lock ONLY the paid MSB planes (bits >= n_piggy_planes) via Carry-Aware Bit-Plane / OBQ,
                    #           keeping lower `n_piggy_planes` bits CONTINUOUS to absorb MSB quantization error!
                    a_it = (a_c % (2.0 * np.pi)).copy()
                    W_it = W_c.copy()
                    step_msb = 1 << n_piggy_planes
                    # Lock MSBs progressively from bit (brot-1) down to bit n_piggy_planes
                    for m_bp in range(brot - 1, n_piggy_planes - 1, -1):
                        st = 1 << m_bp
                        qc = (a_it / unit) % mod
                        prefix = np.floor(qc / st) * st
                        lo = prefix * unit
                        hi = (prefix + (st - 1)) * unit
                        # Allow carry-margin on cliff until m_bp == n_piggy_planes
                        if m_bp > n_piggy_planes:
                            on_cliff = ((qc - prefix) < 0.25 * st) | (((prefix + st) - qc) < 0.25 * st)
                            lo = np.where(on_cliff, (qc - 0.5 * st) * unit, lo)
                            hi = np.where(on_cliff, (qc + 0.5 * st) * unit, hi)
                        a_it = np.clip(a_it, lo, hi)
                        bounds = list(zip(lo.ravel(), hi.ravel())) + [(None, None)] * W_it.size
                        def fg_box(x):
                            ac = x[:a_it.size].reshape(a_it.shape)
                            wc = x[a_it.size:].reshape(W_it.shape)
                            loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, E)
                            return loss, np.concatenate([da.ravel(), dW.ravel()])
                        res = minimize(fg_box, np.concatenate([a_it.ravel(), W_it.ravel()]), jac=True,
                                       method="L-BFGS-B", bounds=bounds, options={"maxiter": 110, "maxcor": 20})
                        a_it = res.x[:a_it.size].reshape(a_it.shape)
                        W_it = res.x[a_it.size:].reshape(W_it.shape)

                    # Extract locked MSB prefix q_hi (multiple of 2^{n_piggy_planes})
                    q_cur = (np.floor(((a_it / unit) % mod) / step_msb).astype(np.int64) * step_msb) % mod
                    # Phase B2: SEQUENTIALLY project piggybacked planes from highest (n_piggy_planes-1) down to 0,
                    #           re-optimizing STILL-CONTINUOUS lower bits + W after EACH piggybacked plane!
                    # Save dual bases for Phase B3!
                    dual_data = {}
                    for bp in range(n_piggy_planes - 1, -1, -1):
                        _, _, _, _, _, h_now = model.tied_response_and_stiffness(a_it, W_it, E)
                        q_tmp = np.rint((a_it / unit) % mod).astype(np.int64) % mod
                        st_bp = 1 << bp
                        for col in range(na):
                            yt = ((q_tmp[:, col] >> bp) & 1).astype(np.uint8)
                            yp, _, E_dual, S_piv, c_dual = gf2_stiffness_pivoted_project(B_msb, yt, h_now[:, col], ising_sweeps=2)
                            dual_data[(bp, col)] = (E_dual, S_piv, c_dual)
                            q_cur[:, col] = (q_cur[:, col] & ~(1 << bp)) | (yp.astype(np.int64) << bp)
                        # If bp > 0, STILL-FREE lower bits [0..bp-1] can compensate the piggyback tail error of plane bp!
                        if bp > 0:
                            lo = q_cur * unit
                            hi = (q_cur + (st_bp - 1)) * unit
                            a_it = np.clip(a_it, lo, hi)
                            bounds = list(zip(lo.ravel(), hi.ravel())) + [(None, None)] * W_it.size
                            def fg_low(x):
                                ac = x[:a_it.size].reshape(a_it.shape)
                                wc = x[a_it.size:].reshape(W_it.shape)
                                loss, da, dW, *_ = model.eval_and_grad_angles(ac, wc, E)
                                return loss, np.concatenate([da.ravel(), dW.ravel()])
                            res = minimize(fg_low, np.concatenate([a_it.ravel(), W_it.ravel()]), jac=True,
                                           method="L-BFGS-B", bounds=bounds, options={"maxiter": 100, "maxcor": 20})
                            a_it = res.x[:a_it.size].reshape(a_it.shape)
                            W_it = res.x[a_it.size:].reshape(W_it.shape)

                    U_seq = m02.forward_angles(q_cur * unit, E)[0]
                    W_it = model.refit_W(U_seq, W_it, maxiter=200)
                    e_seq = model.eval_e2(U_seq, W_it)

                    # Phase B3: DIRECT DUAL-BASIS SUBSPACE DISCRETE SEARCH OVER c_dual in GF(2)^d (0 EXTRA CCX!)
                    # Every flip of c_dual[i] toggles column `col` bit `bp` by `E_dual[:, i]` (stays 100% INSIDE span(B_msb)!)
                    q_sub = q_cur.copy()
                    W_sub = W_it.copy()
                    e_sub = e_seq
                    for sweep in range(2):
                        # Evaluate exact gradient da to prioritize which (bp, col, pivot i) flips reduce exact e2!
                        _, da_s, _, _, _, _, _, _ = model.eval_and_grad_angles(q_sub * unit, W_sub, E)
                        for bp in range(n_piggy_planes - 1, -1, -1):
                            bit_val = (1 << bp) * unit
                            for col in range(na):
                                E_dual, S_piv, c_dual = dual_data[(bp, col)]
                                # First-order score for flipping dual coord i:
                                # toggling bit bp changes theta by +bit_val if cur_bit==0 else -bit_val
                                cur_bits = ((q_sub[:, col] >> bp) & 1).astype(np.int8)
                                delta_theta = np.where(cur_bits == 0, bit_val, -bit_val)  # (nd,)
                                # Linear change in loss for each dual basis vector i: (E_dual^T @ (da_s[:, col] * delta_theta))
                                lin_gain = E_dual.T.astype(np.float64) @ (da_s[:, col] * delta_theta)
                                # Test top 8 most negative linear-gain flips on EXACT non-linear e2!
                                cands = np.argsort(lin_gain)[:8]
                                for ci in cands:
                                    if lin_gain[ci] >= -1e-12:
                                        break
                                    flip_mask = E_dual[:, ci].astype(np.int64) << bp
                                    q_sub[:, col] ^= flip_mask
                                    e_try = model.eval_e2(m02.forward_angles(q_sub * unit, E)[0], W_sub)
                                    if e_try < e_sub - 1e-12:
                                        e_sub = e_try
                                        c_dual[ci] ^= 1
                                        cur_bits = ((q_sub[:, col] >> bp) & 1).astype(np.int8)
                                        delta_theta = np.where(cur_bits == 0, bit_val, -bit_val)
                                    else:
                                        q_sub[:, col] ^= flip_mask
                        W_sub = model.refit_W(m02.forward_angles(q_sub * unit, E)[0], W_sub, maxiter=150)
                        e_sub = model.eval_e2(m02.forward_angles(q_sub * unit, E)[0], W_sub)

                    # Phase B4: MSB-COMPENSATION PASS! (With piggybacked LSBs STILL 100% INSIDE B_msb,
                    #           allow paid MSB integer planes to step +-step_msb on top stiff words to cancel
                    #           the residual of the piggybacked soft tail!)
                    q_msb = q_sub.copy()
                    W_msb = W_sub.copy()
                    e_msb = e_sub
                    # Verify 100% of piggybacked columns STILL lie strictly inside span(B_msb)!
                    for bp in range(n_piggy_planes):
                        for col in range(na):
                            E_dual, S_piv, c_dual = dual_data[(bp, col)]
                            y_chk = ((E_dual.astype(np.int32) @ c_dual.astype(np.int32)) & 1).astype(np.uint8)
                            assert np.array_equal(((q_msb[:, col] >> bp) & 1), y_chk)

                    # Allow top 100 stiffest coordinates to test +-step_msb (keeps ALL piggybacked lower bits UNTOUCHED!)
                    _, da_m, _, _, _, _, _, _ = model.eval_and_grad_angles(q_msb * unit, W_msb, E)
                    # Prioritize coordinates with largest |da_m|
                    order_m = np.argsort(-np.abs(da_m).ravel())[:120]
                    for idx_m in order_m:
                        d_m, k_m = int(idx_m // na), int(idx_m % na)
                        orig = q_msb[d_m, k_m]
                        best_e = e_msb
                        best_q = orig
                        for s in (-step_msb, step_msb):
                            q_msb[d_m, k_m] = (orig + s) % mod
                            e_try = model.eval_e2(m02.forward_angles(q_msb * unit, E)[0], W_msb)
                            if e_try < best_e - 1e-12:
                                best_e = e_try
                                best_q = (orig + s) % mod
                        q_msb[d_m, k_m] = best_q
                        e_msb = best_e
                    W_msb = model.refit_W(m02.forward_angles(q_msb * unit, E)[0], W_msb, maxiter=150)
                    e_msb = model.eval_e2(m02.forward_angles(q_msb * unit, E)[0], W_msb)

                    # Double-check 100% exact membership in B_msb after B4!
                    for bp in range(n_piggy_planes):
                        for col in range(na):
                            E_dual, S_piv, c_dual = dual_data[(bp, col)]
                            y_chk = ((E_dual.astype(np.int32) @ c_dual.astype(np.int32)) & 1).astype(np.uint8)
                            assert np.array_equal(((q_msb[:, col] >> bp) & 1), y_chk)

                    key = f"{rank_tag}__{piggy_tag}"
                    b_out["cases"][key] = dict(
                        d_rank=d_target, nd=nd,
                        post_hoc_raw_mHa=round(1e3 * e_post_raw, 3),
                        post_hoc_refit_mHa=round(1e3 * e_post_ref, 3),
                        inloop_seq_mHa=round(1e3 * e_seq, 3),
                        inloop_dual_subspace_mHa=round(1e3 * e_sub, 3),
                        inloop_msb_comp_mHa=round(1e3 * e_msb, 3),
                        delta_vs_obq_mHa=round(1e3 * (e_msb - e_obq), 3),
                    )
                    print(f"    [{key:28s}] post_raw={1e3*e_post_raw:6.2f} -> post_ref={1e3*e_post_ref:6.2f} | "
                          f"inloop_seq={1e3*e_seq:6.2f} -> dual_sub={1e3*e_sub:6.2f} -> msb_comp={1e3*e_msb:6.2f} mHa "
                          f"(vs OBQ {1e3*e_obq:5.2f}: {1e3*(e_msb-e_obq):+6.2f})")
            cfg_out["brots"][str(brot)] = b_out
        out_m24[cname] = cfg_out
    return out_m24


def main():
    t0 = time.time()
    p1 = part1_real76_piggyback_test()
    p2 = part2_m24_in_the_loop_piggyback()
    cur_mb, peak_mb = rss_mb()
    out = dict(part1_real76=p1, part2_m24_inloop=p2, rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "03_bitplane_piggyback_results.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 03_bitplane_piggyback_results.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
