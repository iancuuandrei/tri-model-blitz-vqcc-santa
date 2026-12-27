# SPDX-License-Identifier: Apache-2.0
"""Python ctypes wrapper for libfemoco_fast.so (C++20/AVX-512 FeMoCo discrete Givens solver)."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_V3 = HERE / "libfemoco_fast_v3.dll"
_V2 = HERE / "libfemoco_fast_v2.dll"
LIB_PATH = (
    _V3 if (os.name == "nt" and _V3.exists())
    else (_V2 if (os.name == "nt" and _V2.exists())
          else (HERE / ("libfemoco_fast.dll" if os.name == "nt" else "libfemoco_fast.so")))
)

_LIB = None


def _get_lib() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if os.name == "nt":
        for d in (r"C:\Strawberry\c\bin", str(HERE)):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
    lib = C.CDLL(str(LIB_PATH))

    i64_p = C.POINTER(C.c_int64)
    i32_p = C.POINTER(C.c_int32)
    f64_p = C.POINTER(C.c_double)

    lib.femoco_create.argtypes = [C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, i64_p, f64_p]
    lib.femoco_create.restype = C.c_void_p

    lib.femoco_destroy.argtypes = [C.c_void_p]
    lib.femoco_destroy.restype = None

    lib.femoco_set_state.argtypes = [C.c_void_p, i32_p, f64_p]
    lib.femoco_set_state.restype = None

    lib.femoco_set_w.argtypes = [C.c_void_p, f64_p]
    lib.femoco_set_w.restype = None

    lib.femoco_get_state.argtypes = [C.c_void_p, i32_p, f64_p, f64_p]
    lib.femoco_get_state.restype = None

    lib.femoco_get_error2.argtypes = [C.c_void_p]
    lib.femoco_get_error2.restype = C.c_double

    lib.femoco_exact_resync_error2.argtypes = [C.c_void_p]
    lib.femoco_exact_resync_error2.restype = C.c_double

    lib.femoco_eval_single_flip.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_int]
    lib.femoco_eval_single_flip.restype = C.c_double

    lib.femoco_sweep_2body.argtypes = [
        C.c_void_p, C.c_int, C.c_double, C.c_int, C.c_int, C.c_double, C.c_uint64, i64_p, i64_p
    ]
    lib.femoco_sweep_2body.restype = C.c_double

    lib.femoco_optimize_1body.argtypes = [
        i64_p, C.c_int, C.c_int, f64_p, f64_p, i32_p, f64_p, C.c_int, C.c_int, C.c_int, i64_p
    ]
    lib.femoco_optimize_1body.restype = C.c_double

    lib.femoco_decode_batch.argtypes = [i64_p, C.c_int, C.c_int, i32_p, f64_p]
    lib.femoco_decode_batch.restype = None

    lib.femoco_get_edge_nnz.argtypes = [C.c_void_p, i32_p]
    lib.femoco_get_edge_nnz.restype = None

    lib.femoco_price_bitplane_batch.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, f64_p, i32_p]
    lib.femoco_price_bitplane_batch.restype = None

    lib.femoco_sweep_2body_stepped.argtypes = [C.c_void_p, i32_p, C.c_int, C.c_uint64, i64_p, i64_p]
    lib.femoco_sweep_2body_stepped.restype = C.c_double

    lib.femoco_set_1body_state.argtypes = [C.c_void_p, f64_p, f64_p, f64_p, C.c_double, C.c_double]
    lib.femoco_set_1body_state.restype = None

    lib.femoco_sweep_2body_joint.argtypes = [
        C.c_void_p, i32_p, C.c_int, C.c_double, C.c_double, C.c_double, C.c_double,
        C.c_uint64, i64_p, i64_p,
    ]
    lib.femoco_sweep_2body_joint.restype = C.c_double

    lib.femoco_price_bitplane_fast.argtypes = [
        C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_double, C.c_double, f64_p, i32_p,
    ]
    lib.femoco_price_bitplane_fast.restype = None

    _LIB = lib
    return lib


class FemocoFastSolver:
    """High-performance C++20/AVX-512 discrete brot=7 Givens solver for FeMoCo (N=76)."""

    def __init__(
        self,
        R: int,
        B: int,
        C_dim: int,
        tree_edges: np.ndarray,
        G_target: np.ndarray,
        *,
        brot: int = 7,
        gauge_mode: int = 2,  # 0=free, 1=gauge_a [0..63], 2=signed (bit6==bit5)
        num_threads: int = 3,
    ):
        self.lib = _get_lib()
        self.R, self.B, self.C = int(R), int(B), int(C_dim)
        self.brot = int(brot)
        self.gauge_mode = int(gauge_mode)
        self.edges = np.ascontiguousarray(tree_edges, dtype=np.int64)
        self.G_target = np.ascontiguousarray(G_target, dtype=np.float64)
        assert self.edges.shape == (75, 2)
        assert self.G_target.shape == (2926, 2926)
        self._handle = self.lib.femoco_create(
            self.R,
            self.B,
            self.C,
            self.brot,
            self.gauge_mode,
            min(3, max(1, int(num_threads))),
            self.edges.ctypes.data_as(C.POINTER(C.c_int64)),
            self.G_target.ctypes.data_as(C.POINTER(C.c_double)),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.femoco_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def set_state(self, words2: np.ndarray, w: np.ndarray) -> None:
        w2 = np.ascontiguousarray(words2.reshape(self.R, self.B, 75), dtype=np.int32)
        ww = np.ascontiguousarray(w.reshape(self.R, self.B, self.C), dtype=np.float64)
        self.lib.femoco_set_state(
            self._handle,
            w2.ctypes.data_as(C.POINTER(C.c_int32)),
            ww.ctypes.data_as(C.POINTER(C.c_double)),
        )

    def set_w(self, w: np.ndarray) -> None:
        ww = np.ascontiguousarray(w.reshape(self.R, self.B, self.C), dtype=np.float64)
        self.lib.femoco_set_w(self._handle, ww.ctypes.data_as(C.POINTER(C.c_double)))

    def get_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w2 = np.empty((self.R, self.B, 75), dtype=np.int32)
        ww = np.empty((self.R, self.B, self.C), dtype=np.float64)
        uu = np.empty((self.R, self.B, 76), dtype=np.float64)
        self.lib.femoco_get_state(
            self._handle,
            w2.ctypes.data_as(C.POINTER(C.c_int32)),
            ww.ctypes.data_as(C.POINTER(C.c_double)),
            uu.ctypes.data_as(C.POINTER(C.c_double)),
        )
        return w2, ww, uu

    def error2(self) -> float:
        return float(self.lib.femoco_get_error2(self._handle))

    def exact_resync_error2(self) -> float:
        return float(self.lib.femoco_exact_resync_error2(self._handle))

    def eval_single_flip(self, r: int, b: int, t: int, cand_w: int) -> float:
        return float(self.lib.femoco_eval_single_flip(self._handle, int(r), int(b), int(t), int(cand_w)))

    def edge_nnz(self) -> np.ndarray:
        out = np.empty(75, dtype=np.int32)
        self.lib.femoco_get_edge_nnz(self._handle, out.ctypes.data_as(C.POINTER(C.c_int32)))
        return out

    def sweep_2body(
        self,
        *,
        radius: int = 1,
        temp: float = 0.0,
        max_edge_nnz: int = 3000,
        w_steps: int = 0,
        lsb_zero_reg: float = 0.0,
        seed: int = 0,
    ) -> dict[str, float | int]:
        n_evals = C.c_int64(0)
        n_acc = C.c_int64(0)
        df2 = float(
            self.lib.femoco_sweep_2body(
                self._handle,
                int(radius),
                float(temp),
                int(max_edge_nnz),
                int(w_steps),
                float(lsb_zero_reg),
                C.c_uint64(seed),
                C.byref(n_evals),
                C.byref(n_acc),
            )
        )
        return {
            "delta_frob2": df2,
            "evals": int(n_evals.value),
            "accepted": int(n_acc.value),
            "error2": self.error2(),
        }

    def price_bitplane_batch(self, col_start: int, col_end: int, bit_b: int) -> tuple[np.ndarray, np.ndarray]:
        """Blazing C++20 OpenMP exact pricing of bit_b flips for ALL R*B 2-body rows across cols [col_start, col_end)."""
        RB = self.R * self.B
        ncols = int(col_end - col_start)
        costs = np.empty((RB, ncols), dtype=np.float64)
        alts = np.empty((RB, ncols), dtype=np.int32)
        self.lib.femoco_price_bitplane_batch(
            self._handle,
            int(col_start),
            int(col_end),
            int(bit_b),
            costs.ctypes.data_as(C.POINTER(C.c_double)),
            alts.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        return costs, alts

    def sweep_2body_stepped(
        self, col_step: np.ndarray, *, radius_mult: int = 1, seed: int = 0
    ) -> dict[str, float | int]:
        """Parity-preserving C++20 discrete CD: column t moves ONLY by ±k*col_step[t] (preserves lower bits!)."""
        cs = np.ascontiguousarray(col_step, dtype=np.int32)
        assert cs.shape == (75,)
        n_evals = C.c_int64(0)
        n_acc = C.c_int64(0)
        e2 = float(
            self.lib.femoco_sweep_2body_stepped(
                self._handle,
                cs.ctypes.data_as(C.POINTER(C.c_int32)),
                int(radius_mult),
                C.c_uint64(seed),
                C.byref(n_evals),
                C.byref(n_acc),
            )
        )
        return {"error2": e2, "evals": int(n_evals.value), "accepted": int(n_acc.value)}

    def set_1body_state(
        self,
        w: np.ndarray,
        W: np.ndarray,
        h1_prime: np.ndarray,
        u1: np.ndarray,
    ) -> dict[str, float]:
        """Compute exact Hellmann-Feynman 1-body + Lambda/E_gap coupling vectors and upload to C++20!"""
        from scipy.optimize import linear_sum_assignment
        ev, V = np.linalg.eigh(h1_prime)  # V columns are exact eigenvectors
        u1_n = u1 / np.linalg.norm(u1, axis=1, keepdims=True)
        ov = np.abs(u1_n @ V)
        qi, ii = linear_sum_assignment(-ov)
        ev_m = np.empty_like(ev)
        ev_m[qi] = ev[ii]
        V_m = np.empty_like(V)
        V_m[:, qi] = V[:, ii]
        h1_qrom = np.einsum("j,jp,jq->pq", ev_m, u1_n, u1_n, optimize=True)
        R1 = h1_qrom - h1_prime
        cur_e1sq = float(np.sum(R1 * R1))
        cur_lam_h1 = float(np.sum(np.abs(ev)))
        # Exact Hellmann-Feynman gradient: 2 * (R1 - sum_j (u1_j^T R1 u1_j) * v_j v_j^T)
        uRu = np.einsum("jp,pq,jq->j", u1_n, R1, u1_n, optimize=True)
        G_e1 = 2.0 * (R1 - np.einsum("j,pj,qj->pq", uRu, V_m, V_m, optimize=True))
        # Exact Lambda == E_gap gradient per unit (beta * d): -P_sgn = -sum_j sgn(ev_j) v_j v_j^T
        G_lam = -np.einsum("j,pj,qj->pq", np.sign(ev), V, V, optimize=True)
        rr, cc = np.tril_indices(76)
        sc = np.where(rr == cc, 1.0, np.sqrt(2.0))
        g_e1_v = np.ascontiguousarray(G_e1[rr, cc] * sc, dtype=np.float64)
        g_lam_v = np.ascontiguousarray(G_lam[rr, cc] * sc, dtype=np.float64)
        beta_rb = np.ascontiguousarray(np.einsum("rc,rbc->rb", W, w, optimize=True).reshape(-1), dtype=np.float64)
        self.lib.femoco_set_1body_state(
            self._handle,
            beta_rb.ctypes.data_as(C.POINTER(C.c_double)),
            g_e1_v.ctypes.data_as(C.POINTER(C.c_double)),
            g_lam_v.ctypes.data_as(C.POINTER(C.c_double)),
            float(cur_e1sq),
            float(cur_lam_h1),
        )
        return {"error1": float(np.sqrt(max(0.0, cur_e1sq))), "lam_h1": cur_lam_h1}

    def sweep_2body_joint(
        self,
        col_step: np.ndarray,
        *,
        radius_mult: int = 1,
        w_e1: float = 0.05,
        w_lam: float = 0.0,
        w_gap_pen: float = 0.0,
        e1sq_cap: float = 0.0,
        seed: int = 0,
    ) -> dict[str, float | int]:
        """Exact O(nnz) joint (e2^2, e1^2, Lambda, E_gap) discrete CD sweep!"""
        cs = np.ascontiguousarray(col_step, dtype=np.int32)
        assert cs.shape == (75,)
        n_evals = C.c_int64(0)
        n_acc = C.c_int64(0)
        e2 = float(
            self.lib.femoco_sweep_2body_joint(
                self._handle,
                cs.ctypes.data_as(C.POINTER(C.c_int32)),
                int(radius_mult),
                float(w_e1),
                float(w_lam),
                float(w_gap_pen),
                float(e1sq_cap),
                C.c_uint64(seed),
                C.byref(n_evals),
                C.byref(n_acc),
            )
        )
        return {"error2": e2, "evals": int(n_evals.value), "accepted": int(n_acc.value)}

    def price_bitplane_fast(
        self, col_start: int, col_end: int, bit_b: int, *, w_e1: float = 0.0, w_lam: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blazing <1s OpenMP bitplane pricer across ALL R*B rows x [col_start, col_end)."""
        RB = self.R * self.B
        ncols = int(col_end - col_start)
        costs = np.empty((RB, ncols), dtype=np.float64)
        alts = np.empty((RB, ncols), dtype=np.int32)
        self.lib.femoco_price_bitplane_fast(
            self._handle,
            int(col_start),
            int(col_end),
            int(bit_b),
            float(w_e1),
            float(w_lam),
            costs.ctypes.data_as(C.POINTER(C.c_double)),
            alts.ctypes.data_as(C.POINTER(C.c_int32)),
        )
        return costs, alts


def optimize_1body_fast(
    tree_edges: np.ndarray,
    h1_prime: np.ndarray,
    ev: np.ndarray,
    words1_init: np.ndarray,
    *,
    brot: int = 7,
    gauge_mode: int = 2,
    n_sweeps: int = 8,
    exhaustive: bool = True,
    do_pair_flips: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    lib = _get_lib()
    edges = np.ascontiguousarray(tree_edges, dtype=np.int64)
    h1p = np.ascontiguousarray(h1_prime, dtype=np.float64)
    evs = np.ascontiguousarray(ev, dtype=np.float64)
    w1 = np.ascontiguousarray(words1_init, dtype=np.int32).copy()
    u1 = np.empty((76, 76), dtype=np.float64)
    n_ev = C.c_int64(0)
    err1 = float(
        lib.femoco_optimize_1body(
            edges.ctypes.data_as(C.POINTER(C.c_int64)),
            int(brot),
            int(gauge_mode),
            h1p.ctypes.data_as(C.POINTER(C.c_double)),
            evs.ctypes.data_as(C.POINTER(C.c_double)),
            w1.ctypes.data_as(C.POINTER(C.c_int32)),
            u1.ctypes.data_as(C.POINTER(C.c_double)),
            int(n_sweeps),
            1 if exhaustive else 0,
            1 if do_pair_flips else 0,
            C.byref(n_ev),
        )
    )
    return w1, u1, err1, int(n_ev.value)


def decode_batch_fast(tree_edges: np.ndarray, words: np.ndarray, brot: int = 7) -> np.ndarray:
    lib = _get_lib()
    edges = np.ascontiguousarray(tree_edges, dtype=np.int64)
    w = np.ascontiguousarray(words, dtype=np.int32)
    A = int(w.shape[0])
    out = np.empty((A, 76), dtype=np.float64)
    lib.femoco_decode_batch(
        edges.ctypes.data_as(C.POINTER(C.c_int64)),
        int(brot),
        A,
        w.ctypes.data_as(C.POINTER(C.c_int32)),
        out.ctypes.data_as(C.POINTER(C.c_double)),
    )
    return out


def balanced_depth7_tree(perm: np.ndarray | None = None) -> np.ndarray:
    """Balanced depth-7 binary spanning tree rooted at orbital 0 (max depth 7, 44 leaf edges!)."""
    if perm is None:
        perm = np.arange(76, dtype=np.int64)
    perm = np.asarray(perm, dtype=np.int64)
    assert perm.shape == (76,) and perm[0] == 0
    edges = []
    for span in (1, 2, 4, 8, 16, 32, 64):
        for a in range(min(span, 76 - span)):
            edges.append((int(perm[a]), int(perm[a + span])))
    return np.asarray(edges, dtype=np.int64)
