# SPDX-License-Identifier: Apache-2.0
"""Affine Bit-0 Coded-LSB Full-XOR Compiler + Exact Bit-0 Block Optimizer.

Uses manwithacat-tools Apache-2.0 `planner_shared.py` (structural annihilator + shared
relations + coded-LSB block) combined with our 100% clean-from-source Full-XOR bilinear
emitter (`emit_fullxor_bilinear_circuit`, zero word-wire borrowing, zero Z_POW!).
"""
from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit") if os.name == "nt" else Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
KICKMIX_DIR = (BASE / "competitors/astra_max_quantum/.deps") if os.name == "nt" else (BASE / "data/official/kickmix")
for p in (str(KICKMIX_DIR), str(BASE / "data/official/verifiers"), str(MANWITHACAT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import planner_block as pb
import planner_shared as ps
from fullxor_compiler import (
    DEFAULT_BLOCKS,
    emit_fullxor_bilinear_circuit,
    verify_fullxor_exhaustive,
)

# All 32 affine boolean functions on 4 bits (l in 0..15): shape (32, 16) uint8
AFFINE_4BIT = np.zeros((32, 16), dtype=np.uint8)
for _pat in range(32):
    _c0 = _pat & 1
    _lin = _pat >> 1
    for _l in range(16):
        AFFINE_4BIT[_pat, _l] = (_c0 ^ ((_l & _lin).bit_count() & 1))


def make_affine_bit0_mask(A: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random bit-0 pattern that is affine on every 16-row block."""
    H = math.ceil(A / 16)
    pats = rng.integers(0, 32, size=H)
    bits = AFFINE_4BIT[pats].reshape(-1)[:A]
    return bits


def project_column_affine_bit0(
    words_col: np.ndarray,
    flip_costs: np.ndarray,
    best_alt: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Given current words_col (A,) and per-row (flip_costs, best_alt) for toggling bit-0,
    find the EXACT globally minimum-cost affine-on-16-blocks bit-0 projection!"""
    A = len(words_col)
    H = math.ceil(A / 16)
    out = words_col.copy()
    tot_cost = 0.0
    tot_flips = 0
    for h in range(H):
        lo = 16 * h
        hi = min(A, lo + 16)
        m = hi - lo
        cur_b0 = (words_col[lo:hi] & 1).astype(np.uint8)
        costs_h = flip_costs[lo:hi]
        # Score all 32 affine functions simultaneously: (32, m) != (1, m)
        mismatch = (AFFINE_4BIT[:, :m] != cur_b0[None, :]).astype(np.float64)
        scores = mismatch @ costs_h
        best_p = int(np.argmin(scores))
        tot_cost += float(scores[best_p])
        flips = np.flatnonzero(AFFINE_4BIT[best_p, :m] != cur_b0)
        for l in flips:
            out[lo + int(l)] = best_alt[lo + int(l)]
            tot_flips += 1
    return out, tot_cost, tot_flips


def plan_and_emit_coded_loader(
    delta: np.ndarray,
    A_real: int,
    brot: int,
    J: int,
    coded_words: Sequence[int] = (),
    *,
    gauge: str = "signed",
    seed: int = 0,
    search_parts: int = 24,
    phase2_cap: float = 20.0,
    do_exchange: bool = False,
) -> tuple[object, dict]:
    """Plan one ANGLE_k loader with coded_words (affine bit-0) using planner_shared + clean Full-XOR emitter!"""
    coded_words = tuple(sorted(int(j) for j in coded_words))
    # Pad delta to multiple of 16 rows with AFFINE continuation on coded bit-0 so padded rows satisfy trivial rels!
    H = math.ceil(A_real / 16)
    d_pad = np.zeros((16 * H, J), dtype=np.int64)
    d_pad[:A_real] = delta[:A_real]
    if A_real % 16 != 0 and coded_words:
        lo = 16 * (H - 1)
        m = A_real - lo
        for j in coded_words:
            b0 = (d_pad[lo:A_real, j] & 1).astype(np.uint8)
            # Find matching affine function on 0..m-1 and extend to m..15!
            matched = np.flatnonzero(np.all(AFFINE_4BIT[:, :m] == b0[None, :], axis=1))
            assert len(matched) > 0, f"word {j} bit-0 is NOT affine on last partial block!"
            pat = AFFINE_4BIT[int(matched[0])]
            for l in range(m, 16):
                if pat[l]:
                    d_pad[lo + l, j] |= 1

    if not coded_words:
        # Generic uncoded loader
        rng = random.Random(seed)
        P = ps.SharedPlanner(d_pad, A_real, (), brot=brot, lowbits=4, pad_free=True, coded_block=False, backend="python")
        P.setup(DEFAULT_BLOCKS)
        n1, rels, sp, pr = pb.admit_perfect(
            P, rng, check_from=10, pool=48, patience=10, trials=3, max_fails=3, cpu_cap=phase2_cap
        )
        n2, rels2, pr2 = ps.admit_shared(
            P, rels, sp, pr, rng, protect=16, pool=48, patience=10, max_fails=3, cpu_cap=phase2_cap, aug="quotient"
        )
    else:
        # Coded-LSB structural + shared relation planner (Apache-2.0 planner_shared!)
        rng = random.Random(seed)
        P = ps.SharedPlanner(
            d_pad, A_real, coded_words, brot=brot, lowbits=4, pad_free=True, coded_block=True,
            singles_forms="any", backend="python",
        )
        # Search best triple partitions on structural plan!
        best_struct = None
        for idx_p in range(search_parts):
            blocks = DEFAULT_BLOCKS if idx_p == 0 else ps.random_triples(P.L, rng, size=3, spread_singles=True)
            res = ps.structural(P, blocks, rng, trials=2, struct_drop=0)
            if res is not None:
                prod_cnt, rels, sp, pr = res
                if best_struct is None or prod_cnt < best_struct[0]:
                    best_struct = (prod_cnt, blocks, rels, sp, pr)
        assert best_struct is not None, "No feasible structural partition found!"
        _, best_blocks, rels, sp, pr = best_struct
        P.setup(best_blocks)
        n2, rels2, pr2 = ps.admit_shared(
            P, rels, sp, pr, rng, protect=16, pool=48, patience=10, max_fails=3, cpu_cap=phase2_cap, aug="quotient"
        )
        if do_exchange:
            ex = ps.exchange(P, rels2, pr2, rng, cpu_cap=phase2_cap)
            if ex["best"][0] <= n2:
                n2, rels2, pr2 = ex["best"]

    pairs, singles = pr2
    rows, d_rewritten, changes = P.complete(rels2)
    terms = P.terms(rows, pairs, singles)
    circ = emit_fullxor_bilinear_circuit(d_rewritten, terms, A_real, brot, J, gauge=gauge, lowbits=4)
    chk = verify_fullxor_exhaustive(circ, delta, A_real, J, brot)
    assert chk["ok"], f"Full-XOR coded verification failed: {chk}"
    info = {
        "coded_words": list(coded_words),
        "products": len(terms),
        "pairs": len(pairs),
        "singles": len(singles),
        "relations": len(rels2),
        "toffoli": chk["toffoli"],
        "qubits": chk["qubits"],
    }
    return circ, info


if __name__ == "__main__":
    # Quick benchmark of coded-LSB Full-XOR Toffoli counts on A=1092 and A=965!
    rng = np.random.default_rng(123)
    for A, J, cws in [
        (1092, 5, (0, 1, 2, 3, 4)),
        (1092, 5, (0, 1, 2)),
        (1092, 6, (0, 1, 2, 3, 4, 5)),
        (965,  5, (0, 1, 2, 3, 4)),
        (965,  6, (0, 1, 2, 3, 4, 5)),
    ]:
        s = rng.integers(-32, 32, size=(A, J), dtype=np.int64)
        delta = np.where(s >= 0, s, s + 128)
        for j in cws:
            b0 = make_affine_bit0_mask(A, rng)
            delta[:, j] = (delta[:, j] & ~1) | b0
        t0 = time.time()
        circ, info = plan_and_emit_coded_loader(
            delta, A, 7, J, coded_words=cws, gauge="signed", seed=0, search_parts=12, phase2_cap=10.0
        )
        K = math.ceil(75 / J)
        print(
            f"[CODED A={A:4d} J={J} cw={len(cws)}] OK! T={info['toffoli']:3d} "
            f"(prod={info['products']:3d}, rels={info['relations']:3d}) Q={info['qubits']:3d} "
            f"({time.time()-t0:.1f}s) | 2-pass proj={2*K*info['toffoli']}",
            flush=True,
        )
