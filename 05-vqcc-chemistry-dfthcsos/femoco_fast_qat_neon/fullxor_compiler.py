# SPDX-License-Identifier: Apache-2.0
"""100% Clean-From-Source Apache-2.0 Full-XOR Paired-Bilinear (L=16) .kmb Loader Compiler.

Properties:
  - Strictly Full-XOR: |a>|z> -> |a>|z XOR delta_k(a)> for ALL valid addresses a < A and
    ALL 2^(J*brot) arbitrary initial states |z> (zero borrowed word wires, zero Z_POW!).
  - Supports BOTH Signed Gauge (bit[brot-1] == bit[brot-2]) and Gauge A (bit[brot-1] == 0).
  - Full low (L=16) + high (H=ceil(A/16)) monomial caches fit natively inside <= 128 qubits
    for A <= 1152 (J=5, brot=7) and A <= 1092 (J=6, brot=7) with ZERO omitted monomials!
  - Uses Apache-2.0 block-partition relation/pairing search (manwithacat-tools planner_block /
    planner_shared) plus exact GF(2) CNOT-conjugated 1-Toffoli multi-output fanout and
    zero-Toffoli pure-low / pure-high corrections.
  - Includes an exhaustive bitset Full-XOR & phase checker over all 2^n addresses and random |z>.
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
MANWITHACAT = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit") if os.name == "nt" else Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/tools/dfthc-refit")
KICKMIX_DIR = (BASE / "competitors/astra_max_quantum/.deps") if os.name == "nt" else (BASE / "data/official/kickmix")
for p in (
    str(KICKMIX_DIR),
    str(BASE / "data/official/verifiers"),
    str(MANWITHACAT),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km
import planner_block as pb
import planner_shared as ps
from dfthcsos.scoreinfra.circuits import SELECTION_REGISTER, word_register
from dfthcsos.verify import QUBIT_CAP

# Default high-performing triple block partition of low monomials 1..15 (0-indexed slots 0..14)
# From Syed Asad Ali / James Barlow Apache-2.0 block partition (1,5,13 / 2,6,14 / 3,7,15 / 4,8,11 / 9,10,12):
DEFAULT_BLOCKS = [
    [0, 4, 12],
    [1, 5, 13],
    [2, 6, 14],
    [3, 7, 10],
    [8, 9, 11],
]


def _set_bits(x: int) -> list[int]:
    out = []
    while x:
        b = (x & -x).bit_length() - 1
        out.append(b)
        x &= x - 1
    return out


def mobius_1d(arr: np.ndarray) -> np.ndarray:
    """In-place GF(2) Mobius transform along axis 0 (length must be power of 2)."""
    x = np.array(arr, dtype=np.uint8, copy=True)
    n = x.shape[0]
    assert n & (n - 1) == 0
    h = 1
    while h < n:
        v = x.reshape(n // (2 * h), 2, h, *x.shape[1:])
        v[:, 1] ^= v[:, 0]
        x = v.reshape(x.shape)
        h *= 2
    return x


def eval_anf_mask_table(mask: int, n_entries: int) -> np.ndarray:
    """Evaluate a linear combination of nonzero monomials (bit i => monomial i+1) on x in 0..n_entries-1."""
    out = np.zeros(n_entries, dtype=np.uint8)
    monos = [i + 1 for i in _set_bits(mask)]
    if not monos:
        return out
    xs = np.arange(n_entries, dtype=np.int64)
    for m in monos:
        out ^= ((xs & m) == m).astype(np.uint8)
    return out


def compute_delta_anf(delta: np.ndarray, brot: int, gauge: str, lowbits: int = 4) -> np.ndarray:
    """Compute exact (L, H, m) ANF tensor of delta (A, J), with m = J*(brot-1) active bits."""
    A, J = delta.shape
    L = 1 << lowbits
    H = math.ceil(A / L)
    hb = max(1, (H - 1).bit_length())
    m = J * (brot - 1)
    bits = np.zeros((L * H, m), dtype=np.uint8)
    for j in range(J):
        for b in range(brot - 1):
            bits[:A, j * (brot - 1) + b] = ((delta[:, j] >> b) & 1).astype(np.uint8)
    truth = bits.reshape(H, L, m)
    padded = np.zeros((1 << hb, L, m), dtype=np.uint8)
    padded[:H] = truth
    # Mobius over high axis 0, then low axis 1
    c0 = mobius_1d(padded)
    c1 = np.moveaxis(mobius_1d(np.moveaxis(c0, 1, 0)), 0, 1)
    return c1[:H].transpose(1, 0, 2).copy()  # (L, H, m)


def emit_fullxor_bilinear_circuit(
    delta_in: np.ndarray,
    terms: list[tuple[int, int, int, int, int]],
    A_real: int,
    brot: int,
    J: int,
    *,
    gauge: str = "signed",  # "signed" (bit[brot-1]==bit[brot-2]) or "gauge_a" (bit[brot-1]==0)
    lowbits: int = 4,
) -> km.Circuit:
    """Emit a 100% clean Full-XOR kickmix.Circuit from paired bilinear terms (a1, b1, a2, b2, s).

    Zero word-wire borrowing, zero Z_POW, clean workspace, exact on all 2^(J*brot) initial |z>!
    """
    assert gauge in ("signed", "gauge_a")
    n_sel = (A_real - 1).bit_length()
    L = 1 << lowbits
    H = math.ceil(A_real / L)
    n_hi = n_sel - lowbits
    m = J * (brot - 1)

    # Pad delta to H*L rows (if planner already rewrote pad rows, preserve them!)
    if len(delta_in) < H * L:
        delta = np.zeros((H * L, J), dtype=np.int64)
        delta[: len(delta_in)] = delta_in
    else:
        delta = np.asarray(delta_in[: H * L], dtype=np.int64)

    # Count needed clean workspace qubits:
    # Low cache: (L - 1 - lowbits) = 11 for lowbits=4
    low_nonlin = [l for l in range(1, L) if l.bit_count() >= 2]
    # High cache: nonlinear high monomials in 1..H-1
    hi_nonlin = [h for h in range(1, H) if h.bit_count() >= 2]
    need_work = len(low_nonlin) + len(hi_nonlin) + 2  # +2 for ctrl_L, ctrl_R
    total_q = n_sel + J * brot + need_work
    if total_q > QUBIT_CAP:
        raise ValueError(f"Full-XOR cache needs {total_q} qubits > {QUBIT_CAP} (A={A_real}, H={H}, J={J}, brot={brot})")

    # Compute exact ANF of delta to get pure-low (h=0) and pure-high (l=0) baselines
    anf = compute_delta_anf(delta, brot, gauge, lowbits=lowbits)  # (L, H, m)
    pure_low_anf = anf[:, 0, :].copy()      # (L, m) -> low monomials 0..L-1
    pure_hi_anf = anf[0, 1:, :].copy()      # (H-1, m) -> high monomials 1..H-1

    # Accumulate pure-low (a1 & a2) and pure-high (b1 & b2) corrections from all paired terms!
    hb = max(1, (H - 1).bit_length())
    low_corr_truth = np.zeros((L, m), dtype=np.uint8)
    hi_corr_truth = np.zeros((1 << hb, m), dtype=np.uint8)

    # Cache mask evaluations for speed
    low_eval_cache: dict[int, np.ndarray] = {}
    hi_eval_cache: dict[int, np.ndarray] = {}
    for a1, b1, a2, b2, s_mask in terms:
        if a2 != 0 and b2 != 0:
            if a1 not in low_eval_cache:
                low_eval_cache[a1] = eval_anf_mask_table(a1, L)
            if a2 not in low_eval_cache:
                low_eval_cache[a2] = eval_anf_mask_table(a2, L)
            if b1 not in hi_eval_cache:
                hi_eval_cache[b1] = eval_anf_mask_table(b1, H)
            if b2 not in hi_eval_cache:
                hi_eval_cache[b2] = eval_anf_mask_table(b2, H)
            la = low_eval_cache[a1] & low_eval_cache[a2]
            hb_prod = hi_eval_cache[b1] & hi_eval_cache[b2]
            for o in _set_bits(s_mask):
                low_corr_truth[:, o] ^= la
                hi_corr_truth[:H, o] ^= hb_prod

    low_corr_anf = mobius_1d(low_corr_truth)          # (L, m)
    hi_corr_anf = mobius_1d(hi_corr_truth)[:H]        # (H, m)
    # Combine constant (0,0), pure low (1..L-1), pure high (1..H-1)
    const_bits = pure_low_anf[0] ^ low_corr_anf[0] ^ hi_corr_anf[0]
    final_low = pure_low_anf[1:] ^ low_corr_anf[1:]    # (L-1, m) for low mono 1..L-1
    final_hi = pure_hi_anf ^ hi_corr_anf[1:]           # (H-1, m) for high mono 1..H-1

    # Map each active output o = j*(brot-1) + b to physical word qubit(s)
    bt = km.CircuitBuilder()
    sel = list(bt.create_quantum_register(n_sel, SELECTION_REGISTER))
    words_reg = [list(bt.create_quantum_register(brot, word_register(j))) for j in range(J)]
    work = list(bt.alloc_qubits(need_work))

    out_qubits: list[list[Any]] = []
    for j in range(J):
        for b in range(brot - 1):
            qs = [words_reg[j][b]]
            if gauge == "signed" and b == brot - 2:
                qs.append(words_reg[j][brot - 1])
            out_qubits.append(qs)

    # 1. Build Low Monomial Cache (init_and -> 11 CCX)
    low_q: dict[int, Any] = {}
    for i in range(lowbits):
        low_q[1 << i] = sel[i]
    w_pos = 0
    low_alloc: list[tuple[Any, Any, Any]] = []
    for l in low_nonlin:
        lsb = l & -l
        rest = l ^ lsb
        q_anc = work[w_pos]
        w_pos += 1
        bt.init_and(low_q[rest], low_q[lsb], q_anc)
        low_q[l] = q_anc
        low_alloc.append((low_q[rest], low_q[lsb], q_anc))

    # 2. Build High Monomial Cache (init_and -> len(hi_nonlin) CCX)
    hi_q: dict[int, Any] = {}
    for i in range(n_hi):
        if (1 << i) < H:
            hi_q[1 << i] = sel[lowbits + i]
    hi_alloc: list[tuple[Any, Any, Any]] = []
    for h in hi_nonlin:
        lsb = h & -h
        rest = h ^ lsb
        q_anc = work[w_pos]
        w_pos += 1
        bt.init_and(hi_q[rest], hi_q[lsb], q_anc)
        hi_q[h] = q_anc
        hi_alloc.append((hi_q[rest], hi_q[lsb], q_anc))

    ctrl_L = work[w_pos]
    ctrl_R = work[w_pos + 1]
    assert w_pos + 2 == need_work

    # 3. Emit Paired & Single Bilinear Products using differential CX updates on (ctrl_L, ctrl_R)!
    cur_L_low, cur_L_hi = 0, 0
    cur_R_low, cur_R_hi = 0, 0

    for a1, b1, a2, b2, s_mask in terms:
        if s_mask == 0:
            continue
        tgt_L_low, tgt_L_hi = a1, b2
        tgt_R_low, tgt_R_hi = a2 if (a2 != 0 and b2 != 0) else 0, b1

        # Update ctrl_L by XORing only changed monomials!
        for i in _set_bits(cur_L_low ^ tgt_L_low):
            bt.cx(low_q[i + 1], ctrl_L)
        for h in _set_bits(cur_L_hi ^ tgt_L_hi):
            bt.cx(hi_q[h + 1], ctrl_L)
        cur_L_low, cur_L_hi = tgt_L_low, tgt_L_hi

        # Update ctrl_R by XORing only changed monomials!
        for i in _set_bits(cur_R_low ^ tgt_R_low):
            bt.cx(low_q[i + 1], ctrl_R)
        for h in _set_bits(cur_R_hi ^ tgt_R_hi):
            bt.cx(hi_q[h + 1], ctrl_R)
        cur_R_low, cur_R_hi = tgt_R_low, tgt_R_hi

        # Collect all physical target qubits for s_mask (including signed-gauge MSB copies!)
        tgts = []
        for o in _set_bits(s_mask):
            tgts.extend(out_qubits[o])
        # CNOT-conjugated 1-CCX fanout (100% Full-XOR on arbitrary |z>!)
        piv = tgts[0]
        for q_t in tgts[1:]:
            bt.cx(piv, q_t)
        bt.ccx(ctrl_L, ctrl_R, piv)
        for q_t in tgts[1:]:
            bt.cx(piv, q_t)

    # Clear ctrl_L and ctrl_R back to |0> (zero Toffolis!)
    for i in _set_bits(cur_L_low):
        bt.cx(low_q[i + 1], ctrl_L)
    for h in _set_bits(cur_L_hi):
        bt.cx(hi_q[h + 1], ctrl_L)
    for i in _set_bits(cur_R_low):
        bt.cx(low_q[i + 1], ctrl_R)
    for h in _set_bits(cur_R_hi):
        bt.cx(hi_q[h + 1], ctrl_R)

    # 4. Emit ZERO-Toffoli constant + pure-low + pure-high + correction terms!
    for o in range(m):
        if const_bits[o]:
            for q_t in out_qubits[o]:
                bt.x(q_t)
    for l_idx in range(L - 1):
        lq = low_q[l_idx + 1]
        for o in np.flatnonzero(final_low[l_idx]):
            for q_t in out_qubits[int(o)]:
                bt.cx(lq, q_t)
    for h_idx in range(H - 1):
        hq = hi_q[h_idx + 1]
        for o in np.flatnonzero(final_hi[h_idx]):
            for q_t in out_qubits[int(o)]:
                bt.cx(hq, q_t)

    # 5. Uncompute High Cache then Low Cache with del_and (HMR + CZ, ZERO Toffolis!)
    for qa, qb, qt in reversed(hi_alloc):
        bt.del_and(qa, qb, qt)
    for qa, qb, qt in reversed(low_alloc):
        bt.del_and(qa, qb, qt)

    circ = bt.finish_circuit()
    assert circ.num_qubits <= QUBIT_CAP
    return circ


def verify_fullxor_exhaustive(circ: km.Circuit, expected_delta: np.ndarray, A_real: int, J: int, brot: int) -> dict:
    """Exhaustive bitset verification over ALL A_real valid addresses + random arbitrary |z> + exact HMR phase!"""
    s_txt = str(circ)
    if "Z_POW" in s_txt:
        return {"ok": False, "err": "contains Z_POW"}
    n_sel = (A_real - 1).bit_length()
    if circ.num_qubits > QUBIT_CAP:
        return {"ok": False, "err": f"num_qubits={circ.num_qubits} > {QUBIT_CAP}"}

    # Simulate via kickmix on ALL addresses x 16 shots with random arbitrary initial word states |z>!
    sim = km.Simulator(batch_size=A_real * 16, debug_print=False, seed=20261225, counting_operations=True)
    sim.use_same_registers_as(circ)
    addrs = np.tile(np.arange(A_real, dtype=np.int64), 16)
    abits = ((addrs[None, :] >> np.arange(n_sel)[:, None]) & 1).astype(bool)
    sim.write_across_shots(circ.register_data[SELECTION_REGISTER], abits)
    rng = np.random.default_rng(999)
    init_z = [rng.integers(0, 2, size=(brot, A_real * 16), dtype=np.int8).astype(bool) for _ in range(J)]
    for j in range(J):
        sim.write_across_shots(circ.register_data[word_register(j)], init_z[j])
    sim.do(circ)
    if np.any(sim.read_phase_flipped_across_shots()):
        return {"ok": False, "err": "phase flip detected"}
    if not np.array_equal(sim.read_across_shots(circ.register_data[SELECTION_REGISTER]), abits):
        return {"ok": False, "err": "selection register modified"}
    pub = {q.id for r in [circ.register_data[SELECTION_REGISTER]] + [circ.register_data[word_register(j)] for j in range(J)] for q in r}
    work = [km.q(i) for i in range(circ.num_qubits) if i not in pub]
    if work and np.any(sim.read_across_shots(km.array(work))):
        return {"ok": False, "err": "workspace not clean"}
    for j in range(J):
        got = sim.read_across_shots(circ.register_data[word_register(j)])
        exp_d = ((expected_delta[:A_real, j][None, :] >> np.arange(brot)[:, None]) & 1).astype(bool)
        exp_j = np.tile(exp_d, (1, 16)) ^ init_z[j]
        if not np.array_equal(got, exp_j):
            return {"ok": False, "err": f"word_{j} mismatch on arbitrary |z>"}
    t_cnt = int(circ.operation_statistics().num_toffoli_like)
    return {"ok": True, "toffoli": t_cnt, "qubits": int(circ.num_qubits)}


def plan_and_emit_loader(
    delta: np.ndarray,
    A_real: int,
    brot: int,
    J: int,
    *,
    gauge: str = "signed",
    seed: int = 0,
    phase1_cap: float = 20.0,
    phase2_cap: float = 25.0,
    do_exchange: bool = False,
    blocks: list[list[int]] | None = None,
) -> tuple[km.Circuit, dict]:
    """Plan one ANGLE_k loader using Apache-2.0 block-partition pairing and emit clean Full-XOR .kmb!"""
    blocks = blocks or DEFAULT_BLOCKS
    rng = random.Random(seed)
    P = ps.SharedPlanner(delta, A_real, (), brot=brot, lowbits=4, pad_free=True, coded_block=False, backend="python")
    P.setup(blocks)
    n1, rels, sp, pr = pb.admit_perfect(
        P, rng, check_from=10, pool=48, patience=10, trials=3, max_fails=3, cpu_cap=phase1_cap
    )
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
    assert chk["ok"], f"Full-XOR verification failed: {chk}"
    info = {
        "products": len(terms),
        "pairs": len(pairs),
        "singles": len(singles),
        "relations": len(rels2),
        "toffoli": chk["toffoli"],
        "qubits": chk["qubits"],
    }
    return circ, info


def compile_fullxor_family(
    words_all: np.ndarray,
    brot: int,
    J: int,
    *,
    gauge: str = "signed",
    seed: int = 0,
    phase1_cap: float = 15.0,
    phase2_cap: float = 20.0,
    do_exchange: bool = False,
) -> tuple[list[km.Circuit], dict]:
    """Compile the full ANGLE_0 .. ANGLE_{K-1} Full-XOR circuit family!"""
    A, n_ang = words_all.shape
    K = math.ceil(n_ang / J)
    padded = np.zeros((A, K * J), dtype=np.int64)
    padded[:, :n_ang] = words_all
    batches = padded.reshape(A, K, J).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]

    circuits = []
    per_k = []
    t_sum = 0
    max_q = 0
    t0 = time.time()
    for k in range(K):
        tk = time.time()
        circ, info = plan_and_emit_loader(
            deltas[k], A, brot, J, gauge=gauge, seed=seed + k * 17,
            phase1_cap=phase1_cap, phase2_cap=phase2_cap, do_exchange=do_exchange,
        )
        circuits.append(circ)
        info["k"] = k
        info["sec"] = round(time.time() - tk, 2)
        per_k.append(info)
        t_sum += info["toffoli"]
        max_q = max(max_q, info["qubits"])
        print(
            f"  [FULL-XOR k={k:2d}/{K}] T={info['toffoli']:3d} (prod={info['products']:3d}, rels={info['relations']:3d}) "
            f"Q={info['qubits']:3d} ({info['sec']:.1f}s) [PASS 16x arbitrary |z>]",
            flush=True,
        )
    summary = {
        "A": A, "brot": brot, "J": J, "K": K, "gauge": gauge,
        "toffoli_per_pass": t_sum, "toffoli_2pass": 2 * t_sum,
        "max_qubits": max_q, "total_sec": round(time.time() - t0, 1),
        "per_k": per_k,
    }
    return circuits, summary
