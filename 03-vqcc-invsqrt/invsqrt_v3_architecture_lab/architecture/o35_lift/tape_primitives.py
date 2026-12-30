# SPDX-License-Identifier: Apache-2.0
"""Core wire-agnostic primitives and verification harness on council58 core.Tape (Q <= 35)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(ROOT / "neon58_short"))

os.environ.setdefault(
    "QHDL_SCRIPTS",
    "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts",
)

import core
import audit_cost
from branches import proof_batch, B

# Affine Boolean function bitmask over qubits 0..34 plus bit 35 = constant 1.
CONST = 1 << 35

def wbit(q):
    return 1 << int(q)

def mask_vars(m):
    return [q for q in range(35) if (m >> q) & 1]

def apply_lin(c, target, mask, cond=None):
    """XOR affine function `mask` into `target` (target must not be in mask)."""
    assert not ((mask >> target) & 1), f"target {target} in mask {mask_vars(mask)}"
    if mask & CONST:
        c.x(target, cond)
    for q in mask_vars(mask):
        c.cx(q, target, cond)

def pay_lin(c, mask, cond):
    """Apply phase (-1)^(cond * mask)."""
    if mask & CONST:
        c.neg(cond)
    for q in mask_vars(mask):
        c.z(q, cond)

def _eval_pair(c, mA, mB, fn):
    """Evaluate 2-input gate fn(x, y) on linearly independent non-constant affine masks mA, mB."""
    cA = bool(mA & CONST)
    cB = bool(mB & CONST)
    vA = set(mask_vars(mA))
    vB = set(mask_vars(mB))
    assert vA and vB and vA != vB, f"degenerate pair: vA={vA}, vB={vB}"
    if vA - vB:
        i = min(vA - vB)
        j = min(vB)
    else:
        j = min(vB - vA)
        i = min(vA)
    seq = [(q, i) for q in sorted(vA - {i})] + [(q, j) for q in sorted(vB - {j})]
    for u, v in seq:
        c.cx(u, v)
    if cA:
        c.x(i)
    if cB:
        c.x(j)
    fn(i, j)
    if cB:
        c.x(j)
    if cA:
        c.x(i)
    for u, v in reversed(seq):
        c.cx(u, v)

def compute_prod(c, mA, mB, out=None, cond=None):
    """Compute (mA & mB) into clean zero wire `out` (allocating if None). Handles degenerate masks cleanly."""
    if out is None:
        out = c.alloc()[0]
    vA = mA & ~CONST
    vB = mB & ~CONST
    if vA == 0:
        if mA & CONST:
            apply_lin(c, out, mB, cond=cond)
        return out
    if vB == 0:
        if mB & CONST:
            apply_lin(c, out, mA, cond=cond)
        return out
    if vA == vB:
        if mA == mB:
            apply_lin(c, out, mA, cond=cond)
        return out
    if cond is None:
        _eval_pair(c, mA, mB, lambda x, y: c.and_compute(x, y, out))
    else:
        _eval_pair(c, mA, mB, lambda x, y: c.cand_compute(x, y, out, cond))
    return out

def xor_prod(c, mA, mB, target, cond=None):
    """XOR (mA & mB) into dirty wire `target` using CCX (target must not be in mA or mB)."""
    assert not ((mA >> target) & 1) and not ((mB >> target) & 1)
    vA = mA & ~CONST
    vB = mB & ~CONST
    if vA == 0:
        if mA & CONST:
            apply_lin(c, target, mB, cond=cond)
        return
    if vB == 0:
        if mB & CONST:
            apply_lin(c, target, mA, cond=cond)
        return
    if vA == vB:
        if mA == mB:
            apply_lin(c, target, mA, cond=cond)
        return
    assert cond is None
    _eval_pair(c, mA, mB, lambda x, y: c.ccx(x, y, target))

def erase_prod(c, mA, mB, out, free=True, cond=None):
    """Erase product (mA & mB) from wire `out` (0 ANDs)."""
    vA = mA & ~CONST
    vB = mB & ~CONST
    if vA == 0 or vB == 0 or vA == vB:
        if vA == 0 and (mA & CONST):
            apply_lin(c, out, mB, cond=cond)
        elif vB == 0 and (mB & CONST):
            apply_lin(c, out, mA, cond=cond)
        elif vA == vB and mA == mB:
            apply_lin(c, out, mA, cond=cond)
        if free:
            c.free_([out])
        return
    if cond is None:
        _eval_pair(c, mA, mB, lambda x, y: c.and_erase(x, y, out, free=False))
    else:
        _eval_pair(c, mA, mB, lambda x, y: c.cand_erase(x, y, out, cond))
    if free:
        c.free_([out])

def pay_prod(c, mA, mB, cond):
    """Apply phase (-1)^(cond * mA * mB) (0 ANDs)."""
    vA = mA & ~CONST
    vB = mB & ~CONST
    if vA == 0:
        if mA & CONST:
            pay_lin(c, mB, cond)
        return
    if vB == 0:
        if mB & CONST:
            pay_lin(c, mA, cond)
        return
    if vA == vB:
        if mA == mB:
            pay_lin(c, mA, cond)
        return
    _eval_pair(c, mA, mB, lambda x, y: c.cz(x, y, cond))

def compute_maj(c, a, b, d, out=None, cond=None):
    """Compute maj(a, b, d) = d ^ ((a^d) & (b^d)) into clean wire `out` (1 AND)."""
    if out is None:
        out = c.alloc()[0]
    compute_prod(c, a ^ d, b ^ d, out, cond=cond)
    apply_lin(c, out, d, cond=cond)
    return out

def xor_maj(c, a, b, d, target):
    """XOR maj(a, b, d) into dirty wire `target` (1 CCX)."""
    xor_prod(c, a ^ d, b ^ d, target)
    apply_lin(c, target, d)

def erase_maj(c, a, b, d, out, free=True, cond=None):
    """Erase maj(a, b, d) from wire `out` (0 ANDs)."""
    apply_lin(c, out, d, cond=cond)
    erase_prod(c, a ^ d, b ^ d, out, free=free, cond=cond)

def pay_maj(c, a, b, d, cond):
    """Apply phase (-1)^(cond * maj(a, b, d)) (0 ANDs)."""
    pay_lin(c, d, cond)
    pay_prod(c, a ^ d, b ^ d, cond)

def pay_prod3(c, mA, mB, mC, cond):
    """Apply phase (-1)^(cond * mA * mB * mC) using at most 1 CCZ (0.5 expected ANDs, 0 clean wires)."""
    # Handle constant or linearly dependent masks!
    rows = [mA, mB, mC]
    for i in range(3):
        if (rows[i] & ~CONST) == 0:
            if rows[i] & CONST:
                others = [rows[j] for j in range(3) if j != i]
                pay_prod(c, others[0], others[1], cond)
            return
    # Check linear dependence over GF(2) on variable parts
    v0, v1, v2 = mA & ~CONST, mB & ~CONST, mC & ~CONST
    if v0 == v1:
        if mA == mB:
            pay_prod(c, mA, mC, cond)
        return
    if v0 == v2:
        if mA == mC:
            pay_prod(c, mA, mB, cond)
        return
    if v1 == v2:
        if mB == mC:
            pay_prod(c, mA, mB, cond)
        return
    if (v0 ^ v1) == v2:
        # mC = mA ^ mB ^ k:
        #   if mC == mA ^ mB: mA * mB * (mA ^ mB) == 0!
        #   if mC == mA ^ mB ^ 1: mA * mB * (1 ^ mA ^ mB) == mA * mB!
        if mC == (mA ^ mB ^ CONST):
            pay_prod(c, mA, mB, cond)
        return

    cA, cB, cC = bool(mA & CONST), bool(mB & CONST), bool(mC & CONST)
    vA, vB, vC = set(mask_vars(mA)), set(mask_vars(mB)), set(mask_vars(mC))
    all_v = sorted(vA | vB | vC)
    vrows = [v0, v1, v2]
    pivs = []
    basis = {}
    for q in all_v:
        col = (((vrows[0] >> q) & 1) | (((vrows[1] >> q) & 1) << 1) | (((vrows[2] >> q) & 1) << 2))
        x = col
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                basis[b] = x
                pivs.append(q)
                break
            x ^= basis[b]
        if len(pivs) == 3:
            break
    assert len(pivs) == 3
    tgt = [(((vrows[r] >> pivs[0]) & 1) | (((vrows[r] >> pivs[1]) & 1) << 1) | (((vrows[r] >> pivs[2]) & 1) << 2)) for r in range(3)]
    mat = tgt[:]
    inv_ops = []
    for col in range(3):
        piv_r = next(r for r in range(col, 3) if (mat[r] >> col) & 1)
        if piv_r != col:
            mat[col], mat[piv_r] = mat[piv_r], mat[col]
            inv_ops.append(("SWAP", pivs[col], pivs[piv_r]))
        for r in range(3):
            if r != col and ((mat[r] >> col) & 1):
                mat[r] ^= mat[col]
                inv_ops.append(("CX", pivs[col], pivs[r]))
    fwd_ops = list(reversed(inv_ops))
    piv_set = set(pivs)
    non_piv_ops = []
    for r in range(3):
        for q in sorted(mask_vars(vrows[r])):
            if q not in piv_set:
                non_piv_ops.append(("CX", q, pivs[r]))
    seq = fwd_ops + non_piv_ops
    def run_seq(ops):
        for op in ops:
            if op[0] == "CX":
                c.cx(op[1], op[2])
            else:
                c.swap(op[1], op[2])
    run_seq(seq)
    if cA: c.x(pivs[0])
    if cB: c.x(pivs[1])
    if cC: c.x(pivs[2])
    c.ccz(pivs[0], pivs[1], pivs[2], cond)
    if cC: c.x(pivs[2])
    if cB: c.x(pivs[1])
    if cA: c.x(pivs[0])
    run_seq(list(reversed(seq)))

def pay_lin_x_maj(c, Lmask, a, b, d, cond):
    """Apply phase (-1)^(cond * Lmask * maj(a, b, d)) using 1 CZ + 1 CCZ (0.5 expected ANDs, 0 clean wires)."""
    pay_prod(c, Lmask, d, cond)
    pay_prod3(c, Lmask, a ^ d, b ^ d, cond)

def clean_inc(c, tgt, cin):
    """Add single bit `cin` into register `tgt` (n bits, mod 2^n) with ZERO HMR debts when len(c.free) >= n-2.
    Costs exact (n - 1) Toffolis (0 ghosts!).
    """
    n = len(tgt)
    assert cin is not None and cin not in tgt
    if n == 1:
        c.cx(cin, tgt[0])
        return
    if n == 2:
        c.ccx(cin, tgt[0], tgt[1])
        c.cx(cin, tgt[0])
        return
    assert len(c.free) >= n - 2, f"need {n-2} clean wires for zero-debt inc of width {n}, have {len(c.free)}"
    carries = [cin]
    for i in range(n - 2):
        w = c.alloc()[0]
        c.and_compute(carries[-1], tgt[i], w)
        carries.append(w)
    c.ccx(carries[-1], tgt[n - 2], tgt[n - 1])
    c.cx(carries[-1], tgt[n - 2])
    for i in range(n - 3, -1, -1):
        w = carries.pop()
        c.and_erase(carries[-1], tgt[i], w)
        c.cx(carries[-1], tgt[i])

def clean_dec(c, tgt, cin):
    """Subtract single bit `cin` from register `tgt` (mod 2^n) with ZERO HMR debts when len(c.free) >= n-2.
    Costs exact (n - 1) Toffolis!
    """
    c.flip(tgt)
    clean_inc(c, tgt, cin)
    c.flip(tgt)

def clean_add_in_place(c, src, tgt, cin=None):
    """Add `src + cin` into `tgt` (mod 2^n) with ZERO HMR debts when C >= L = max(0, n - 2 - free_prefix)."""
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    L = max(0, n - 2 - core.NW.free_prefix(src, n, cin))
    C = len(c.free)
    if L == 0:
        core.NW.fwd(c, src, tgt, cin)
    elif core.NW.plan(L, C)[0] is not None:
        core.NW.game_add(c, src, tgt, cin, {}, C)
    else:
        core.NW.hybrid_add(c, src, tgt, cin, {}, C)

def clean_sub_in_place(c, src, tgt, cin=None):
    """Compute tgt -= (src + cin) mod 2^n with ZERO HMR debts:
    Note ~(~tgt + src + cin) = tgt - src - cin (exact two's complement!).
    Wait: check! ~tgt = -1 - tgt -> ~tgt + src + cin = -1 - (tgt - src - cin) -> ~(...) = tgt - src - cin!
    """
    c.flip(tgt)
    clean_add_in_place(c, src, tgt, cin)
    c.flip(tgt)

def add_const_masks_in_place(c, bit_masks, tgt, cin_mask=0):
    """Add an n-bit integer given as affine masks `bit_masks[0..n-1]` (+ optional 1-bit `cin_mask`)
    into dirty register `tgt[0..n-1]` with ZERO HMR debts (needs len(c.free) >= n - 2).
    Costs exact (n - 1) Toffolis (or fewer when low masks are zero)!
    Wait: `bit_masks` must NOT reference any wire in `tgt`!
    """
    n = len(tgt)
    for m in bit_masks:
        for w in tgt:
            assert not ((m >> w) & 1), f"tgt wire {w} appears in src mask!"
    if n == 1:
        apply_lin(c, tgt[0], bit_masks[0] ^ cin_mask)
        return
    # Compute carries c_1..c_{n-1} using compute_maj, update tgt[n-1], then uncompute carries top-down updating tgt[i]!
    # Carry c_0 = cin_mask (affine mask).
    carries = [cin_mask]
    allocs = []
    for i in range(n - 1):
        cm = carries[-1]
        am = bit_masks[i]
        bm = wbit(tgt[i])
        if i < n - 2:
            if cm == 0 and am == 0:
                carries.append(0)
            elif cm == CONST and am == CONST:
                carries.append(CONST)
            elif cm == 0 and am == CONST:
                carries.append(bm)
            elif cm == CONST and am == 0:
                carries.append(bm)
            else:
                w = compute_maj(c, am, bm, cm)
                carries.append(wbit(w))
                allocs.append((i, am, bm, cm, w))
        else:
            # Top carry into tgt[n-1]:
            if cm == 0 and am == 0:
                pass
            elif cm == CONST and am == CONST:
                c.x(tgt[n - 1])
            elif cm == 0 and am == CONST:
                c.cx(tgt[i], tgt[n - 1])
            elif cm == CONST and am == 0:
                c.cx(tgt[i], tgt[n - 1])
            else:
                xor_maj(c, am, bm, cm, tgt[n - 1])
    # Update top bit tgt[n-1] with bit_masks[n-1]:
    apply_lin(c, tgt[n - 1], bit_masks[n - 1])
    # Update tgt[n-2] and uncompute carries top-down!
    # For i = n-2 down to 0:
    #   Wait: if carries[i+1] was an alias of tgt[i], we must update tgt[i] AFTER carries[i+1] is no longer needed!
    #   Since we go top-down i = n-2 .. 0, carries[i+1] is ALREADY erased/consumed before we touch tgt[i]!
    alloc_map = {i: (am, bm, cm, w) for (i, am, bm, cm, w) in allocs}
    for i in range(n - 2, -1, -1):
        if i in alloc_map:
            am, bm, cm, w = alloc_map[i]
            erase_maj(c, am, bm, cm, w)
        apply_lin(c, tgt[i], bit_masks[i] ^ carries[i])

def sub_const_masks_in_place(c, bit_masks, tgt, cin_mask=0):
    """Subtract affine-mask integer `bit_masks + cin_mask` from `tgt` mod 2^n (ZERO debts!)."""
    c.flip(tgt)
    add_const_masks_in_place(c, bit_masks, tgt, cin_mask)
    c.flip(tgt)

def emit_and_verify_kmx(c, kmx_path, x_wires, init_rows_fn, n_total, batch_size=262144, label="BLOCK"):
    """Emit roundtrip KMX (`c.ops + c.rev(c.ops)`), audit with audit_cost.count,
    and run exact QHDL BitSim + branches.proof_batch symbolic HMR proof over all rows!
    """
    kmx_path = Path(kmx_path)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    # Emit roundtrip KMX (`c.ops + c.rev(c.ops)`), keeping c.nbits so KMX never reuses bit IDs!
    c_rt = core.Tape(c.cap)
    c_rt.nbits = c.nbits
    c_rt.ops = fwd_ops + rev_ops
    text = core.K.kmx_text(c_rt, list(x_wires))
    kmx_path.write_text(text)

    # Audit forward, reverse, and full roundtrip!
    c_fwd = core.Tape(c.cap); c_fwd.nbits = c.nbits; c_fwd.ops = fwd_ops
    c_rev = core.Tape(c.cap); c_rev.nbits = c.nbits; c_rev.ops = rev_ops
    tmp_fwd = kmx_path.with_suffix(".fwd.kmx")
    tmp_fwd.write_text(core.K.kmx_text(c_fwd, list(x_wires)))
    cost_rt = audit_cost.count(kmx_path)
    cost_fwd = audit_cost.count(tmp_fwd)
    tmp_fwd.unlink()

    # Run branches.proof_batch across ALL n_total rows!
    t0 = time.perf_counter()
    agg = None
    for lo in range(0, n_total, batch_size):
        hi = min(lo + batch_size, n_total)
        rows = init_rows_fn(lo, hi)
        rep = proof_batch(kmx_path, rows, {})
        if agg is None:
            agg = dict(rep)
        else:
            assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"]
            agg["domain"] += rep["domain"]
    dt = time.perf_counter() - t0
    assert agg["domain"] == n_total and agg["residual_signs"] == 0
    print(f"[{label}] KMX VERIFIED! peak={c.peak}, fwd_exp={cost_fwd['expected']:.4f} T, "
          f"rev_exp={cost_rt['expected'] - cost_fwd['expected']:.4f} T, "
          f"TOTAL_exp={cost_rt['expected']:.4f} T (static={cost_rt['static']}), "
          f"proof_batch: domain={agg['domain']}, residual_signs={agg['residual_signs']}, "
          f"measurements={agg['measurements']} ({dt:.1f}s)", flush=True)
    return dict(
        peak=c.peak,
        fwd_expected=cost_fwd["expected"],
        rev_expected=cost_rt["expected"] - cost_fwd["expected"],
        total_expected=cost_rt["expected"],
        total_static=cost_rt["static"],
        audit=cost_rt,
        proof=agg,
    )
