# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated (RTX 5050 CuPy/PyTorch/NVRTC) deep FWHT annihilator search for 3|8.
Fixes k=0 by folding bit6^bit5 (l0*h0, l1*h0) in ANF monomial basis (12 zero cells, dim(B)=61 < 64)
and pushes d=18 -> d=20..22 using start=13 + 22..24-bit GPU FWHT!"""
import os, sys, time, json, ctypes, subprocess
import numpy as np
import torch
from pathlib import Path
from random import Random

W6 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m\wave6_strict")
sys.path.insert(0, str(W6 / "src47"))
from synth import wordcols, bits, perp, span, add, solve

# 7x7 GF(2) Mobius transform: point values l=1..7 <-> ANF monomials m=1..7 (bit0=l0, bit1=l1, bit2=l2)
# Point l (1..7) evaluates monomial m (1..7) to 1 iff (l & m) == m.
# Wait: for l=0, every non-constant monomial is 0!
# Row h has f(l) = val(h,l) ^ val(h,0) for l=1..7.
# Its ANF coeff c_m = XOR_{l subset m, l!=0} f(l).
# Check: sum_{m=1..7} c_m * [m subset l] = f(l) for all l=1..7!
# Let's build the 7x7 matrix M_anf[m-1, l-1] = 1 iff (l & m) == l (i.e. l subseteq m).
ANF_MAT = [sum((1 << (l - 1)) for l in range(1, 8) if (l & m) == l) for m in range(1, 8)]
# Inverse: INV_ANF[l-1, m-1] = 1 iff (m & l) == m (i.e. m subseteq l).
INV_ANF = [sum((1 << (m - 1)) for m in range(1, 8) if (m & l) == m) for l in range(1, 8)]

def to_anf7(x7):
    out = 0
    for m in range(7):
        if (x7 & ANF_MAT[m]).bit_count() & 1:
            out |= 1 << m
    return out

def from_anf7(a7):
    out = 0
    for l in range(7):
        if (a7 & INV_ANF[l]).bit_count() & 1:
            out |= 1 << l
    return out

for x in range(128):
    assert from_anf7(to_anf7(x)) == x

def make_38_system(w, k, include_k0_wires=False, use_anf=False):
    W = w[:, 5*k:5*k+5] ^ (w[:, 5*(k-1):5*k] if k else 0)
    all_t = wordcols(W)
    T = [v for i, v in enumerate(all_t) if i % 7 < 6]
    if include_k0_wires and k == 0:
        T.append(all_t[7*3 + 6] ^ all_t[7*3 + 5])  # l0*h0
        T.append(all_t[7*4 + 6] ^ all_t[7*4 + 5])  # l1*h0
    nout = len(T)
    rows = []
    for h in range(1, 153):
        r = [(t ^ (t >> (h*8))) & 255 for t in T]
        if use_anf:
            vals = [to_anf7((x >> 1) ^ (127 * (x & 1))) for x in r]
        else:
            vals = [(x >> 1) ^ (127 * (x & 1)) for x in r]
        rows.append(sum(v << (j*7) for j, v in enumerate(vals)))
    or_all = 0
    for r in rows[:-1]:
        or_all |= r
    zero_cells = [c for c in range(7*nout) if not ((or_all >> c) & 1)]
    zeromask = [0] * 7
    for c in zero_cells:
        j, l = divmod(c, 7)
        zeromask[l] |= 1 << j
    extra_z = [1 << c for c in zero_cells]
    B = perp(rows[:-1] + extra_z, 7*nout)
    p = [sum(((v >> (7*j + i)) & 1) << j for j in range(nout)) for i in range(7) for v in B]
    inp = f"{nout} {len(B)} " + " ".join(map(str, zeromask)) + " " + " ".join(map(str, p)) + "\n"
    return rows, nout, len(B), len(zero_cells), inp.encode()

def gpu_fwht_inplace(h: torch.Tensor):
    """Exact in-place Walsh-Hadamard transform on int32 GPU tensor of length 2^B."""
    n = h.numel()
    # Reshape-based vectorized butterflies in PyTorch CUDA!
    step = 1
    while step < n:
        v = h.view(-1, 2, step)
        a = v[:, 0, :].clone()
        b = v[:, 1, :]
        v[:, 0, :] = a + b
        v[:, 1, :] = a - b
        step *= 2
    return h

def test_gpu_fwht_speed():
    dev = torch.device("cuda")
    for B in (20, 22, 23):
        h = torch.randint(-10, 10, (1 << B,), dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gpu_fwht_inplace(h)
        torch.cuda.synchronize()
        print(f"GPU FWHT B={B} (N={1<<B:,}): {(time.perf_counter()-t0)*1000:.2f} ms", flush=True)

if __name__ == "__main__":
    test_gpu_fwht_speed()
    w = np.load(W6 / "guarded.npz")["angle_words"]
    exe = str(W6 / "src38" / "relation_deep.exe")
    # Quick test: k=0 WITH ANF (dim B=61, active=212!) at target_d=19,20 with start=13,14!
    for k, inc, anf, start, td, bits0, trials in [
        (0, True, True, 14, 19, 20, 8),
        (0, True, True, 14, 20, 20, 8),
        (0, True, True, 13, 20, 20, 4),
        (1, False, False, 13, 19, 20, 4),
        (1, False, False, 13, 20, 20, 4),
    ]:
        rows, nout, dimB, nzero, inp = make_38_system(w, k, inc, anf)
        t0 = time.time()
        proc = subprocess.run([exe, str(trials), str(bits0), str(start), str(td), "1337", "80"], input=inp, capture_output=True)
        dt = time.time() - t0
        hits = proc.stdout.decode().splitlines()
        errs = proc.stderr.decode().splitlines()
        print(f"k={k} inc={inc} anf={anf} active={7*nout-nzero} dimB={dimB} start={start} td={td}: {dt:.1f}s hits={len(hits)}", flush=True)
        for e in errs[:4]:
            print("  err:", e, flush=True)
        for line in hits[:3]:
            parts = line.split("PTS")
            pts_raw = list(map(int, parts[1].split()))
            ps = [(a, b, sum(1<<(7*j) for j in bits(c)), c) for a, b, c in zip(pts_raw[::3], pts_raw[1::3], pts_raw[2::3])]
            rk = len(span([v*fan for a,b,fan,c in ps for v in (a,b)]))
            need = 7*nout - nzero - td
            print(f"  HIT: {parts[0].strip()} n_pts={len(ps)} rank={rk}/{need} (planes={need//2})", flush=True)
