#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the complete Q=35 m=7 inverse-square-root circuit:
  - Emits invsqrt_wide35.kmx and invsqrt_wide35.kmb (peak = 35 qubits).
  - Applies simplify + width-35 affine_erase + width-35 clifford.reduce_circuit.
  - Verifies via independent audit_cost.count and multi-seed K.Sim!
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, re, json, time, hashlib, argparse
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
SRC_DIR = OUT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "vendor"))
sys.path.insert(0, str(OUT_DIR))

import core, norm_root, invsqrt_fc_narrow as NW, audit_cost, binary
from build import simplify
from prefix import solve
from logic import plain
from oracle import config, words
import wide35_blocks as W35


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def affine_erase_find_w(lines, width=35):
    """Width-parameterized affine_erase.find (identical algorithm to council58/skip)."""
    n = 3133452
    x = np.r_[
        np.arange(1, 1025),
        np.linspace(1025, n, 6144, dtype=np.int64),
        np.random.default_rng(180).integers(1, n + 1, 6144),
        [4**j + d for j in range(1, 11) for d in (-1, 0, 1)],
    ]
    x = np.r_[x[x <= n], 521286]
    packed = lambda arr: int.from_bytes(np.packbits(arr.astype(np.uint8)), "little")
    one = packed(np.ones(len(x)))
    w = [packed((x >> i) & 1) for i in range(width)]
    enabled = []; commands = {}; inverted = set()
    for i, line in enumerate(lines):
        t = line.split(); op = t[0]
        if op == "BIT_INVERT": inverted.symmetric_difference_update([t[-1]]); continue
        if op == "PUSH_CONDITION": enabled.append(t[-1] in inverted); continue
        if op == "POP_CONDITION": enabled.pop(); continue
        if not all(enabled) or "if" in t: continue
        q = [int(e[1:]) for e in t[1:] if e.startswith("q")]
        if op == "X": w[q[0]] ^= one
        elif op == "CX": w[q[1]] ^= w[q[0]]
        elif op == "HMR": w[q[0]] = 0
        elif op == "SWAP": w[q[0]], w[q[1]] = w[q[1]], w[q[0]]
        elif op in ("CCX", "CSWAP"):
            a, b, z = q
            if op == "CSWAP": w[b] ^= w[z]
            prod = w[a] & w[b]
            w[z] ^= prod
            basis = w[:]; basis[z] = 0; basis.append(one)
            for name, test in [("linear", prod), ("erase", w[z])]:
                sol = solve(basis, test)
                if sol is not None:
                    taps = [k for k in range(width + 1) if (sol >> k) & 1]
                    commands[i] = (name, taps, line)
                    break
            if op == "CSWAP": w[b] ^= w[z]
    return commands


def affine_erase_rewrite_w(lines, commands, width=35):
    bit = 1 + max(int(u) for s in lines for u in re.findall(r"\bb(\d+)", s))
    out = []
    for i, line in enumerate(lines):
        if i not in commands:
            out.append(line); continue
        kind, taps, expected = commands[i]
        assert line == expected
        op, a, b, t = line.split()
        if op == "CSWAP": out.append(f"CX {t} {b}")
        if kind == "erase":
            out.extend([f"HMR {t} b{bit}", f"CZ {a} {b} if b{bit}"])
            for q in taps: out.append(f"NEG if b{bit}" if q == width else f"Z q{q} if b{bit}")
            bit += 1
        for q in taps: out.append(f"X {t}" if q == width else f"CX q{q} {t}")
        if op == "CSWAP": out.append(f"CX {t} {b}")
    return out


def clifford_reduce_w(lines, width=35):
    """Width-parameterized clifford.reduce_circuit."""
    N = width; CONST = 1 << N
    def bits_gen(v):
        while v:
            t = v & -v; yield t.bit_length() - 1; v ^= t
    def operands(t): return [int(w[1:]) for w in t[1:] if w.startswith("q")]
    def cross(p, a, b):
        for i in bits_gen(a):
            for j in bits_gen(b):
                q = tuple(k for k in sorted({i, j}) if k != N)
                p.symmetric_difference_update([q])
    def window(block):
        x = [1 << i for i in range(N)]
        affine = []; terms = []; directions = []
        for s in block:
            t = s.split(); op = t[0]; q = operands(t)
            if op == "X": x[q[0]] ^= CONST
            elif op == "CX":
                a, b = q; x[b] ^= x[a]
                for k, d in enumerate(directions):
                    if (d >> a) & 1: directions[k] ^= 1 << b
            elif op == "CCX":
                a, b, c_w = q
                if any(d & ((1 << a) | (1 << b)) for d in directions): return None
                terms.append((x[a], x[b])); directions.append(1 << c_w)
                continue
            else: return None
            affine.append(s)
        if len(set(directions)) != 1: return None
        d = directions[0]
        for s in reversed(affine):
            if s.startswith("CX "):
                a, b = operands(s.split())
                if (d >> a) & 1: d ^= 1 << b
        pivot = next(bits_gen(d))
        if any((v & d).bit_count() % 2 for z in terms for v in z): return None
        p = set()
        for a, b in terms: cross(p, a & ~(1 << pivot), b & ~(1 << pivot))
        t_c = core.Tape(N)
        for i in bits_gen(d ^ (1 << pivot)): t_c.cx(pivot, i)
        plain(t_c, pivot, list(range(N)), sorted(p))
        for i in bits_gen(d ^ (1 << pivot)): t_c.cx(pivot, i)
        if t_c.toffolis() >= len(terms): return None
        ans = core.K.kmx_text(t_c, list(range(22))).splitlines()[23:] + affine
        return ans, len(terms) - t_c.toffolis()

    out = []; matches = []; k = 0
    while k < len(lines):
        s = lines[k]
        if s.startswith("CCX ") and " if " not in s:
            ends = []
            for j in range(k + 1, min(k + 121, len(lines))):
                y = lines[j]
                if not y.startswith(("CX ", "X ", "CCX ")) or " if " in y: break
                if y.startswith("CCX "):
                    ends.append(j + 1)
                    if len(ends) >= 4: break
            for j in reversed(ends):
                r = window(lines[k:j])
                if r:
                    block, save = r
                    matches.append([k, j, save])
                    out += block; k = j
                    break
            else:
                out.append(s); k += 1
        else:
            out.append(s); k += 1

    # cancel_phases
    live = {}; out2 = []; removed = 0
    for s in out:
        t = s.split(); op = t[0]
        if op in ("Z", "CZ", "NEG"):
            if op == "CZ": t[1:3] = sorted(t[1:3])
            key = tuple(t)
            if key in live:
                out2[live.pop(key)] = None; removed += 2; continue
            live[key] = len(out2)
        elif op in ("X", "CX", "CCX", "SWAP", "CSWAP"):
            targets = ["q" + str(i) for i in operands(t)[-2 if op.endswith("SWAP") else -1:]]
            live = {k2: v2 for k2, v2 in live.items() if not set(targets).intersection(k2)}
        elif op != "Z_POW":
            live.clear()
        out2.append(s)
    return [s for s in out2 if s], dict(
        rank_reductions=matches, products_saved=sum(x[-1] for x in matches), signs_cancelled=removed
    )


def make_wide35(coeff):
    orig_erase = norm_root._erase_excess_P
    orig_np = NW.narrow_path
    norm_root._erase_excess_P = W35.erase_excess_P_q35
    NW.narrow_path = W35._narrow_path_opt
    NW.plan.cache_clear()
    try:
        c = core.Tape(35)
        c.variant = "root"
        X = list(range(22))
        c.tag("NORM"); F = norm_root.st_norm(c, X)
        c.tag("ROOT"); W35.st_root_q35(c, X, 7)
        c.tag("CENTRE"); W35.st_centre_q35(c, X, 7)
        d, v = X[:15], X[15:]
        D = W35.div1_q35_opt(c, d, v)
        F = W35.saturate_q35(c, F, D, v)
        P = W35.div2_q35_opt(c, D, v)
        U = W35.h1_q35_fast(c, P)
        reg = W35.mainstage_q35(c, U, v, F, coeff)
        undo = c.rev(c.ops)
        ledger = W35.endpoint_q35(c, F, v, reg, coeff)
        stages = c.summary()
        c.ops.extend(undo)
        assert c.peak <= 35, f"Peak exceeded 35: {c.peak}"
        return c, dict(variant="root", stages=stages, endpoint=ledger, estimate=c.toffolis_exp())
    finally:
        norm_root._erase_excess_P = orig_erase
        NW.narrow_path = orig_np
        NW.plan.cache_clear()


def sample_verify(c, coeff, seeds=(42, 1337, 2026), n_rand=5000):
    from router import observable
    from exception import offset
    edge = np.array(
        [4**j + d for j in range(1, 11) for d in (-1, 0, 1) if 1 <= 4**j + d <= 3133452]
        + [521286, 183, 732, 3171, 3133452],
        dtype=np.int64,
    )
    x = np.unique(np.r_[np.arange(1, 1025, dtype=np.int64), edge,
                        np.random.default_rng(42).integers(1, 3133453, n_rand, dtype=np.int64)])
    k, q, p, u, y, _ = words(x, "root")
    w = observable(y, k)
    expected = np.zeros(len(x), np.uint64)
    for i in range(36):
        delta = coeff["delta"][i] if i < 33 else 0
        expected += np.uint64(1 << (28 + i)) * ((w >> i) & 1).astype(np.uint64)
        if i < 33:
            expected += np.asarray(((w >> i) & 1) * delta, dtype=np.uint64)
    expected += np.uint64(coeff["bias"] % (1 << 64))
    expected += offset(x).astype(np.uint64) << 61

    for sd in seeds:
        s = core.K.Sim(len(x), 35, seed=sd)
        s.set_word(range(22), x)
        start = s.q.copy()
        s.fire = []
        s.run(c.ops)
        q_err = int(np.sum(s.q != start))
        scr_err = int(np.sum(s.q[22:]))
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        ph_err = int(np.count_nonzero(diff))
        print(f"  [K.Sim seed={sd}] n={len(x)}, q_err={q_err}, scr_err={scr_err}, ph_err={ph_err}, rots={len(s.fire)}", flush=True)
        if ph_err:
            idx = np.flatnonzero(diff)[:8]
            print("    sample phase diffs:", [(int(x[i]), int(k[i]), int(diff[i])) for i in idx])
        assert q_err == 0 and scr_err == 0 and ph_err == 0, f"K.Sim failed on seed {sd}!"
    return len(x)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--n-rand", type=int, default=5000)
    args = ap.parse_args()

    coeff = config("root")
    coeff.setdefault("complement", False)
    print("=== Building complete Q=35 m=7 circuit (invsqrt_wide35) ===", flush=True)
    c, data = make_wide35(coeff)
    print(f"Built raw Tape(35): peak={c.peak}, raw estimate={data['estimate']:.4f} T ({time.time()-t0:.2f}s)", flush=True)
    print(f"\n{'Stage':<12} {'Pk':>3} | {'Fwd':>8} {'Rev':>8} {'Total':>8}")
    print("-" * 46)
    tot_raw = 0.0
    for nm, _, pk, fwd, rev in data["stages"]:
        tot = fwd + rev; tot_raw += tot
        print(f"{nm:<12} {pk:>3} | {fwd:>8.3f} {rev:>8.3f} {tot:>8.3f}")
    print("-" * 46)
    print(f"{'RAW TOTAL':<12} {c.peak:>3} | {'':>8} {'':>8} {tot_raw:>8.3f}")
    print("END breakdown:", {k: round(v, 3) for k, v in data["endpoint"].items()}, flush=True)

    if not args.skip_sample:
        print("\n=== Running multi-seed K.Sim verification ===", flush=True)
        sample_verify(c, coeff, seeds=(42, 1337, 2026), n_rand=args.n_rand)

    print("\n=== Emitting KMX + simplify + affine_erase(35) + clifford(35) + KMB ===", flush=True)
    kmx_raw = core.K.kmx_text(c, list(range(22)))
    lines = kmx_raw.splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = affine_erase_find_w(lines, width=35)
    lines = affine_erase_rewrite_w(lines, hits, width=35)
    lines, quad_info = clifford_reduce_w(lines, width=35)
    print(f"  Post-passes: affine_rewrites={len(hits)}, quadratic={quad_info}", flush=True)

    kmx_path = OUT_DIR / "invsqrt_wide35.kmx"
    kmb_path = OUT_DIR / "invsqrt_wide35.kmb"
    kmx_text = "\n".join(lines) + "\n"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")
    kmb_bytes = binary.encode(kmx_text)
    kmb_path.write_bytes(kmb_bytes)

    aud = audit_cost.count(kmx_path)
    # Exact phase charge for council58/skip (same 33 arbitrary observables + 1 direct T, margin=38669880)
    import math
    margin = coeff["margin"]
    r_arb = aud["phases"]["arbitrary"]
    eps = math.pi * margin / (2**64) / r_arb
    rot_eq = r_arb * (0.56 * math.log2(1 / eps) + 5.3) / 4
    dir_t = aud["phases"]["direct_t"] / 4.0
    tot_t = aud["expected"] + rot_eq + dir_t
    score35 = 35 * tot_t

    print(f"\n=== AUDIT SUMMARY (Q=35 m=7 invsqrt_wide35) ===", flush=True)
    print(f"  Peak qubits        : {c.peak}", flush=True)
    print(f"  Operations         : {len(lines) - 23}", flush=True)
    print(f"  Expected Toffolis  : {aud['expected']:.4f} T (static={aud['static']})", flush=True)
    print(f"  Phase charge       : {rot_eq + dir_t:.6f} T (rot={rot_eq:.6f} + direct_t={dir_t:.2f})", flush=True)
    print(f"  Total T / Q=35     : {tot_t:.6f} T  =>  EXPECTED SCORE = {score35:.2f}", flush=True)
    print(f"  KMX SHA-256        : {sha(kmx_path)}", flush=True)
    print(f"  KMB SHA-256        : {sha(kmb_path)} ({len(kmb_bytes)} bytes)", flush=True)
    print(f"  Total build time   : {time.time()-t0:.2f}s", flush=True)

    meta = dict(
        peak=c.peak,
        raw_estimate=data["estimate"],
        stages=data["stages"],
        endpoint=data["endpoint"],
        affine_rewrites=len(hits),
        quadratic=quad_info,
        audit=aud,
        rotation_equivalents=rot_eq,
        direct_t_equiv=dir_t,
        expected_score_q35=score35,
        kmx_sha256=sha(kmx_path),
        kmb_sha256=sha(kmb_path),
        kmb_bytes=len(kmb_bytes),
    )
    (OUT_DIR / "build_wide35_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
