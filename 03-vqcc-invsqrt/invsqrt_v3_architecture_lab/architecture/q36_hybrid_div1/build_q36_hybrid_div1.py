# SPDX-License-Identifier: Apache-2.0
"""Build, audit, and exhaustively 3,133,452-input verify the closed Q = 36, m = 7
inverse square root circuit combining:
  - `front_start_opt` (NORM + ROOT + CENTRE = 182.75 T, read-only from q36_back_end)
  - `div1_hyb.div1_hyb_k5(cm='s', dc=15)` (316.50 T, -3.50 T vs q36_front_mid, -4.00 T vs skip!)
  - Side-effect-free `saturate_hyb` (FOLD_K = 9.00 T using custom verified masks)
  - `div2_m7_opt.div2_opt` (243.00 T, read-only from q36_front_mid, 0 affine_erase)
  - `five_lift_m7_opt.h1_opt` (119.00 T, read-only from q36_front_mid)
  - `main_opt_q36.mainstage_opt` (r160 0-T taps + configurable BM_TAIL j3_mode/j6_low)
  - `endpoint_hyb` (`skip_recode` + `endpoint_opt.unscale_opt` + `router_opt.route_opt(keep_alias=True)`)

Strict guarantees:
  - Lowered ONLY with exact algebraic `simplify` + `clifford.reduce_circuit` (ZERO `affine_erase`!).
  - Exact fraction-free Bareiss rational angles (ZERO serialized floating-point angles).
  - Runs ALL 5 mandatory verifications:
      1. Independent `audit_cost.count(output/invsqrt.kmx)` (Q=36, <=4 arb phase wires, stage audit).
      2. 6-seed randomized-HMR `K.Sim` (x=1..2048 + WITNESS + 4,096 random -> 0 qubit/scratch/phase errors).
      3. Exhaustive ALL 3,133,452-input QHDL `BitSim` + 6-seed random-HMR `BitSim`.
      4. Exhaustive ALL 2^3 = 8 `BIT_INVERT` branches x ALL 3,133,452 inputs via `branches.proof_batch`.
      5. Kickmix v2 `.kmb` header + full lossless KMX <-> KMB byte-exact roundtrip!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from fractions import Fraction
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP_ROOT = ARCH / "council58" / "skip"
FRONT_MID = ARCH / "q36_front_mid"
BACK_END = ARCH / "q36_back_end"
ROUTER_OPT = ARCH / "router_opt"
M7D = ARCH / "q35_m7_div12"
QHDL_SCRIPTS = Path(
    os.environ.get(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
)
os.environ["QHDL_SCRIPTS"] = str(QHDL_SCRIPTS)
os.environ["QHDL_INVSQRT_REF_CACHE"] = str(SKIP_ROOT / "tmp" / "reference.npz")

for _p in (HERE, M7D, ROUTER_OPT, FRONT_MID, BACK_END, SKIP_ROOT, SKIP_ROOT / "vendor", QHDL_SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

from core import Tape, K, ONE  # noqa: E402
from scale import (  # noqa: E402
    CODE,
    _fi_from_masks,
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    retire,
    project,
    drop,
)
from folded import correction  # noqa: E402
from endpoint import recode as skip_recode  # noqa: E402
from angles import solve as bareiss_solve  # noqa: E402
from build import simplify  # noqa: E402
from binary import encode as kmb_encode, TYPES as KMB_TYPES  # noqa: E402
import clifford  # noqa: E402
import audit_cost  # noqa: E402
import branches  # noqa: E402
import qhdl_bitsim as B  # noqa: E402
from numeric import reference  # noqa: E402
from exception import offset  # noqa: E402

import front_start_opt  # noqa: E402
import div1_hyb  # noqa: E402
import div2_m7_opt  # noqa: E402
import five_lift_m7_opt  # noqa: E402
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import router_opt  # noqa: E402
import main_opt_q36  # noqa: E402
from opt_taps_hyb import adjust_pre_div2_hyb  # noqa: E402

N_DOMAIN = 3133452
CONFIG_PATH = HERE / "champion_config.json"
H_CORR = correction()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def phase_charge(margin: int, rotations: int = 33) -> float:
    eps = math.pi * margin / (2**64) / rotations
    return rotations * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0


def adjusted_hyb(q, u, k, taps, j3_mode="mux", j6_low=0):
    fb = bm_opt.folded_bit(q, u, k, taps=taps)
    return main_opt_q36.bm_tail_oracle(q, u ^ fb, j3_mode=j3_mode, j6_low=j6_low)


def fit_bareiss_hyb(witness, boundary, mask, taps, fmask=3, j3_mode="mux", j6_low=0, drop_bit0=False):
    """Exact fraction-free Bareiss minimax angle solver for DIV1_hyb + parameterized BM_TAIL."""
    xw = np.array(witness, dtype=np.int64)
    k, q, p, _, _ = adjust_pre_div2_hyb(xw)
    u = 2 * p + H_CORR[(p >> 7) + 2048]
    y, _ = adjusted_hyb(q, u, k, taps=taps, j3_mode=j3_mode, j6_low=j6_low)
    w = endpoint_opt.observable(y, k, fmask=fmask, drop_bit0=drop_bit0)
    target, tol = reference(xw)
    e = ((w.astype(np.uint64) << 28) + (offset(xw).astype(np.uint64) << 61) - target).view(np.int64)

    assert (int(mask) & 1) == 0, "mask bit 0 must be 0"
    inverted_full = np.array([(int(mask) >> j) & 1 for j in range(33)], dtype=np.int64)
    j_start = 1 if drop_bit0 else 0
    n_rot = 33 - j_start
    A = ((w[:, None] >> np.arange(j_start, 33)) & 1) - inverted_full[j_start:]
    constant = ((1 << 33) - int(mask)) << 28
    if drop_bit0:
        constant -= 1 << 28
    e = e + constant

    weights = bareiss_solve(A[:-1].T, -A[-1]) + [Fraction(1)]
    assert [i for i, val in enumerate(weights) if not val] == [j for j, _ in boundary], (
        f"Boundary mismatch: zero weights {[i for i, val in enumerate(weights) if not val]} vs {boundary}"
    )
    sgn = lambda z: int(z > 0) - int(z < 0)
    dot = sum(val * int(ei) for val, ei in zip(weights, e))
    s = np.array([sgn(val) * sgn(dot) for val in weights], dtype=np.int64)
    for j, b in boundary:
        s[j] = b
    bound = (sum(abs(val) * int(ti) for val, ti in zip(weights, tol)) - abs(dot)) / sum(map(abs, weights))
    sol = bareiss_solve(np.column_stack([A, s]), s * tol - e)
    assert sol[-1] == bound
    d_sub = [round(val) for val in sol[:-1]]
    slack = tol - np.abs(e + A @ np.array(d_sub, dtype=np.int64))
    m = int(slack.min())
    assert m > 0 and 0 <= bound - m < 10
    d_full = ([0] + d_sub) if drop_bit0 else d_sub
    angles = [0 if (drop_bit0 and j == 0) else ((1 << (28 + j)) + a) for j, a in enumerate(d_full)]
    return dict(
        rejected=False,
        charge=n_rot / 4 * (0.56 * math.log2(2**64 * n_rot / (math.pi * m)) + 5.3),
        rotations=n_rot,
        drop_bit0=bool(drop_bit0),
        margin=m,
        bound=str(bound),
        angles=angles,
        delta=d_full,
        bias=int(constant - sum(val for j, val in enumerate(d_full) if inverted_full[j])),
        mode=4,
        mask=inverted_full.astype(bool).tolist(),
        mask_int=int(mask),
        complement=False,
        add_t=False,
        codes=[0, 1, 2],
        tag="root",
        wrap=0,
        worst_x=int(witness[int(slack.argmin())]),
        fmask=int(fmask),
        taps=taps,
        j3_mode=j3_mode,
        j6_low=j6_low,
    )


def classify_hyb(c, joint, e, split, g, pre_nine, pre_eight):
    """Side-effect-free FOLD_K reverse classifier using explicit PRE_NINE & PRE_EIGHT masks."""
    low = c.scale_holds
    e1 = c.and_compute(e, split)
    c.cx(e1, e)
    start = len(c.ops)
    t = c.alloc()[0]
    _and_affine_pair(c, joint + low, *pre_nine, t)
    undo = c.mirror(c.ops[start:])
    c.ccx(e, t, g)
    c.ops.extend(undo)
    c.free_([t])
    retire(c, joint, low, 2)
    retire(c, joint, low, 1)

    inputs = joint + low[:1]
    i = c.alloc()[0]
    l, w, v, A, B = pre_eight
    start = len(c.ops)
    t, u = c.alloc(2)
    _and_affine_pair(c, inputs, A, B, t)
    _xor_mask(c, inputs, v, t)
    _and_wire_affine(c, inputs, t, w, u)
    _xor_mask(c, inputs, l, u)
    undo = c.mirror(c.ops[start:])
    c.ccx(e1, u, i)
    c.ops.extend(undo)
    c.free_([t, u])
    c.cx(i, g)
    c.cx(e1, e)
    c.and_erase(e, split, e1)
    return i


def saturate_hyb(c, F, D, v, foldk_masks):
    """Side-effect-free FOLD_K (9.00 T rev, 0.00 T fwd) parameterized on explicit masks."""
    c.tag("FOLD_K")
    a, b, d, g = F
    start = len(c.ops)
    c.low_debt = c.bit()
    c.scale_debt = c.bit()
    i = c.alloc()[0]
    c.swap(c.rare, i)
    c.cx(g, i)
    c.free_([c.rare])
    c.free.insert(0, c.free.pop())
    c.cx(i, a); c.cx(g, b); c.cx(g, d)
    c.cx(i, D[0]); c.xor(D[1], g, i)
    c.cx(g, i); c.zp(i, 1 << 62); c.cx(g, i)
    mg = c.hmr(g)
    mi = c.hmr(i)
    c.free_([g, i])

    c.scale_holds = c.free[:3]
    assert g not in c.scale_holds
    pre_fi = tuple(int(z) for z in foldk_masks["PRE_FI"])
    pre_nine = tuple(int(z) for z in foldk_masks["PRE_NINE"])
    pre_eight = tuple(int(z) for z in foldk_masks["PRE_EIGHT"])

    def rebuild():
        c.reclaim([g] + c.scale_holds)
        joint = D + v
        fi = _fi_from_masks(len(joint) + 1, pre_fi)
        aux_i = project(c, joint + c.scale_holds[:1], fi)
        first = c.and_compute(a, b)
        e = c.and_compute(first, d)
        c.and_erase(a, b, first)
        i_r = classify_hyb(c, joint, e, aux_i, g, pre_nine, pre_eight)
        c.ops.append(("HMR", e, c.fold_e_phase))
        c.free_([e])
        drop(c, joint + c.scale_holds[:1], fi, aux_i)
        retire(c, joint, c.scale_holds, 0)
        c.z(i_r, mi)
        c.z(g, mg)
        c.z(g, c.scale_debt)
        c.cx(i_r, D[0]); c.xor(D[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)

    c.install(start, rebuild)
    return F[:3]


def endpoint_hyb(c, F, v, reg, coeff, unscale_masks):
    """Drop-in END stage using endpoint_opt.unscale_opt + router_opt.route_opt(keep_alias=True)."""
    c.tag("END")
    ledger = {}
    i = len(c.ops)
    word, restore = skip_recode(c, v, reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    flags, close = endpoint_opt.unscale_opt(c, F, word, v, reg[:2], unscale_masks)
    record("class")
    assert coeff["mode"] == 4
    k9 = router_opt.route_opt(c, flags, word, coeff, keep_alias=True)
    record("rotations")
    close(k9)
    record("unclass")
    restore()
    record("undigits")
    return ledger


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(config_path).read_text())
    um = cfg["unscale_masks"]
    um["p9"] = (um["p9"][0], [tuple(t) for t in um["p9"][1]])
    return cfg


def build_circuit(cfg: dict):
    taps = {k: tuple(v) for k, v in cfg["taps"].items()}
    bm_opt.validate_taps(taps)
    fmask = int(cfg["fmask"])
    drop_bit0 = bool(cfg.get("drop_bit0", False))
    j3_mode = str(cfg.get("j3_mode", "mux"))
    j6_low = int(cfg.get("j6_low", 0))
    d1p = cfg["div1_params"]
    boundary = [(int(j), int(s)) for j, s in cfg["boundary"]]

    coeff = fit_bareiss_hyb(
        cfg["witness"],
        boundary,
        int(cfg["mask_int"]),
        taps=taps,
        fmask=fmask,
        j3_mode=j3_mode,
        j6_low=j6_low,
        drop_bit0=drop_bit0,
    )
    coeff["unscale_masks"] = cfg["unscale_masks"]
    assert coeff["codes"] == list(CODE)

    c = Tape(36)
    c.variant = "root"
    F, d, v = front_start_opt.front_start(c, m=7)
    D = div1_hyb.div1_hyb_k5(c, d, v, cm=str(d1p["cm"]), dc=int(d1p["dc"]))
    F = saturate_hyb(c, F, D, v, cfg["foldk_masks"])
    P = div2_m7_opt.div2_opt(c, D, v)
    U = five_lift_m7_opt.h1_opt(c, P)
    reg, finish = main_opt_q36.mainstage_opt(
        c, U, v, F, coeff, taps=taps, fmask=fmask, j3_mode=j3_mode, j6_low=j6_low, drop_bit0=drop_bit0
    )
    undo = c.rev(c.ops)
    ledger = endpoint_hyb(c, F, v, reg, coeff, cfg["unscale_masks"])
    finish()
    stages = c.summary()
    c.ops.extend(undo)
    return c, coeff, dict(
        variant="root",
        div1_params=d1p,
        j3_mode=j3_mode,
        j6_low=j6_low,
        stages=stages,
        endpoint=ledger,
        estimate=c.toffolis_exp(),
        peak=c.peak,
        fmask=fmask,
        margin_witness=coeff["margin"],
        charge_witness=coeff["charge"],
    )


def verify_ksim_multiseed(c, coeff, seeds=(42, 101, 202, 303, 404, 505), n_rand=4096):
    taps = coeff["taps"]
    fmask = int(coeff["fmask"])
    j3_mode = coeff["j3_mode"]
    j6_low = coeff["j6_low"]
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x = np.unique(
            np.concatenate(
                [
                    np.arange(1, 2049, dtype=np.int64),
                    np.array(coeff.get("witness", []), dtype=np.int64),
                    rng.integers(2049, N_DOMAIN + 1, n_rand, dtype=np.int64),
                ]
            )
        )
        k, q, p, _, _ = adjust_pre_div2_hyb(x)
        u = 2 * p + H_CORR[(p >> 7) + 2048]
        y, _ = adjusted_hyb(q, u, k, taps=taps, j3_mode=j3_mode, j6_low=j6_low)
        w = endpoint_opt.observable(y, k, fmask=fmask)
        s = K.Sim(len(x), 36, seed=sd)
        s.set_word(range(22), x)
        start = s.q.copy()
        s.run(c.ops)
        assert np.array_equal(start, s.q), f"K.Sim seed={sd} state mismatch"
        assert int(np.sum(s.q[22:])) == 0, f"K.Sim seed={sd} dirty scratch"
        expected = np.zeros(len(x), np.uint64)
        for i in range(36):
            delta = coeff["delta"][i] if i < 33 else 0
            expected += np.uint64(1 << (28 + i)) * ((w >> i) & 1).astype(np.uint64)
            if i < 33:
                expected += np.asarray(((w >> i) & 1) * delta, dtype=np.uint64)
        expected += np.uint64(coeff["bias"] % (1 << 64))
        expected += offset(x).astype(np.uint64) << 61
        diff = (s.ang + (s.sign.astype(np.uint64) << 63) - expected).view(np.int64)
        assert not np.any(diff), f"K.Sim seed={sd} phase mismatch count={int(np.count_nonzero(diff))}"
    return dict(seeds=list(seeds), n_per_seed=int(len(x)), passed=True)


def verify_full_domain_bitsim(kmx_path: Path, batch_size: int = 393216):
    ops, _, xq = B.parse_kmx(kmx_path)
    target_all, tol_all = B.invsqrt_reference()
    min_margin = 1 << 62
    worst_x = -1
    max_ratio = 0.0
    failures = 0
    coverage = 0
    t0 = time.time()
    for lo in range(1, N_DOMAIN + 1, batch_size):
        hi = min(lo + batch_size, N_DOMAIN + 1)
        rows = np.arange(lo, hi, dtype=np.int64)
        s = B.BitSim(ops, rows=rows, num_qubits=36, x_qubits=xq, outcome="zero")
        s.run()
        assert s.x_restored(), f"x_restored failed on [{lo}, {hi})"
        assert s.scratch_clean(), f"scratch_clean failed on [{lo}, {hi})"
        ph = s.phase_units()
        t_ref = target_all[lo - 1 : hi - 1]
        tol_ref = tol_all[lo - 1 : hi - 1].astype(np.int64)
        diff = (ph - t_ref).view(np.int64)
        err = np.abs(diff)
        sl = tol_ref - err
        m_b = int(sl.min())
        if m_b < min_margin:
            min_margin = m_b
            worst_x = int(rows[int(sl.argmin())])
        r_b = float((err / tol_ref).max())
        if r_b > max_ratio:
            max_ratio = r_b
        failures += int(np.sum(sl <= 0))
        coverage += len(rows)
        del s
    assert coverage == N_DOMAIN and failures == 0

    rand_seeds = [42, 101, 202, 303, 404, 505]
    for sd in rand_seeds:
        rng = np.random.default_rng(sd)
        rows = np.unique(
            np.concatenate(
                [
                    np.arange(1, 2049, dtype=np.int64),
                    rng.integers(2049, N_DOMAIN + 1, 6144, dtype=np.int64),
                ]
            )
        )
        s = B.BitSim(ops, rows=rows, num_qubits=36, x_qubits=xq, outcome=sd)
        s.run()
        assert s.x_restored() and s.scratch_clean(), f"BitSim random seed={sd} state/scratch fail"
        ph = s.phase_units()
        t_ref = target_all[rows - 1]
        tol_ref = tol_all[rows - 1].astype(np.int64)
        sl = tol_ref - np.abs((ph - t_ref).view(np.int64))
        assert int(sl.min()) >= min_margin, f"BitSim random seed={sd} margin drop: {int(sl.min())}"
        del s

    return dict(
        domain=coverage,
        qubits=36,
        failures=failures,
        margin=min_margin,
        worst_x=worst_x,
        max_ratio=max_ratio,
        x_restored=True,
        scratch_clean=True,
        random_hmr_bitsim_seeds=rand_seeds,
        random_hmr_bitsim_passed=True,
        kmx_sha256=sha256_file(kmx_path),
        seconds=round(time.time() - t0, 2),
    )


def verify_all_branches_3m(kmx_path: Path, batch_size: int = 393216):
    t0 = time.time()
    ops, _, _ = B.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == B.C_BINV})
    assert len(keys) == 3, f"Expected 3 BIT_INVERT keys, got {keys}"
    scenarios = []
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = None
        for lo in range(1, N_DOMAIN + 1, batch_size):
            hi = min(lo + batch_size, N_DOMAIN + 1)
            part = branches.proof_batch(kmx_path, np.arange(lo, hi, dtype=np.int64), forced)
            if rep is None:
                rep = part
            else:
                assert all(part[k] == v for k, v in rep.items() if k not in ("domain", "seconds"))
                rep["domain"] += part["domain"]
        assert rep["domain"] == N_DOMAIN and rep["residual_signs"] == 0
        rep.pop("seconds", None)
        scenarios.append(dict(forced=forced, proof=rep))
        print(
            f"  [branches] branch {a+1}/{1<<len(keys)} forced={forced}: "
            f"residual_signs=0, intervals={rep['conditional_intervals']}, "
            f"assignments={rep['assignments_checked']} [{time.time()-t0:.1f}s]",
            flush=True,
        )
    return dict(
        kmx_sha256=sha256_file(kmx_path),
        domain=N_DOMAIN,
        bit_invert_keys=keys,
        branches_checked=len(scenarios),
        residual_signs=0,
        input_restored=True,
        scratch_clean=True,
        seconds=round(time.time() - t0, 2),
        scenarios=scenarios,
    )


def verify_kmb_v2_roundtrip(kmb_bytes: bytes, kmx_text: str):
    """Parse Kickmix v2 binary header & streams, decode back to KMX, and assert byte-exact roundtrip."""
    magic = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    assert kmb_bytes[:16] == magic, "Invalid KMB v2 magic"
    ver, nqubits, nbits, nregs, *counts = struct.unpack_from("<4I9Q", kmb_bytes, 16)
    assert ver == 2 and nqubits == 36 and nregs == 1, (ver, nqubits, nregs)
    pos = 16 + struct.calcsize("<4I9Q")
    streams = {}
    for expected_tag in range(12):
        tag, length = struct.unpack_from("<QQ", kmb_bytes, pos)
        pos += 16
        assert tag == expected_tag
        streams[tag] = kmb_bytes[pos : pos + length]
        pos += length
    assert pos == len(kmb_bytes), f"Trailing bytes in KMB: {len(kmb_bytes) - pos}"

    # Decode register header (stream 0)
    r_cnt, r_len, r_name = struct.unpack_from("<IIc", streams[0], 0)
    assert r_cnt == 1 and r_len == 22 and r_name == b"x"
    r_qs = struct.unpack_from("<22I", streams[0], 9)
    assert list(r_qs) == [0x80000000 + i for i in range(22)]
    dec_lines = [f"APPEND_TO_REGISTER q{i} r0" for i in range(22)] + ['REGISTER r0 "x"']

    # Decode operations from streams 1..10
    inv_types = {v: k for k, v in KMB_TYPES.items()}
    s_off = {k: 0 for k in range(2, 11)}
    def take_u32(st):
        v = struct.unpack_from("<I", streams[st], s_off[st])[0]
        s_off[st] += 4
        return v
    def take_ang():
        u = int.from_bytes(streams[10][s_off[10] : s_off[10] + 16], "little")
        s_off[10] += 16
        if u >= (1 << 127):
            u -= 1 << 128
        f = Fraction(u, 1 << 127)
        return str(f) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

    for kind in streams[1]:
        cond = bool(kind & 0x80) and (kind != KMB_TYPES["PUSH_CONDITION"])
        base_kind = kind & 0x7F if cond else kind
        op = inv_types[base_kind]
        n_q = (base_kind >> 4) & 3
        parts = [op]
        if n_q:
            st0 = [0, 7, 5, 2][n_q]
            for j in range(n_q):
                parts.append(f"q{take_u32(st0 + j)}")
        if base_kind & 64:
            parts.append(f"b{take_u32(8)}")
        if op == "Z_POW":
            parts.append(take_ang())
        if cond:
            parts.extend(["if", f"b{take_u32(9)}"])
        dec_lines.append(" ".join(parts))

    for st in range(2, 11):
        assert s_off[st] == len(streams[st]), f"Unconsumed bytes in stream {st}"
    orig_lines = kmx_text.splitlines()
    assert len(dec_lines) == len(orig_lines), (len(dec_lines), len(orig_lines))
    # Compare exact semantics (Z_POW Fraction formatting: verify identical via re-encode!)
    re_enc = kmb_encode("\n".join(dec_lines) + "\n")
    assert re_enc == kmb_bytes, "KMB v2 roundtrip bytes mismatch!"
    return dict(
        version=int(ver),
        qubits=int(nqubits),
        nbits=int(nbits),
        nregs=int(nregs),
        n_ops=int(counts[0]),
        kmb_bytes=len(kmb_bytes),
        lossless_roundtrip=True,
    )


def build_and_verify(out_dir: Path = HERE / "output", config_path: Path = CONFIG_PATH):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)

    print("=== 1. Building Q36 m=7 DIV1_hyb + router_opt circuit (ZERO affine_erase!) ===", flush=True)
    c, coeff, meta = build_circuit(cfg)
    coeff["witness"] = cfg["witness"]
    print(f"  Config: {cfg.get('architecture')} | j3_mode={meta['j3_mode']}, j6_low={meta['j6_low']}, fmask={meta['fmask']}", flush=True)
    print(f"  Stages: {meta['stages']}", flush=True)
    print(f"  Endpoint: {meta['endpoint']}", flush=True)
    print(f"  Raw Tape(36) estimate: {meta['estimate']:.2f} T, peak Q={meta['peak']}", flush=True)
    print(f"  Bareiss witness margin: {coeff['margin']:,} (worst_x={coeff['worst_x']}), phase={coeff['charge']:.6f} T", flush=True)
    assert meta["peak"] == 36, f"Expected peak Q=36, got {meta['peak']}"

    print("=== 2. Multi-seed randomized-HMR K.Sim verification (6 seeds) ===", flush=True)
    ksim_res = verify_ksim_multiseed(c, coeff)
    print(f"  K.Sim PASS: {ksim_res}", flush=True)

    raw_kmx_text = K.kmx_text(c, list(range(22)))
    lines = raw_kmx_text.splitlines()
    while True:
        nxt = simplify(lines)
        if len(nxt) == len(lines):
            break
        lines = nxt
    lines, quad_info = clifford.reduce_circuit(lines)
    print(f"  Exact simplify + clifford.reduce_circuit ONLY (0 affine_erase): quad_info={quad_info}", flush=True)

    kmx_text = "\n".join(lines) + "\n"
    kmx_path = out / "invsqrt.kmx"
    kmx_path.write_text(kmx_text, encoding="ascii", newline="\n")

    kmb_bytes = kmb_encode(kmx_text)
    kmb_path = out / "invsqrt.kmb"
    kmb_path.write_bytes(kmb_bytes)

    print("=== 3. Independent audit_cost.count + KMB v2 lossless roundtrip ===", flush=True)
    cost_data = audit_cost.count(kmx_path)
    kmb_res = verify_kmb_v2_roundtrip(kmb_bytes, kmx_text)
    kmx_sha = sha256_file(kmx_path)
    kmb_sha = sha256_bytes(kmb_bytes)
    assert len(cost_data["arbitrary_wires"]) <= 4, f"Too many arbitrary wires: {cost_data['arbitrary_wires']}"
    assert cost_data["phases"]["arbitrary"] == 33, cost_data["phases"]
    assert cost_data["phases"].get("direct_t", 0) == 1, cost_data["phases"]
    print(
        f"  audit_cost PASS: expected={cost_data['expected']:.2f} T, static={cost_data['static']}, "
        f"HMR={cost_data['hmr']}, direct_t={cost_data['phases']['direct_t']}, "
        f"arb={cost_data['phases']['arbitrary']} on {cost_data['arbitrary_wires']}",
        flush=True,
    )
    print(f"  KMB v2 roundtrip PASS: {kmb_res}, sha256={kmb_sha[:16]}...", flush=True)

    print("=== 4. Exhaustive ALL 3,133,452-input QHDL BitSim + 6-seed random-HMR BitSim ===", flush=True)
    domain_res = verify_full_domain_bitsim(kmx_path)
    (out / "domain.json").write_text(json.dumps(domain_res, indent=2) + "\n")
    print(
        f"  BitSim 3.13M PASS: failures=0, margin={domain_res['margin']:,} "
        f"(worst_x={domain_res['worst_x']}), max_ratio={domain_res['max_ratio']:.10f} "
        f"[{domain_res['seconds']}s]",
        flush=True,
    )

    rot_eq = phase_charge(domain_res["margin"], cost_data["phases"]["arbitrary"])
    direct_t_eq = cost_data["phases"].get("direct_t", 0) / 4.0
    total_t = cost_data["expected"] + rot_eq + direct_t_eq
    expected_score = 36.0 * total_t
    print(
        f"\n  >>> AUDITED Q=36 SCORE = {expected_score:.2f} "
        f"(arith={cost_data['expected']:.2f} T + direct_t={direct_t_eq:.2f} T + phase={rot_eq:.6f} T = {total_t:.6f} T) <<<",
        flush=True,
    )
    print(
        f"  >>> DELTA vs q35_m7_div12/router_opt (59,693.53): {expected_score - 59693.528496:+.2f} pts <<<",
        flush=True,
    )
    print(
        f"  >>> DELTA vs council58/skip (59,755.84):          {expected_score - 59755.839933:+.2f} pts <<<\n",
        flush=True,
    )

    print("=== 5. Exhaustive ALL 2^3 = 8 BIT_INVERT branches x ALL 3,133,452 inputs ===", flush=True)
    branch_res = verify_all_branches_3m(kmx_path)
    (out / "measurement_proof.json").write_text(json.dumps(branch_res, indent=2) + "\n")
    print(
        f"  ALL {branch_res['branches_checked']} BIT_INVERT branches PASS (residual_signs=0) [{branch_res['seconds']}s]",
        flush=True,
    )

    res_out = dict(
        Q=36,
        m=7,
        architecture=cfg.get("architecture"),
        div1_params=meta["div1_params"],
        j3_mode=meta["j3_mode"],
        j6_low=meta["j6_low"],
        fmask=int(cfg["fmask"]),
        source=cfg.get("source"),
        affine_erase_rewrites=0,
        stages=meta["stages"],
        endpoint=meta["endpoint"],
        raw_estimate_toffolis=meta["estimate"],
        quadratic_rewrites=quad_info,
        expected_toffolis=cost_data["expected"],
        direct_t_equivalents=direct_t_eq,
        rotation_equivalents=rot_eq,
        total_toffolis=total_t,
        expected_score=expected_score,
        baseline_skip_score=59755.839933,
        baseline_router_opt_score=59693.528496,
        delta_score_vs_skip=expected_score - 59755.839933,
        delta_score_vs_router_opt=expected_score - 59693.528496,
        margin=domain_res["margin"],
        worst_x=domain_res["worst_x"],
        arbitrary_phase_wires=cost_data["arbitrary_wires"],
        audit_cost=cost_data,
        kmb_roundtrip=kmb_res,
        kmx_sha256=kmx_sha,
        kmb_sha256=kmb_sha,
        kmb_bytes=len(kmb_bytes),
        ksim_multiseed=ksim_res,
        bitsim_3m=domain_res,
        branches_3m={k: v for k, v in branch_res.items() if k != "scenarios"},
        elapsed_seconds=round(time.time() - t0, 2),
    )
    (out / "stages.json").write_text(json.dumps(res_out, indent=2) + "\n")
    (HERE / "results.json").write_text(json.dumps(res_out, indent=2) + "\n")
    print(f"Saved {out / 'stages.json'} and {HERE / 'results.json'} in {res_out['elapsed_seconds']}s!", flush=True)
    return res_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG_PATH))
    ap.add_argument("--out", default=str(HERE / "output"))
    args = ap.parse_args()
    build_and_verify(out_dir=Path(args.out), config_path=Path(args.config))
