# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Independent symbolic verifier + official 64-shot native Kickmix verifier.

Extends #136/#143 `verify136` to support:
  1) Arbitrary `ns = (A - 1).bit_length()` (`ns = 10` for `A in [900..1024]`, `ns = 11` for `[1025..1536]`)
  2) `#152` Batched `k`-qubit shared-factor `CCZ_IF` instructions (`BIT_STORE0`, `BIT_STORE1`,
     `PUSH_CONDITION`, `POP_CONDITION`) with EXACT symbolic proof over ALL `2^M` independent HMR
     measurement trajectories and EXACT expected Toffoli cost `ccx + sum(1 - 2^{-k_i})`!
  3) Unmodified `dfthcsos.scoreinfra.circuits.recover_words_from_circuits` 64-shot bidirectional
     verification (`Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mutation rejections).
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np

from guard153 import WORK_DIR, peak_rss_bytes, setup_apache_paths, sha256_bytes

setup_apache_paths()
import kickmix as km
from dfthcsos.scoreinfra import circuits as official


def _tmp_kmb_path(tag: str) -> Path:
    d = WORK_DIR / "_tmp" / f"p{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{tag}.kmb"


def _circuit_from_kmb_bytes(raw: bytes) -> km.Circuit:
    p = _tmp_kmb_path("read")
    p.write_bytes(raw)
    try:
        return km.Circuit.from_file(p, "kmb")
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _circuit_to_kmb_bytes(circ: km.Circuit) -> bytes:
    p = _tmp_kmb_path("write")
    try:
        circ.to_file(p, "kmb")
        return p.read_bytes()
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def signok(w: np.ndarray) -> bool:
    return not np.any((w ^ (w >> 1)) & 32)


def is_zero_carrier_words(w: np.ndarray) -> bool:
    return signok(w) and int(np.max(w)) < 128 and int(np.min(w)) >= 0


def pack_u1(a: np.ndarray) -> int:
    return int.from_bytes(np.packbits(a, bitorder="little"), "little")


def word_bit_vectors(words: np.ndarray) -> list[int]:
    return [pack_u1((words[:, j] >> b) & 1) for j in range(words.shape[1]) for b in range(7)]


def serialize_ops(ops: list[tuple], j: int = 5, ns: int = 11) -> bytes:
    text = []
    for i, (name, start, size) in enumerate(
        [("selection", 0, ns)] + [(f"word_{k}", ns + 7 * k, 7) for k in range(j)]
    ):
        text += [f"APPEND_TO_REGISTER q{q} r{i}" for q in range(start, start + size)]
        text.append(f'REGISTER r{i} "{name}"')
    for op in ops:
        tag = op[0]
        args = list(op[1:])
        if tag == "HMR":
            text.append(f"HMR q{args[0]} b{args[1]}")
        elif tag == "BIT_STORE0":
            text.append(f"BIT_STORE0 b{args[0]}")
        elif tag == "BIT_STORE1":
            if len(args) == 2:
                text.append(f"BIT_STORE1 b{args[0]} if b{args[1]}")
            else:
                text.append(f"BIT_STORE1 b{args[0]}")
        elif tag == "PUSH_CONDITION":
            text.append(f"PUSH_CONDITION if b{args[0]}")
        elif tag == "POP_CONDITION":
            text.append("POP_CONDITION")
        elif tag in ("NEG", "Z", "CZ", "CCZ"):
            # Either conditioned inline `("CCZ", a, b, c, bit)` (len==4) or inside PUSH_CONDITION (len==3)
            arities = {"NEG": 0, "Z": 1, "CZ": 2, "CCZ": 3}
            ar = arities[tag]
            if len(args) == ar + 1:
                b = args.pop()
                text.append(tag + "".join(f" q{i}" for i in args) + f" if b{b}")
            elif len(args) == ar:
                text.append(tag + "".join(f" q{i}" for i in args))
            else:
                raise ValueError(f"Bad arity for {tag}: {op}")
        elif tag in ("X", "CX", "CCX"):
            text.append(tag + "".join(f" q{i}" for i in args))
        else:
            raise ValueError(f"Unsupported gate tag: {tag}")
    circ = km.Circuit("\n".join(text) + "\n")
    return _circuit_to_kmb_bytes(circ)


def decode_kmb(raw: bytes) -> tuple[int, list[tuple]]:
    circ = _circuit_from_kmb_bytes(raw)
    ops = []
    for line in str(circ).splitlines():
        tag, *args = line.split()
        if tag in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if tag == "POP_CONDITION":
            assert len(args) == 0
            ops.append(("POP_CONDITION",))
        elif tag == "PUSH_CONDITION":
            assert len(args) == 2 and args[0] == "if"
            ops.append(("PUSH_CONDITION", int(args[1][1:])))
        elif tag == "BIT_STORE0":
            assert len(args) == 1
            ops.append(("BIT_STORE0", int(args[0][1:])))
        elif tag == "BIT_STORE1":
            if len(args) == 3 and args[1] == "if":
                ops.append(("BIT_STORE1", int(args[0][1:]), int(args[2][1:])))
            elif len(args) == 1:
                ops.append(("BIT_STORE1", int(args[0][1:])))
            else:
                raise ValueError(f"Malformed BIT_STORE1: {line}")
        elif tag in ("NEG", "Z", "CZ", "CCZ"):
            if "if" in args:
                assert args[-2] == "if"
            ops.append((tag, *(int(t[1:]) for t in args if t != "if")))
        elif tag in ("X", "CX", "CCX", "HMR"):
            ops.append((tag, *(int(t[1:]) for t in args)))
        else:
            raise ValueError(f"Forbidden/unknown gate: {tag} ({line})")
    return int(circ.num_qubits), ops


def analyze_toffoli_expectation(ops: list[tuple]) -> dict:
    """Compute EXACT expected one-way Toffolis and per-call variance for circuits with
    both standard `CCZ_IF` (`p = 0.5`) and batched `k`-qubit `CCZ_IF` (`p = 1 - 2^{-k}`)!
    """
    hmr_bits: set[int] = set()
    or_bits: dict[int, set[int]] = {}
    cond_stack: list[int] = []
    n_ccx = 0
    n_ccz_single = 0
    batched_ks: list[int] = []
    exp_tot = 0.0
    var_tot = 0.0

    for op in ops:
        tag = op[0]
        if tag == "HMR":
            hmr_bits.add(op[2])
        elif tag == "BIT_STORE0":
            or_bits[op[1]] = set()
        elif tag == "BIT_STORE1":
            if len(op) == 3:
                assert op[2] in hmr_bits, f"BIT_STORE1 control b{op[2]} is not an HMR bit"
                or_bits.setdefault(op[1], set()).add(op[2])
        elif tag == "PUSH_CONDITION":
            cond_stack.append(op[1])
        elif tag == "POP_CONDITION":
            cond_stack.pop()
        elif tag == "CCX":
            assert not cond_stack, "Conditioned CCX not expected in deterministic body"
            n_ccx += 1
            exp_tot += 1.0
        elif tag == "CCZ":
            if len(op) == 5:
                assert not cond_stack
                b_c = op[4]
            else:
                assert len(op) == 4 and len(cond_stack) == 1
                b_c = cond_stack[0]
            if b_c in hmr_bits:
                p = 0.5
                n_ccz_single += 1
            elif b_c in or_bits and len(or_bits[b_c]) >= 1:
                k = len(or_bits[b_c])
                p = 1.0 - (2.0 ** (-k))
                if k == 1:
                    n_ccz_single += 1
                else:
                    batched_ks.append(k)
            else:
                raise ValueError(f"CCZ conditioned on unknown bit b{b_c}")
            exp_tot += p
            var_tot += p * (1.0 - p)

    assert not cond_stack, "Unbalanced PUSH_CONDITION / POP_CONDITION"
    return dict(
        ccx=n_ccx,
        ccz_total=n_ccz_single + len(batched_ks),
        ccz_single=n_ccz_single,
        ccz_batched_ks=batched_ks,
        expected_one_way=exp_tot,
        variance_one_way=var_tot,
    )


def prove_symbolic(
    ops: list[tuple],
    nq: int,
    x_in: np.ndarray,
    y_out: np.ndarray,
    mode: str = "strict",
    zero_rels: list[int] | None = None,
) -> None:
    """Exact symbolic proof over ALL A legal addresses AND ALL 2^M independent HMR trajectories,
    including Batched `k`-qubit Shared-Factor `CCZ_IF` (`BIT_STORE0/1`, `PUSH/POP_CONDITION`)!
    """
    a, j = x_in.shape
    ns = (a - 1).bit_length()
    public = ns + 7 * j
    full = (1 << a) - 1
    sel = [pack_u1((np.arange(a) >> b) & 1) for b in range(ns)]

    if mode in ("strict", "sign", "zero_mask"):
        delta = x_in ^ y_out
        init = [1 << (a + i) for i in range(7 * j)]
        if mode == "sign":
            assert signok(x_in) and signok(y_out)
            for k in range(6, 7 * j, 7):
                init[k] = init[k - 1]
        elif mode == "zero_mask":
            assert zero_rels is not None and len(zero_rels) > 0
            vx = word_bit_vectors(x_in)
            vy = word_bit_vectors(y_out)
            piv = {}
            for mask in zero_rels:
                m = int(mask)
                px = 0
                py = 0
                for b in range(7 * j):
                    if (m >> b) & 1:
                        px ^= vx[b]
                        py ^= vy[b]
                assert px == 0 and py == 0, "zero_rel violated on endpoints!"
                while m:
                    p = m.bit_length() - 1
                    if p in piv:
                        m ^= piv[p]
                    else:
                        for q_p in list(piv.keys()):
                            if (piv[q_p] >> p) & 1:
                                piv[q_p] ^= m
                        piv[p] = m
                        break
            for p, m in sorted(piv.items()):
                val = 0
                for b in range(p):
                    if (m >> b) & 1:
                        val ^= init[b]
                init[p] = val
        goal = [u ^ v for u, v in zip(init, word_bit_vectors(delta))]
        q = sel + init + [0] * (nq - public)
        start = q.copy()
        targets = [sel + goal + [0] * (nq - public), start]
    elif mode == "trajectory":
        vx = word_bit_vectors(x_in)
        vy = word_bit_vectors(y_out)
        q = sel + vx + [0] * (nq - public)
        targets = [sel + vy + [0] * (nq - public), sel + vx + [0] * (nq - public)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    arities = {"NEG": 0, "Z": 1, "CZ": 2, "CCZ": 3}

    for want in targets:
        phases: dict[int, int] = {}
        or_bits: dict[int, set[int]] = {}
        b_dep: list[dict[int, int]] = [{} for _ in range(nq)]
        cond_stack: list[int] = []

        def _xor_dep(dst_i: int, b_id: int, val_mask: int):
            if val_mask == 0:
                return
            nv = b_dep[dst_i].get(b_id, 0) ^ val_mask
            if nv:
                b_dep[dst_i][b_id] = nv
            else:
                b_dep[dst_i].pop(b_id, None)

        for op in ops:
            tag = op[0]
            r = op[1:]
            if tag == "PUSH_CONDITION":
                cond_stack.append(r[0])
            elif tag == "POP_CONDITION":
                assert cond_stack, "POP_CONDITION on empty stack"
                cond_stack.pop()
            elif tag == "BIT_STORE0":
                assert not cond_stack
                assert r[0] not in phases, f"BIT_STORE0 overwrote HMR bit b{r[0]}"
                or_bits[r[0]] = set()
            elif tag == "BIT_STORE1":
                assert not cond_stack
                assert len(r) == 2 and r[1] in phases, f"BIT_STORE1 expects HMR ctrl bit: {op}"
                assert r[0] in or_bits, f"BIT_STORE1 before BIT_STORE0 on b{r[0]}"
                or_bits[r[0]].add(r[1])
            elif tag == "X":
                if not cond_stack:
                    q[r[0]] ^= full
                else:
                    assert len(cond_stack) == 1 and cond_stack[0] in phases
                    assert public <= r[0] < nq, "Conditioned X only allowed on scratch qubit"
                    _xor_dep(r[0], cond_stack[0], full)
            elif tag == "CX":
                if not cond_stack:
                    q[r[1]] ^= q[r[0]]
                    for kb, mv in b_dep[r[0]].items():
                        _xor_dep(r[1], kb, mv)
                else:
                    assert len(cond_stack) == 1 and cond_stack[0] in phases
                    assert public <= r[1] < nq, "Conditioned CX target must be scratch qubit"
                    assert not b_dep[r[0]] and (q[r[0]] >> a) == 0
                    _xor_dep(r[1], cond_stack[0], q[r[0]])
            elif tag == "CCX":
                assert not cond_stack
                assert not b_dep[r[0]] and not b_dep[r[1]]
                assert (q[r[0]] | q[r[1]]) >> a == 0
                q[r[2]] ^= q[r[0]] & q[r[1]]
            elif tag == "HMR":
                assert not cond_stack
                assert public <= r[0] < nq and r[1] not in phases and r[1] not in or_bits
                assert not b_dep[r[0]] and q[r[0]] >> a == 0
                phases[r[1]] = q[r[0]]
                q[r[0]] = 0
            elif tag in ("NEG", "Z", "CZ", "CCZ"):
                ar = arities[tag]
                if len(r) == ar + 1:
                    assert not cond_stack
                    q_args = r[:-1]
                    b_c = r[-1]
                else:
                    assert len(r) == ar and len(cond_stack) == 1
                    q_args = r
                    b_c = cond_stack[0]

                if b_c in phases:
                    v = full
                    for t in q_args:
                        assert not b_dep[t] and (q[t] >> a) == 0
                        v &= q[t]
                    phases[b_c] ^= v
                elif b_c in or_bits and tag == "CCZ":
                    S_or = or_bits[b_c]
                    assert len(S_or) >= 1
                    dep_idx = [t for t in q_args if b_dep[t]]
                    assert len(dep_idx) == 1, f"Batched CCZ expects exactly 1 bit-dependent wire, got {dep_idx}"
                    qt = dep_idx[0]
                    assert q[qt] == 0, "Batched CCZ tmp wire must have det == 0"
                    assert set(b_dep[qt].keys()).issubset(S_or), "Batched CCZ tmp depends on bit outside b_any!"
                    uv_mask = full
                    for t in q_args:
                        if t != qt:
                            assert not b_dep[t] and (q[t] >> a) == 0
                            uv_mask &= q[t]
                    # Exact algebraic identity: b_any * (XOR_{b in S_or} b * mask_b) == XOR_{b in S_or} b * mask_b!
                    for b_i, m_i in b_dep[qt].items():
                        phases[b_i] ^= uv_mask & m_i
                else:
                    raise ValueError(f"Conditioned {tag} on invalid bit b{b_c}")
            else:
                raise ValueError(f"Illegal op {op}")

        assert not cond_stack, "Unclosed PUSH_CONDITION!"
        assert all(not bd for bd in b_dep), "Unclean bit-dependent scratch wire!"
        assert q == want, "Symbolic final state mismatch!"
        assert not any(phases.values()), "Symbolic HMR phase cancellation failed!"


def verify_single_kmb(
    raw: bytes,
    x_in: np.ndarray,
    y_out: np.ndarray,
    mode: str = "strict",
    salt: str = "V10-153",
    repeats: int = 16,
    check_mutations: bool = True,
    zero_rels: list[int] | None = None,
) -> dict:
    """Full 64-shot bidirectional verification + symbolic proof + mutation rejection."""
    t0 = time.monotonic()
    a, j = x_in.shape
    delta = x_in ^ y_out
    ns = (a - 1).bit_length()
    nq, ops = decode_kmb(raw)
    assert nq <= 128, f"Q={nq} > 128"
    assert raw == serialize_ops(ops, j=j, ns=ns), "Reserialization mismatch!"

    prove_symbolic(ops, nq, x_in, y_out, mode=mode, zero_rels=zero_rels)

    rejects = []
    if check_mutations:
        def must_reject(name, bad_ops, bx=x_in, by=y_out):
            try:
                prove_symbolic(bad_ops, nq, bx, by, mode=mode, zero_rels=zero_rels)
            except (AssertionError, IndexError, ValueError, KeyError):
                rejects.append(name)
                return True
            return False

        for op in [("X", 0), ("X", ns), ("CX", ns, ns + 1), ("Z_POW", 0, 0.5), ("HMR", ns, 0)]:
            assert must_reject(str(op), ops + [op])
        if nq > ns + 7 * j:
            assert must_reject("scratch_dirty", ops + [("X", nq - 1)])
        hmr_hits = [op[2] for op in ops if op[0] == "HMR"]
        if hmr_hits:
            assert must_reject("phase_fault", ops + [("Z", 0, hmr_hits[0])])
        for tag in ("CCX", "HMR", "CZ", "CCZ", "BIT_STORE1"):
            hits = [i for i, p in enumerate(ops) if p[0] == tag]
            if hits:
                assert any(
                    must_reject(f"del_{tag}@{i}", ops[:i] + ops[i + 1 :]) for i in hits[:8]
                ), f"Mutation del_{tag} was not rejected!"
        bad_y = y_out.copy()
        bad_y[-1, -1] ^= 1
        assert must_reject("last_row_ref", ops, x_in, bad_y)

    tstat = analyze_toffoli_expectation(ops)
    nx = tstat["ccx"]
    nz = tstat["ccz_total"]
    expected_one_way = tstat["expected_one_way"]
    var_one_way = tstat["variance_one_way"]

    circ = _circuit_from_kmb_bytes(raw)
    assert "Z_POW" not in str(circ)
    assert nx + nz == int(circ.operation_statistics().num_toffoli_like)

    digest = sha256_bytes(raw)
    gc.collect()
    batches = []
    assert repeats in (4, 8, 16)
    n_salts = 64 // repeats

    official_checked = False
    if mode in ("strict", "sign", "zero_mask") or not np.any(x_in):
        official_checked = True
        for i in range(n_salts):
            s_label = f"{salt}-{i}"
            seed = official.initial_seed(digest, s_label)
            out, layout, t_both = official.recover_words_from_circuits(
                [circ], num_vectors=a, num_angles=j, shots_per_address=repeats, seed=seed
            )
            assert np.array_equal(delta, out.astype(np.uint8)), "Official recover_words mismatch!"
            assert layout.brot == 7 and layout.batch_size == j
            tol = max(1e-9, 6.0 * np.sqrt(2.0 * var_one_way / max(1, repeats * a))) if nz else 1e-9
            assert abs(t_both - 2.0 * expected_one_way) <= tol, (
                f"Toffoli mean drift: got {t_both}, expected {2.0*expected_one_way} (tol={tol})"
            )
            batches.append(
                dict(
                    salt=s_label,
                    seed=str(seed),
                    repeats=repeats,
                    both=float(t_both),
                    one_way=float(t_both / 2.0),
                    executed=round(t_both * repeats * a),
                )
            )

    direct_both = None
    if np.any(x_in):
        layout = official.register_layout([circ])
        tot = [0, 0]
        for s_idx in range(n_salts):
            addr = np.tile(np.arange(a, dtype=np.int64), repeats)
            abits = ((addr[None, :] >> np.arange(ns)[:, None]) & 1).astype(bool)
            sim = km.Simulator(
                batch_size=len(addr),
                debug_print=False,
                counting_operations=True,
                seed=153000 + 97 * s_idx,
            )
            sim.use_same_registers_as(circ)
            for di, (inp, out) in enumerate(((x_in, y_out), (y_out, x_in))):
                sim.clear_for_shot()
                sim.clear_operation_statistics()
                sim.write_across_shots(layout.selection, abits)
                for jj, word in enumerate(layout.words):
                    sim.write_across_shots(
                        word,
                        ((inp[addr, jj][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                    )
                sim.do(circ)
                official._check_state(sim, circ, layout, abits, f"{salt}-direct-{di}")
                for jj, word in enumerate(layout.words):
                    assert np.array_equal(
                        sim.read_across_shots(word),
                        ((out[addr, jj][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                    )
                tot[di] += int(sim.operation_statistics().num_toffoli_like)
            del sim
        direct_both = (tot[0] + tot[1]) / (64 * a)
        gc.collect()

    obs_one_way = (
        sum(b["one_way"] for b in batches) / len(batches)
        if batches
        else (direct_both / 2.0 if direct_both is not None else expected_one_way)
    )
    salt_std = float(np.std([b["one_way"] for b in batches])) if len(batches) > 1 else 0.0
    return dict(
        verified=True,
        official_recover_checked=official_checked,
        A=a,
        J=j,
        ns=ns,
        mode=mode,
        ccx=int(nx),
        ccz_if=int(nz),
        ccz_batched_ks=tstat["ccz_batched_ks"],
        expected_one_way=float(expected_one_way),
        observed_mean_one_way=float(obs_one_way),
        salt_std_one_way=salt_std,
        direct_pair_one_way=float(direct_both / 2.0) if direct_both is not None else None,
        qubits=int(nq),
        instructions=len(ops),
        hmr=sum(o[0] == "HMR" for o in ops),
        z_pow=0,
        shots_per_addr_per_dir=64,
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        mutations_rejected=len(rejects),
        sha256=digest,
        delta_sha256=sha256_bytes(delta.tobytes()),
        batches=batches,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )


def verify_family_64shot(
    kmb_list: list[bytes],
    words: np.ndarray,
    j: int = 5,
    salt_prefix: str = "V10-153-FAM",
    repeats: int = 16,
    sub_npz: Path | None = None,
    tree_edges: Path | None = None,
) -> dict:
    """Official 64-shot multi-loader family verification via unmodified recover_words_from_circuits."""
    t0 = time.monotonic()
    a = len(words)
    n_circs = len(kmb_list)
    circs = []
    recs = []
    prev = np.zeros((a, j), dtype=np.uint8)
    for k, raw in enumerate(kmb_list):
        nxt = np.zeros((a, j), dtype=np.uint8)
        sl = words[:, j * k : j * (k + 1)]
        nxt[:, : sl.shape[1]] = sl
        nq, ops = decode_kmb(raw)
        assert nq <= 128
        sym_mode = "trajectory"
        for cand in ("strict", "sign", "trajectory"):
            try:
                prove_symbolic(ops, nq, prev, nxt, mode=cand)
                sym_mode = cand
                break
            except AssertionError:
                continue
        else:
            raise AssertionError(f"Loader B{k} failed symbolic verification!")
        tstat = analyze_toffoli_expectation(ops)
        c = _circuit_from_kmb_bytes(raw)
        assert "Z_POW" not in str(c)
        assert tstat["ccx"] + tstat["ccz_total"] == int(c.operation_statistics().num_toffoli_like)
        circs.append(c)
        recs.append(
            dict(
                k=k,
                sha256=sha256_bytes(raw),
                symbolic_mode=sym_mode,
                ccx=int(tstat["ccx"]),
                ccz_if=int(tstat["ccz_total"]),
                ccz_batched_ks=tstat["ccz_batched_ks"],
                expected_one_way=float(tstat["expected_one_way"]),
                qubits=int(nq),
                instructions=len(ops),
                hmr=sum(o[0] == "HMR" for o in ops),
            )
        )
        prev = nxt

    gc.collect()
    if sub_npz is not None and tree_edges is not None:
        edges = np.load(tree_edges, allow_pickle=False)
        digest = official.submission_sha256(circs, sub_npz, edges)
    else:
        digest = sha256_bytes(b"".join(kmb_list))

    expected_pass = sum(r["expected_one_way"] for r in recs)
    total_ccz = sum(r["ccz_if"] for r in recs)
    batches = []
    n_salts = 64 // repeats
    for i in range(n_salts):
        salt = f"{salt_prefix}-{i}"
        seed = official.initial_seed(digest, salt)
        got, layout, t_both = official.recover_words_from_circuits(
            circs, num_vectors=a, num_angles=words.shape[1], shots_per_address=repeats, seed=seed
        )
        assert np.array_equal(got.astype(np.uint8), words), "Family recovered words mismatch!"
        assert layout.brot == 7 and layout.batch_size == j
        batches.append(
            dict(
                salt=salt,
                seed=str(seed),
                repeats=repeats,
                toffoli_both=float(t_both),
                toffoli_one_way=float(t_both / 2.0),
                total_executed=round(t_both * repeats * a),
                peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
            )
        )

    obs_pass = sum(b["toffoli_one_way"] for b in batches) / len(batches)
    return dict(
        verified=True,
        A=a,
        J=j,
        n_loaders=n_circs,
        words_sha256=sha256_bytes(words.tobytes()),
        submission_or_family_sha256=digest,
        expected_one_way_pass=float(expected_pass),
        observed_mean_one_way_pass=float(obs_pass),
        salt_std_one_way_pass=float(np.std([b["toffoli_one_way"] for b in batches])),
        total_ccz_if=int(total_ccz),
        max_qubits=max(r["qubits"] for r in recs),
        shots_per_addr_per_dir=64,
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        z_pow=0,
        batches=batches,
        records=recs,
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
