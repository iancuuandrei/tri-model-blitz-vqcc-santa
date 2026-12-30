# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Independent symbolic verifier + official 64-shot Kickmix verifier.

Supports:
  - mode='strict': arbitrary 35-bit word symbols (universal XOR)
  - mode='sign': arbitrary 30-bit word symbols with bit6 == bit5 (zero-carrier subspace)
  - mode='zero_mask': formal symbols subject to exact linear zero constraints U_0 * z == 0
  - mode='trajectory': exact two-endpoint involution proof (x_in -> y_out -> x_in), e.g.,
    planted pure-high controls P * x_k(a) = H(h) or carrier trajectories
"""
from __future__ import annotations

import gc
import io
import os
import time
from pathlib import Path

import numpy as np

from guard136 import (
    WORK_DIR,
    peak_rss_bytes,
    setup_apache_paths,
    sha256_bytes,
)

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
    """True iff every entry lies in {0..31, 96..127} (exact b6 == b5 canonical words)."""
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
        elif tag in ("NEG", "Z", "CZ", "CCZ"):
            b = args.pop()
            text.append(tag + "".join(f" q{i}" for i in args) + f" if b{b}")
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
        if tag in ("NEG", "Z", "CZ", "CCZ"):
            assert args[-2] == "if"
        elif tag not in ("X", "CX", "CCX", "HMR"):
            raise ValueError(f"Forbidden/unknown gate: {tag}")
        ops.append((tag, *(int(t[1:]) for t in args if t != "if")))
    return int(circ.num_qubits), ops


def prove_symbolic(
    ops: list[tuple],
    nq: int,
    x_in: np.ndarray,
    y_out: np.ndarray,
    mode: str = "strict",
    zero_rels: list[int] | None = None,
) -> None:
    """Exact symbolic proof over all A legal addresses + all independent HMR outcomes."""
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
            # Verify each zero relation holds on both x_in and y_out
            vx = word_bit_vectors(x_in)
            vy = word_bit_vectors(y_out)
            # Impose linear relations on symbolic init by eliminating highest set bit per relation
            # First RREF the zero_rels bitmasks
            piv = {}
            for mask in zero_rels:
                m = int(mask)
                # verify on x_in, y_out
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
                # bit p = XOR of lower bits in m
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

    for want in targets:
        phases: list[int] = []
        for op in ops:
            tag = op[0]
            r = op[1:]
            if tag == "X":
                q[r[0]] ^= full
            elif tag == "CX":
                q[r[1]] ^= q[r[0]]
            elif tag == "CCX":
                assert (q[r[0]] | q[r[1]]) >> a == 0
                q[r[2]] ^= q[r[0]] & q[r[1]]
            elif tag == "HMR":
                assert public <= r[0] < nq and r[1] == len(phases) and q[r[0]] >> a == 0
                phases.append(q[r[0]])
                q[r[0]] = 0
            elif tag in ("NEG", "Z", "CZ", "CCZ"):
                v = full
                for t in r[:-1]:
                    assert q[t] >> a == 0
                    v &= q[t]
                phases[r[-1]] ^= v
            else:
                raise ValueError(f"Illegal op {op}")
        assert q == want, "Symbolic final state mismatch!"
        assert not any(phases), "Symbolic HMR phase cancellation failed!"


def verify_single_kmb(
    raw: bytes,
    x_in: np.ndarray,
    y_out: np.ndarray,
    mode: str = "strict",
    salt: str = "V10-136",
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
            except (AssertionError, IndexError, ValueError):
                rejects.append(name)
                return True
            return False

        for op in [("X", 0), ("X", ns), ("CX", ns, ns + 1), ("Z_POW", 0, 0.5), ("HMR", ns, 0)]:
            assert must_reject(str(op), ops + [op])
        if nq > ns + 7 * j:
            assert must_reject("scratch_dirty", ops + [("X", nq - 1)])
        if any(p[0] == "HMR" for p in ops):
            assert must_reject("phase_fault", ops + [("Z", 0, 0)])
        for tag in ("CCX", "HMR", "CZ", "CCZ"):
            hits = [i for i, p in enumerate(ops) if p[0] == tag]
            if hits:
                assert any(
                    must_reject(f"del_{tag}@{i}", ops[:i] + ops[i + 1 :]) for i in hits[:8]
                ), f"Mutation del_{tag} was not rejected!"
        bad_y = y_out.copy()
        bad_y[-1, -1] ^= 1
        assert must_reject("last_row_ref", ops, x_in, bad_y)

    nx = sum(o[0] == "CCX" for o in ops)
    nz = sum(o[0] == "CCZ" for o in ops)
    expected_one_way = nx + 0.5 * nz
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
            tol = max(1e-9, 6.0 * np.sqrt(0.25 * nz / max(1, repeats * a))) if nz else 1e-9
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
                seed=136000 + 97 * s_idx,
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
        mode=mode,
        ccx=int(nx),
        ccz_if=int(nz),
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
    salt_prefix: str = "V10-136-FAM",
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
        # Check highest valid symbolic contract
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
        nx = sum(o[0] == "CCX" for o in ops)
        nz = sum(o[0] == "CCZ" for o in ops)
        c = _circuit_from_kmb_bytes(raw)
        assert "Z_POW" not in str(c)
        assert nx + nz == int(c.operation_statistics().num_toffoli_like)
        circs.append(c)
        recs.append(
            dict(
                k=k,
                sha256=sha256_bytes(raw),
                symbolic_mode=sym_mode,
                ccx=int(nx),
                ccz_if=int(nz),
                expected_one_way=float(nx + 0.5 * nz),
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
