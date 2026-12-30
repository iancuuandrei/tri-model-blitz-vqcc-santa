# SPDX-License-Identifier: Apache-2.0
# Modified for #130 salts.
"""Branch-complete proof and official, memory-bounded Windows Kickmix replays."""

from base import *
from algebra import pack, vectors
from verify47 import decode as read_ops


def decode(raw, ns):
    return read_ops(km.Circuit.from_file(io.BytesIO(raw),'kmb'))

def proof(ops, nq, x, y, strict):
    A = len(x)
    ns = (A - 1).bit_length()
    lo = ns + 35
    full = (1 << A) - 1
    sel = [pack((np.arange(A) >> i) & 1) for i in range(ns)]
    init = [1 << (A + i) for i in range(35)] if strict else vectors(x)
    goal = [v ^ z for v, z in zip(init, vectors(x ^ y))]
    bits = sel + init + [0] * (nq - lo)
    ph = {}
    for op in ops:
        tag = op[0]
        a = op[1]
        if tag == "CX":
            bits[op[2]] ^= bits[a]
        elif tag == "X":
            bits[a] ^= full
        elif tag == "CCX":
            assert not (bits[a] | bits[op[2]]) >> A
            bits[op[3]] ^= bits[a] & bits[op[2]]
        elif tag == "HMR":
            assert a >= lo and op[2] not in ph and not bits[a] >> A
            ph[op[2]] = bits[a]
            bits[a] = 0
        else:
            assert tag in ("Z", "CZ", "CCZ", "NEG")
            term = full
            for q in op[1:-1]:
                assert not bits[q] >> A
                term &= bits[q]
            ph[op[-1]] ^= term
    assert bits == sel + goal + [0] * (nq - lo) and not any(ph.values())


def check(p, x, y, strict):
    raw = p.read_bytes()
    ns = (len(x) - 1).bit_length()
    circuit = circ(p)
    nq = circuit.num_qubits
    assert nq <= 128 and "Z_POW" not in str(circuit)
    ops = decode(raw, ns)
    if strict:
        try:
            proof(ops, nq, x, y, True)
        except AssertionError:
            if strict != "auto":
                raise
            strict = False
    if not strict:
        proof(ops, nq, x, y, False)
        proof(ops, nq, y, x, False)
    ccz = sum(o[0] == "CCZ" for o in ops)
    ccx = sum(o[0] == "CCX" for o in ops)
    assert ccx + ccz == circuit.operation_statistics().num_toffoli_like
    muts = []
    for mut in [
        ("X", 0),
        ("X", ns),
        ("X", nq - 1),
        ("HMR", ns, 0),
        ("Z_POW", 0, 0.5),
        ("Z", 0, 0),
    ]:
        try:
            proof(ops + [mut], nq, x, y, strict)
        except (AssertionError, KeyError):
            muts.append(str(mut))
        else:
            raise ValueError(mut)
    for t in ["CCX", "HMR", "CZ"] + ["CCZ"] * bool(ccz):
        for i, op in enumerate(ops):
            if op[0] != t:
                continue
            try:
                proof(ops[:i] + ops[i + 1 :], nq, x, y, strict)
            except (AssertionError, KeyError):
                muts.append("delete %s @%d" % (t, i))
                break
        else:
            raise ValueError(t)
    return dict(
        path=p.relative_to(ROOT).as_posix(),
        sha256=sha(raw),
        delta_sha256=sha((x ^ y).tobytes()),
        strict_xor=bool(strict),
        ccx=ccx,
        ccz_if=ccz,
        expected=ccx + ccz / 2,
        qubits=nq,
        instructions=len(ops),
        hmr=sum(o[0] == "HMR" for o in ops),
        mutations_rejected=muts,
    )


def verify(folder, w, strict="auto", meta=None):
    start = time.monotonic()
    folder = ROOT / folder
    a = len(w)
    assert w.shape[1] % 5 == 0
    paths = [folder / f"angle_k_{i}.kmb" for i in range(w.shape[1] // 5)]
    prev = np.zeros((a, 5), "u1")
    rec = []
    for i, p in enumerate(paths):
        y = w[:, 5 * i : 5 * i + 5]
        rec.append(check(p, prev, y, strict))
        prev = y
    gc.collect()
    cs = c.load_circuits(folder)
    assert len(cs) == len(paths)
    assert all(x == circ(p) for x, p in zip(cs, paths))
    digest = sha(b"".join(p.read_bytes() for p in paths))
    if (folder / "submission.npz").exists():
        npz = folder / "submission.npz"
        digest = c.submission_sha256(cs, npz, np.load(folder / "tree_edges.npy"))
        assert np.array_equal(w, np.load(npz)["angle_words"])
    frac = sum(z["ccz_if"] for z in rec)
    bound = 2 * sum(z["expected"] for z in rec)
    batches = []
    for i in range(4):
        salt = f"V10-130-{i}"
        seed = c.initial_seed(digest, salt)
        out, layout, t = c.recover_words_from_circuits(
            cs, num_vectors=a, num_angles=w.shape[1], shots_per_address=16, seed=seed
        )
        assert np.array_equal(w, out) and layout.brot == 7 and layout.batch_size == 5
        assert abs(t - bound) < (frac * 0.05 if frac else 1e-10)
        batches.append(
            dict(
                salt=salt,
                seed=str(seed),
                shots_per_address_per_direction=16,
                toffoli_both=t,
                total_executed=round(t * 16 * a),
                peak=peak(),
            )
        )
    z = dict(
        A=a,
        ns=(a - 1).bit_length(),
        word_sha256_u8=sha(w.tobytes()),
        identity=digest,
        static_expectation_pass=bound / 2,
        observed_mean_pass=sum(b["toffoli_both"] for b in batches) / 8,
        official="dfthcsos.scoreinfra.circuits.recover_words_from_circuits",
        batches=batches,
        simulator="native Windows kickmix.Simulator",
        shots_per_address_per_direction=64,
        shots_each_direction_per_circuit=64 * a,
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        z_pow=0,
        records=rec,
        seconds=round(time.monotonic() - start, 3),
        peak=peak(),
        peak_commit=peak_commit(),
        details=meta,
    )
    save(folder / "audit.json", z)
    print(
        folder.name,
        z["static_expectation_pass"],
        z["observed_mean_pass"],
        z["seconds"],
        peak(),
        flush=True,
    )
    return z




