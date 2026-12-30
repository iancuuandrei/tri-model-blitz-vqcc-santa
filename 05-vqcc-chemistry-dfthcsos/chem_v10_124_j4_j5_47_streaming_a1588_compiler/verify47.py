# SPDX-License-Identifier: Apache-2.0
"""Independent symbolic HMR proof on decoded KMBs and official recovery."""

from guard import ROOT, peak, peak_commit
from stream47 import km, official, sha, save, load, np, d, signok
from pathlib import Path
import gc, time, io


def serialize(ops, j):
    text = []
    for i, (name, start, size) in enumerate(
        [("selection", 0, 11)] + [(f"word_{k}", 11 + 7 * k, 7) for k in range(j)]
    ):
        text += [f"APPEND_TO_REGISTER q{q} r{i}" for q in range(start, start + size)]
        text.append(f'REGISTER r{i} "{name}"')
    for tag, *args in ops:
        if tag == "HMR":
            text.append(f"HMR q{args[0]} b{args[1]}")
        else:
            suffix = f" if b{args.pop()}" if tag in ("NEG", "Z", "CZ", "CCZ") else ""
            text.append(tag + "".join(f" q{i}" for i in args) + suffix)
    circ = km.Circuit("\n".join(text) + "\n")
    buf = io.BytesIO()
    circ.to_file(buf, "kmb")
    return buf.getvalue()


def decode(circ):
    ops = []
    for line in str(circ).splitlines():
        tag, *args = line.split()
        if tag in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if tag in ("NEG", "Z", "CZ", "CCZ"):
            assert args[-2] == "if"
        elif tag not in ("X", "CX", "CCX", "HMR"):
            raise ValueError(tag)
        ops.append((tag, *(int(t[1:]) for t in args if t != "if")))
    return ops


def prove(ops, nq, delta, mode):
    a, j = delta.shape
    public = 11 + 7 * j
    full = (1 << a) - 1
    # Above bit a-1 store formal independent z symbols. All nonlinear
    # inputs and every HMR phase term must be free of these symbols.
    init = [1 << (a + i) for i in range(7 * j)]
    if mode == "sign":
        assert signok(delta)
        for k in range(6, 7 * j, 7):
            init[k] = init[k - 1]
    sel = [d.pack((np.arange(a) >> b) & 1) for b in range(11)]
    q = sel + init + [0] * (nq - public)
    start = q.copy()
    goal = [u ^ v for u, v in zip(init, d.vectors(delta))]
    for want in [sel + goal + [0] * (nq - public), start]:
        phases = []
        for tag, *r in ops:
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
            else:
                assert tag in ("NEG", "Z", "CZ", "CCZ")
                v = full
                for t in r[:-1]:
                    assert q[t] >> a == 0
                    v &= q[t]
                phases[r[-1]] ^= v
        assert q == want and not any(phases)


def check(path, delta, mode):
    raw = path.read_bytes()
    circ = official.read_circuit(path)
    nq = circ.num_qubits
    assert nq <= 128 and "Z_POW" not in str(circ)
    ops = decode(circ)
    assert raw == serialize(ops, delta.shape[1])
    prove(ops, nq, delta, mode)
    rejects = []

    def rejects_mutation(name, bad, ref=delta):
        try:
            prove(bad, nq, ref, mode)
        except (AssertionError, IndexError):
            rejects.append(name)
            return True
        return False

    for op in [("X", 0), ("X", 11), ("CX", 11, 12), ("Z_POW", 0, 0.5), ("HMR", 11, 0)]:
        assert rejects_mutation(str(op), ops + [op])
    if nq > 11 + 7 * delta.shape[1]:
        assert rejects_mutation("scratch left set", ops + [("X", nq - 1)])
    if any(p[0] == "HMR" for p in ops):
        assert rejects_mutation("phase error", ops + [("Z", 0, 0)])
    for tag in ("CCX", "HMR", "CZ", "CCZ"):
        hits = [i for i, p in enumerate(ops) if p[0] == tag]
        if hits:
            assert any(
                rejects_mutation(f"delete {tag} at {i}", ops[:i] + ops[i + 1 :]) for i in hits
            )
    wrong = delta.copy()
    wrong[-1, -1] ^= 1
    assert rejects_mutation("last row reference", ops, wrong)
    nx = sum(o[0] == "CCX" for o in ops)
    nz = sum(o[0] == "CCZ" for o in ops)
    assert nx + nz == circ.operation_statistics().num_toffoli_like
    return dict(
        path=path.relative_to(ROOT).as_posix(),
        sha256=sha(raw),
        delta_sha256=sha(delta.tobytes()),
        mode=mode,
        ccx=nx,
        ccz_if=nz,
        expected=nx + nz / 2,
        qubits=nq,
        instructions=len(ops),
        hmr=sum(o[0] == "HMR" for o in ops),
        mutations_rejected=rejects,
        symbolic="U^2=I, independent outcomes, "
        + ("arbitrary z" if mode == "strict" else "all z with bit6=bit5 per word"),
    )


def chunks(words, j):
    prev = np.zeros((len(words), j), "u1")
    for i in range(0, words.shape[1], j):
        nxt = np.zeros_like(prev)
        batch = words[:, i : i + j]
        nxt[:, : batch.shape[1]] = batch
        yield i // j, prev, nxt
        prev = nxt


def audit(folder, words, j, mode, meta, identity=None, write=True, repeats=16):
    start = time.monotonic()
    records = []
    for k, x, y in chunks(words, j):
        rec = check(folder / f"angle_k_{k}.kmb", x ^ y, mode)
        assert rec["expected"] == meta[k]["expected"]
        records.append(rec | dict(plan=meta[k]))
    gc.collect()
    cc = official.load_circuits(folder)
    assert len(cc) == len(records)
    a = len(words)
    digest = sha(b"".join((ROOT / r["path"]).read_bytes() for r in records))
    mu = sum(r["expected"] for r in records)
    frac = sum(r["ccz_if"] for r in records)
    batches = []
    assert repeats in (4, 8, 16)
    for i in range(64 // repeats):
        salt = f"V10-124-{i}"
        seed = official.initial_seed(digest, salt)
        out, layout, t = official.recover_words_from_circuits(
            cc, num_vectors=a, num_angles=words.shape[1], shots_per_address=repeats, seed=seed
        )
        assert np.array_equal(words, out) and layout.brot == 7 and layout.batch_size == j
        assert abs(t - 2 * mu) < (0.06 * frac if frac else 1e-10)
        batches.append(
            dict(
                salt=salt,
                seed=str(seed),
                repeats=repeats,
                both=t,
                executed=round(t * repeats * a),
                recovered_u8_sha256=sha(out.astype("u1").tobytes()),
                peak_rss=peak(),
            )
        )
    z = dict(
        A=a,
        J=j,
        mode=mode,
        angles=words.shape[1],
        words_sha256=sha(words.tobytes()),
        digest_kmb=digest,
        expected_one_way=mu,
        observed_mean_one_way=sum(t["both"] for t in batches) / (2 * len(batches)),
        official="dfthcsos.scoreinfra.circuits.recover_words_from_circuits",
        repeats_each_direction=64,
        shots_per_circuit_per_direction=64 * a,
        recovery=batches,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        word_errors=0,
        z_pow=0,
        records=records,
        identity=identity,
        seconds=time.monotonic() - start,
        peak_rss=peak(),
        peak_commit=peak_commit(),
    )
    if write:
        save(folder / "audit.json", z)
    return z
