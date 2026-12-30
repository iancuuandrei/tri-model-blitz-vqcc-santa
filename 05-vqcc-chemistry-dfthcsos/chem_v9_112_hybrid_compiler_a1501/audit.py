# SPDX-License-Identifier: Apache-2.0
"""Native checks on re-decoded files, formal word variables and independent random probes."""

from engines import ROOT, D106, codec, w, np, leader, peak, peak_commit
import sys, time
import gc, json, io
import kickmix as km
from native import official, sha


def verify(raw, x, y, seed=112, strict=True):
    nq, nb, ops = codec.decode_kmb(raw)
    assert nq <= 128 and codec.encode_kmb(ops) == raw
    delta = x ^ y
    if strict:
        w.prove(ops, delta)
    # Mutations are checked against the exact per-address problem.
    counters = codec.verify_kmb_full(
        raw,
        len(x),
        x,
        y,
        strict_xor=strict,
        run_mutations=False,
        run_kickmix=False,
        seed=seed,
    )
    if strict:
        mut = w.mutations(ops, delta)
    else:
        mut = 0
        for op in [
            ("X", 0),
            ("X", 11),
            ("X", 46),
            ("Z", 0, 0),
            ("HMR", 11, 0),
            ("Z_POW", 0, 0.5),
        ]:
            try:
                codec.simulate_symbolic(ops + [op], nq, nb, len(x), 11, 7, 5, x, y)
            except (AssertionError, IndexError):
                mut += 1
                continue
            raise ValueError("undetected mutation")
    del ops
    circ = km.Circuit.from_file(io.BytesIO(raw), "kmb")
    assert (
        circ.num_qubits == nq
        and circ.operation_statistics().num_toffoli_like == counters["ccx"]
    )
    A = len(x)
    layout = official.register_layout([circ])
    totals = [0, 0]
    for start in range(0, 64, 12):
        n = min(12, 64 - start)
        addr = np.tile(np.arange(A), n)
        bits = ((addr[None, :] >> np.arange(11)[:, None]) & 1).astype(bool)
        sim = km.Simulator(
            batch_size=len(addr),
            debug_print=False,
            counting_operations=True,
            seed=seed + start,
        )
        sim.use_same_registers_as(circ)
        for di, (inp, out) in enumerate(((x, y), (y, x))):
            sim.clear_for_shot()
            sim.clear_operation_statistics()
            sim.write_across_shots(layout.selection, bits)
            for j, word in enumerate(layout.words):
                sim.write_across_shots(
                    word,
                    ((inp[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                )
            sim.do(circ)
            official._check_state(sim, circ, layout, bits, "112")
            for j, word in enumerate(layout.words):
                assert np.array_equal(
                    sim.read_across_shots(word),
                    ((out[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                )
            totals[di] += int(sim.operation_statistics().num_toffoli_like)
        del sim
        peak()
    assert totals == [A * 64 * counters["ccx"]] * 2
    return counters | dict(
        verified=True,
        peak_rss=peak(),
        peak_commit=peak_commit(),
        shots_per_direction=A * 64,
        chunk_shots=12,
        simulator_toffoli=totals,
        phase_errors=0,
        selection_errors=0,
        word_errors=0,
        scratch_errors=0,
        mutations_total=mut,
        mutations_rejected=mut,
        formal_arbitrary_z=strict,
        delta_sha256=sha(delta.tobytes()),
        sim_seed=seed,
    )


def ends(a, k):
    return (
        (a[:, 5 * k - 5 : 5 * k].copy() if k else np.zeros_like(a[:, :5])),
        a[:, 5 * k : 5 * k + 5].copy(),
    )


def save(path, raw, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert meta["sha256"] == sha(raw)
    path.write_bytes(raw)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def dynamic(x, y, seed=112, speed=2.0):
    for attempt in range(3):
        try:
            e, m = leader(x ^ y, seed=seed + attempt * 113, speed=speed)
            w.prove(e.ops, x ^ y)
            return codec.encode_kmb(e.ops), m | dict(
                engine="paired_dynamic38", components=e.stats
            )
        except (ValueError, TypeError, AssertionError) as err:
            print("retry", seed, attempt, repr(err), flush=True)
    raise RuntimeError("No valid paired_dynamic38")


def run38(name, k, x, y, out):
    dst = out / name / f"angle_k_{k}.kmb"
    if dst.with_suffix(".json").exists():
        rec = json.loads(dst.with_suffix(".json").read_text())
        if (
            rec["delta_sha256"] == sha((x ^ y).tobytes())
            and sha(dst.read_bytes()) == rec["sha256"]
        ):
            return
    start = time.monotonic()
    raw, meta = dynamic(x, y)
    print(name, k, "compiled", meta, round(time.monotonic() - start, 2), flush=True)
    rec = verify(raw, x, y, 11200 + k)
    save(dst, raw, rec | meta)
    print(
        name,
        k,
        "verified",
        rec["ccx"],
        round(time.monotonic() - start, 2),
        peak(),
        flush=True,
    )
    gc.collect()


if __name__ == "__main__":
    import traceback

    for i, name in enumerate(["compressed", "trio", "pair"]):
        a = np.load(D106 / f"exports/15_95_29_{name}.npz")["angle_words"]
        for k in range(15):
            if (i * 15 + k) % 2 != int(sys.argv[1]):
                continue
            try:
                run38(name, k, *ends(a, k), ROOT / "dynamic")
            except Exception:
                traceback.print_exc()
