# SPDX-License-Identifier: Apache-2.0
"""Bounded #112 hybrid builds, with verified #100 incumbents where applicable."""

from guard import *
import v9_hybrid_compile as hc
from audit import verify, ends, save
from dfthcsos.scoreinfra import circuits as c

import gc, shutil, time


def base(n):
    p = family(n)
    if n in FILES:
        if not (p / "submission.npz").exists():
            shutil.copyfile(FILES[n], p / "submission.npz")
        assert sha(p / "submission.npz") == sha(FILES[n])
    with np.load(p / "submission.npz") as z:
        a = z["angle_words"]
        e = z["tree_edges"]
    np.save(p / "tree_edges.npy", e)
    return p, a


def build(n, selection=range(15)):
    p, a = base(n)
    for k in selection:
        t = time.monotonic()
        x, y = ends(a, k)
        dst = p / f"angle_k_{k}.kmb"
        if hc.cached(dst, x, y):
            continue
        origin = None
        if n == "champ":
            origin = AST / "release" / dst.name
        elif n not in FILES:
            src = n.split("_")[0]
            prev = family(src) / dst.name
            if prev.exists() and hc.cached(prev, x, y):
                origin = prev
        if origin:
            raw = origin.read_bytes()
            r = verify(raw, x, y, 12200 + k, strict=(n.split("_")[0] != "champ"))
            save(dst, raw, r | dict(engine="unchanged " + str(origin.parent.name)))
            print(
                n,
                k,
                "exact reuse",
                r["ccx"],
                round(time.monotonic() - t, 2),
                peak(),
                flush=True,
            )
        else:
            hc.compete(x, y, dst, seed=112, trials=3)
        gc.collect()


def recover(n):
    p, a = base(n)
    src = p / "submission.npz"
    edges = np.load(p / "tree_edges.npy")
    circs = c.load_circuits(p)
    digest = c.submission_sha256(circs, src, edges)
    seed = c.initial_seed(digest, "122-native")
    got, layout, both = c.recover_words_from_circuits(
        circs, num_vectors=len(a), num_angles=75, shots_per_address=64, seed=seed
    )
    assert np.array_equal(a, got) and layout.brot == 7 and layout.batch_size == 5
    from dfthcsos import verify as official

    with np.load(src) as z:
        inp = official.SubmissionInputs(
            src,
            {},
            dict(orbitals=76),
            *official.native_inputs(z),
            official.UPPER_ENERGY,
        )
    res = official.resource_costs(inp, circs, 7, both)
    receipts = [json.loads((p / f"angle_k_{i}.json").read_text()) for i in range(15)]
    for i, r in enumerate(receipts):
        x, y = ends(a, i)
        assert r["sha256"] == sha(p / f"angle_k_{i}.kmb") and r[
            "delta_sha256"
        ] == hc.sha((x ^ y).tobytes())
        assert (
            r["nq"] <= 128
            and r["z_pow"] == 0
            and r["mutations_total"] == r["mutations_rejected"] > 0
        )
    assert sum(r["ccx"] for r in receipts) * 2 == both and res["angles_within_cap"]
    record = dict(
        name=n,
        peak_rss=peak(),
        salt="122-native",
        seed=seed,
        shots_per_address=64,
        addresses=len(a),
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        submission_sha256=digest,
        npz_sha256=sha(src),
        words_sha256=hc.sha(got.astype("u1").tobytes()),
        tree_sha256=sha(p / "tree_edges.npy"),
        resources=res,
        ccx_pass=int(both / 2),
        ccx=[r["ccx"] for r in receipts],
        loaders=receipts,
    )
    dump(p / "recovered.json", record)
    print(n, record["ccx_pass"], record["ccx"], res["qubits"], peak(), flush=True)


if __name__ == "__main__":
    for n in sys.argv[2:]:
        if sys.argv[1] in ("build", "all"):
            build(n)
        if sys.argv[1] in ("recover", "all"):
            recover(n)
