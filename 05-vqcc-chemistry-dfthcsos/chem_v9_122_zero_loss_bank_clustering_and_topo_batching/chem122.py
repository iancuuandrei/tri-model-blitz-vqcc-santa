# SPDX-License-Identifier: Apache-2.0
"""Native official FCIDUMP parse, shared immutable reference and official checker."""

from guard import *
from dfthcsos import verify as v
from dfthcsos.scoreinfra import reference as ref, dfthc_math as dm
import time, gc


def reference():
    file = ref.check_fcidump()
    pins = {
        Path(p).name: sha(p)
        for p in (
            file,
            ref.PACKAGED_FIXED_SHIFTS,
            ref.__file__,
            dm.__file__,
            v.__file__,
        )
    }
    raw = ref.load_reference(file)
    for arr in raw.values():
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False
    print("parsed", pins, peak(), flush=True)
    return raw, pins


def evaluate(src, raw):
    params = ref.load_factorization(src)
    params.update(ref.load_fixed_shifts())
    inp = v.SubmissionInputs(
        src, params, raw, *v.native_inputs(params), ref.UPPER_ENERGY
    )
    with np.load(src, allow_pickle=False) as z:
        a, e = z["angle_words"], z["tree_edges"]
        assert len(a) == inp.num_vectors and int(z["brot"]) == 7
    u = dm.reconstruct_u_vectors(a[76:] / 64, e).reshape(params["U"].shape)
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    assert np.max(abs(u - params["U"])) < 1e-12
    return v.evaluate_words(inp, a, e, 7)


def run(names):
    raw, pins = reference()
    for n in names:
        start = time.monotonic()
        p = family(n)
        src = FILES[n] if n in FILES else p / "submission.npz"
        a = evaluate(src, raw)
        rec = dict(
            raw_source=pins,
            file_sha256=sha(src),
            metrics=a,
            passed=bool(v.passes_accuracy(a)),
            rss_peak=peak(),
            seconds=time.monotonic() - start,
        )
        if "_" in n:
            origin = n.split("_")[0]
            before = json.loads((family(origin) / "chemistry.json").read_text())
            assert (
                before["file_sha256"] == sha(FILES[origin])
                and before["raw_source"] == pins
            )
            diff = {
                k: a[k] - before["metrics"][k]
                for k in (
                    "error_1",
                    "error_2",
                    "lambda_eff",
                    "Lambda",
                    "E_gap",
                    "E_SOS",
                )
            }
            rec.update(
                delta=diff,
                invariant=all(
                    abs(diff[k]) < 1e-12 for k in ("error_1", "error_2", "lambda_eff")
                ),
            )
        dump(p / "chemistry.json", rec)
        print(
            n,
            a,
            rec.get("delta"),
            rec["passed"],
            rec.get("invariant"),
            peak(),
            round(rec["seconds"], 2),
            flush=True,
        )
        gc.collect()


if __name__ == "__main__":
    run(sys.argv[1:])
