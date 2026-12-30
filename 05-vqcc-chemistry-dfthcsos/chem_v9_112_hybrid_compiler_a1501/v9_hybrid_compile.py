# SPDX-License-Identifier: Apache-2.0
"""CPU compiler for seven-bit angle tables. Run with -B and assertions enabled."""

from audit import ends, verify, save, dynamic, sha, km
from engines import ROOT, D106, leader, d, w, np, pack, basehi, codec, peak, peak_commit
import sys, time, gc, io, hashlib, json
from follow112 import model, candidates47
import argparse, zipfile, math, shutil
from pathlib import Path
from types import SimpleNamespace

VROOT = ROOT.parents[1] / "data/official/verifiers"
BASE_SCORE = 259432880.4229087
NAMES = ("compressed", "trio", "pair")


def check_out(p):
    p = Path(p).resolve()
    if not p.is_relative_to(ROOT):
        raise ValueError("Output must remain inside #112")
    return p


def read_table(src):
    with np.load(src, allow_pickle=False) as z:
        a = z["angle_words"]
        assert (
            a.dtype == np.uint8
            and a.shape in ((1501, 75), (1588, 75))
            and a.max() < 128
            and int(z["brot"]) == 7
        )
    return a


def carrier_plan(x, y, seed=112):
    """Only independent invariant parity functions may be used. Zero
    parity never becomes free workspace or a known arbitrary input."""
    a = (x >> 6) ^ ((x >> 5) & 1)
    b = (y >> 6) ^ ((y >> 5) & 1)
    H = (len(y) + 7) // 8
    S = d._span(basehi(H, 3).values())
    cs = {}
    cx = []
    delta = x ^ y
    for j in range(5):
        h = a[::8, j]
        if np.array_equal(a[:, j], b[:, j]) and np.array_equal(
            a[:, j], h[np.arange(len(y)) // 8]
        ):
            c = pack(h)
            if d._add(S, c) is None:
                cs[17 + 7 * j] = c
                cx.append(("CX", 16 + 7 * j, 17 + 7 * j))
                delta[:, j] &= 63
    if not cs:
        return None
    e, m = leader(delta, seed, carriers=cs, speed=2)
    return codec.encode_kmb(cx + e.ops + cx[::-1]), m | dict(
        engine="carrier38", components=e.stats, n_carriers=len(cs)
    )


def cached(dst, x, y):
    side = dst.with_suffix(".json")
    if not dst.exists() or not side.exists():
        return None
    r = json.loads(side.read_text())
    if not r.get("verified") or not r.get("formal_arbitrary_z"):
        return None
    if r["delta_sha256"] != sha((x ^ y).tobytes()):
        return None
    raw = dst.read_bytes()
    assert r["sha256"] == sha(raw) and r["shots_per_direction"] == len(x) * 64
    return raw, r


def compete(
    x,
    y,
    path,
    seed=112,
    cache=None,
    terminal=False,
    carrier=False,
    trials=3,
    deep=False,
):
    start = time.monotonic()
    delta = x ^ y
    X, fan, hi, lo, omitted = model(delta)
    info = dict(rank16=len(fan), omitted=omitted)
    best = cached(cache, x, y) if cache else None
    if best:
        info["dynamic"] = best[1]["ccx"]

    def consider(item, kind):
        nonlocal best
        if not item:
            return
        raw, r = item
        nq, _, ops = codec.decode_kmb(raw)
        cost = sum(op[0] == "CCX" for op in ops)
        if r["mode"] == "strict_xor":
            w.prove(ops, delta)
        info[kind] = cost
        if best is None or cost < best[1]["ccx"]:
            best = (raw, r | dict(ccx=cost))

    def attempt(fn, kind):
        try:
            consider(fn(), kind)
        except (
            ValueError,
            TypeError,
            ArithmeticError,
            AssertionError,
            RuntimeError,
            OSError,
        ) as exc:
            info[kind + "_error"] = repr(exc)

    if not best and len(fan) >= 29:
        attempt(lambda: dynamic(x, y, seed), "dynamic")
    if carrier:
        attempt(lambda: carrier_plan(x, y, seed), "carrier")
        if "carrier" not in info and "carrier_error" not in info:
            info["carrier"] = "no independent parity"
    if terminal or deep:

        def alt():
            e, m = leader(delta, seed=seed, terminal=True, speed=6 if deep else 3)
            return codec.encode_kmb(e.ops), m | dict(
                engine="terminal38", components=e.stats
            )

        attempt(alt, "terminal")
    # Compete the other families using their own verified mixed projections.
    winner, log = candidates47(delta, best[1]["ccx"] if best else 10000, trials=trials)
    info.update(log)
    consider(winner, "best47")
    if len(fan) < 29 and "dynamic" not in info:
        # Even with no wasted high products this fixed plan needs its mixed
        # input rank and all of its writes. Never price from a failed search.
        from fold112 import folded

        F, of, extra = folded(delta)

        rank = (
            len(
                d._span(
                    list(basehi(len(F), 3).values())
                    + [pack(col) for col in F.reshape(len(F), -1).T]
                )
            )
            - 9
        )
        # This branch uses the uncompressed pair cover. Count active
        # coefficient cells, since some projections can be identically zero.
        cells = int(np.count_nonzero(F[:, 1:].any(axis=0)))
        floor = rank + 4 + len(extra) + (cells + 1) // 2
        info["folded38_bound"] = floor
        if best is None or floor < best[1]["ccx"]:
            attempt(lambda: dynamic(x, y, seed), "folded38")
    if not best:
        raise RuntimeError(info)
    raw, meta = best
    if not meta.get("verified"):
        gc.collect()
        meta.update(
            verify(raw, x, y, seed=11300 + seed, strict=meta["mode"] == "strict_xor")
        )
    rec = meta | dict(
        tournament=info,
        elapsed=round(time.monotonic() - start, 3),
        peak_rss=max(peak(), meta.get("peak_rss", 0)),
        peak_commit=max(peak_commit(), meta.get("peak_commit", 0)),
    )
    save(path, raw, rec)
    print(
        path.parent.name,
        path.stem,
        rec["engine"],
        rec["ccx"],
        rec["elapsed"],
        rec["peak_rss"],
        info,
        flush=True,
    )
    gc.collect()
    return rec


def official_metrics(src, replay):
    if not replay:
        return None
    payload = json.loads(Path(replay).read_text())
    digest = sha(src.read_bytes())
    match = [e for e in payload["checks"] if e["sha256"] == digest]
    if not match:
        return None
    ref = match[0]
    assert ref["strict_pass"] and ref["chemistry_pass"]
    for k, file in [
        ("costs", "scoreinfra/costs_prepare.py"),
        ("checker", "scoreinfra/dfthc_math.py"),
        ("parser", "scoreinfra/reference.py"),
        ("shifts", "FeMoCo76o113e.fixed_shifts.npz"),
        ("FCIDUMP", "FeMoCo76o113e.fcidump"),
    ]:
        with open(VROOT / "dfthcsos" / file, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == payload["inputs"][k]
    return ref["official"]


def summarize(src, out, replay=None):
    """Stream native circuits, keep their exact register and width metadata for resource_costs."""
    sys.path.insert(0, str(VROOT))
    from dfthcsos import verify as v

    a = read_table(src)
    digest = hashlib.sha256()
    arr = []
    layouts = []
    files = []
    total = 0
    for k in range(15):
        path = out / f"angle_k_{k}.kmb"
        rec = json.loads(path.with_suffix(".json").read_text())
        x, y = ends(a, k)
        assert rec["delta_sha256"] == sha((x ^ y).tobytes()) and rec["verified"]
        assert (
            rec["shots_per_direction"] == len(x) * 64
            and rec["mutations_total"] == rec["mutations_rejected"] > 0
        )
        assert rec["simulator_toffoli"] == [len(x) * 64 * rec["ccx"]] * 2
        assert (
            rec["z_pow"]
            == rec["word_errors"]
            == rec["phase_errors"]
            == rec["selection_errors"]
            == rec["scratch_errors"]
            == 0
        )
        raw = path.read_bytes()
        assert rec["sha256"] == sha(raw)
        circ = km.Circuit.from_file(io.BytesIO(raw), "kmb")
        assert (
            circ.operation_statistics().num_toffoli_like == rec["ccx"]
            and circ.num_qubits == rec["nq"] <= 128
        )
        layouts.append(
            SimpleNamespace(
                num_qubits=circ.num_qubits, register_data=circ.register_data
            )
        )
        f = io.BytesIO()
        circ.to_file(f, "kmb")
        digest.update(f.getvalue())
        del circ, f
        total += sum(rec["simulator_toffoli"]) // (64 * len(x))
        arr.append(rec | dict(k=k))
        files.append(path)
    with zipfile.ZipFile(src) as z:
        for key in ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges"):
            digest.update(z.read(key + ".npy"))
        (out / "tree_edges.npy").write_bytes(z.read("tree_edges.npy"))
    if src.resolve() != (out / "submission.npz").resolve():
        shutil.copyfile(src, out / "submission.npz")
    files.extend([out / "tree_edges.npy", out / "submission.npz"])
    (out / "SHA256SUMS.txt").write_text(
        "".join(f"{sha(f.read_bytes())}  {f.name}\n" for f in files)
    )
    with np.load(src) as z:
        inp = SimpleNamespace(w=z["W"], num_orbitals=76)
        assert np.prod(inp.w.shape[:2]) + 76 == len(a)
    res = v.resource_costs(inp, layouts, 7, total)
    metrics = official_metrics(src, replay)
    score = None
    bound = None
    if metrics:
        assert v.passes_accuracy(metrics) and not v.rejection_reason(metrics, res)
        score = v.score_from_metrics(metrics, res)
        bound = (
            math.ceil(
                (
                    BASE_SCORE / (res["qubits"] * metrics["lambda_eff"])
                    - res["heuristic_toffoli"]
                )
                / 2
            )
            - 1
        )
    result = dict(
        source=str(src),
        source_sha256=sha(src.read_bytes()),
        submission_sha256=digest.hexdigest(),
        metrics=metrics,
        resources=res,
        ccx_pass=total // 2,
        score=score,
        beat_limit=bound,
        loaders=arr,
        peak_rss=max(peak(), max(r["peak_rss"] for r in arr)),
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(src.name, total // 2, score, bound, result["peak_rss"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, default=D106 / "raw_replay.json")
    parser.add_argument("--batch", type=int, nargs="+", choices=range(15))
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="also try a multi-point terminal extension",
    )
    parser.add_argument(
        "--deep",
        action="store_true",
        help="allow longer one-product searches with the terminal extension",
    )
    parser.add_argument(
        "--schedule106",
        action="store_true",
        help="replay the extra terminal trials used on compressed B1/B6",
    )
    parser.add_argument(
        "--carrier",
        action="store_true",
        help="also allow reachable-state high controls",
    )
    parser.add_argument("--seed", type=int, default=112)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse previously checked strict results for this transition",
    )
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--cache", type=Path, help="directory of verified strict dynamic candidates"
    )
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    out = check_out(args.out)
    a = read_table(src)
    extra = args.schedule106 and sha(src.read_bytes()) == sha(
        (D106 / "exports/15_95_29_compressed.npz").read_bytes()
    )
    if not args.summary_only:
        for k in args.batch or range(15):
            dst = out / f"angle_k_{k}.kmb"
            x, y = ends(a, k)
            if args.resume and cached(dst, x, y):
                continue
            compete(
                x,
                y,
                dst,
                args.seed,
                args.cache / dst.name if args.cache else None,
                args.terminal or (extra and k == 6),
                args.carrier,
                args.trials,
                args.deep or (extra and k == 1),
            )
    if not args.batch or args.summary_only:
        summarize(src, out, args.replay)


if __name__ == "__main__":
    main()
