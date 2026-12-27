"""Reproduce the search, resource audit, gate exports and exact replay."""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from math import isqrt
from pathlib import Path
import statistics
import time
import numpy as np

from engine import Simulator
from engine.native import Replay, LIB, build
from engine.kmb import encode, price, text_format
from invsqrt import Spec, baseline, compile_circuit, fixed, ticks
from search import V2, V3, predict, samples, search

ROOT = Path(__file__).resolve().parent


def reference(domain):
    """floor(2^65/sqrt(x)), split across a uint64 turn word and one guard bit."""
    mask = (1 << 64)-1
    v = (isqrt((1 << 130)//int(x)) for x in domain)
    return np.fromiter((((a >> 1) & mask, a & 1) for a in v),
                       dtype=[("word", "<u8"), ("odd", "u1")], count=len(domain))


def verify(spec, plan, gate_run, domain, ref):
    """Compare every phase bit, exact integer acceptance and real error in turns."""
    width = plan.b + spec.n_p
    p, q = spec.epsilon.as_integer_ratio()
    lower = ((q-p) << width)**2
    upper = ((q+p) << width)**2
    max_error = max_rel = squares = seconds = 0.
    min_slack = 1.
    worst_x = None
    for start in range(0, len(domain), 131072):
        x = domain[start:start+131072]
        truth = ref[start:start+len(x)]
        t = time.perf_counter()
        actual = gate_run(x)
        seconds += time.perf_counter()-t
        y = fixed(spec, plan, x)
        expected = y << (64-width)
        if not np.array_equal(actual, expected):
            raise ArithmeticError(f"phase bit mismatch at x={x[actual != expected][0]}")
        # Squaring is order preserving on these nonnegative values. No floating
        # point or isqrt rounding can admit an out-of-tolerance real phase.
        for value, word in zip(x.tolist(), y.tolist()):
            if not lower <= value*(word*q)**2 <= upper:
                raise ArithmeticError(f"real tolerance failure at x={value}")
        diff = (actual-truth["word"]).view(np.int64)
        error = np.abs(diff.astype(float)-0.5*truth["odd"]) * 2.**-64
        rel = error*np.sqrt(x)
        slack = spec.epsilon/np.sqrt(x)-error
        if not np.all(slack > 0):
            raise ArithmeticError("no u64 margin")
        if float(np.max(rel)) > max_rel:
            max_rel = float(np.max(rel))
            worst_x = int(x[np.argmax(rel)])
        max_error = max(max_error, float(np.max(error)))
        min_slack = min(min_slack, float(np.min(slack)))
        squares += float(np.sum(error**2))

    # Additional zero extension outside the competition plus the requested
    # low-bit regression. Zero is assigned the identity, never included in RMS.
    low = np.arange(min(1024, spec.maximum+1), dtype=np.uint64)
    if not np.array_equal(gate_run(low), ticks(spec, plan, low)) or gate_run([0])[0] != 0:
        raise ArithmeticError("low-input regression")
    return dict(max_abs_err=max_error, rms_err=float(np.sqrt(squares/len(domain))),
                max_relative_err=max_rel, worst_relative_x=worst_x,
                minimum_slack_turns=min_slack, clean_uncompute_verified=True,
                output_bits_match=True, checked_positive_inputs=len(domain),
                low_regression_including_zero=len(low), replay_seconds=seconds)


def export_one(folder, spec, plan, domain, ref, python_only, suffix=""):
    name = plan.variant + (f"_d{plan.degree}" if plan.variant.startswith("v1") else "") + suffix
    stem = folder/name
    print("Compiling", name, flush=True)
    circuit = compile_circuit(spec, plan)
    counts = circuit.counts()
    if not plan.newton:
        for key, value in predict(spec, plan).items():
            if counts[key] != value:
                raise AssertionError((key, value, counts[key], plan))

    ir = json.dumps(dict(input_qubits=circuit.x, n_p=spec.n_p, plan=asdict(plan),
                         gates=circuit.gates), separators=(",", ":")).encode()
    packed = gzip.compress(ir, compresslevel=3, mtime=0)
    stem.with_suffix(".json.gz").write_bytes(packed)
    saved = json.loads(gzip.decompress(packed))["gates"]
    if python_only:
        def replay(x):
            return Simulator(spec.width, x).run(saved)
    else:
        replay = Replay(spec.width, saved)
    times = []
    probe = domain[:8192]
    for _ in range(5):
        start = time.perf_counter()
        r = replay(probe)
        times.append(time.perf_counter()-start)
    if not np.array_equal(r, Simulator(spec.width, probe).run(saved)):
        raise ArithmeticError("native replay disagrees with Python")
    audit = verify(spec, plan, replay, domain, ref)
    binary, stats = encode(circuit)
    if stats["Q_peak"] != counts["native_Q"] or stats["N_Toffoli"] != counts["native_Toffoli"]:
        raise ArithmeticError("KMB resources disagree with IR")
    stem.with_suffix(".kmb").write_bytes(binary)
    with stem.with_suffix(".kmx").open("w", encoding="ascii", newline="\n") as out:
        for line in text_format(circuit):
            out.write(line + "\n")
    stats = price(stats, audit["minimum_slack_turns"])
    print(name, counts["C_fusion"], stats["C_fusion_modeled"], audit["max_relative_err"],
          audit["replay_seconds"], flush=True)
    return dict(name=name, plan=asdict(plan), **counts, **audit, kickmix=stats,
                benchmark_inputs=len(probe), median_replay_ms=1000*statistics.median(times),
                artifact_stem=stem.relative_to(ROOT).as_posix(),
                kmb_sha256=hashlib.sha256(binary).hexdigest(),
                ir_gzip_sha256=hashlib.sha256(packed).hexdigest())


def experiment(spec, folder, python_only):
    full = spec.n_p <= 10
    domain = np.arange(1, spec.maximum+1, dtype=np.uint64) if full else samples(spec)
    folder.mkdir(exist_ok=True, parents=True)
    if not full:
        np.save(folder/"inputs.npy", domain)
    print("Search", spec, len(domain), flush=True)
    plans, rows, fronts = search(spec, domain)
    (folder/"search.json.gz").write_bytes(gzip.compress(
        json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
    ref = reference(domain)
    out = []
    jobs = [(p, "") for p in (baseline(spec), *plans)]
    # Include the runner-up trade-offs even if they lose the product minimum.
    for variant, prop, suffix in [(V2, "lam", "_two_lanes"), (V3, "eager", "_eager")]:
        winner = next(p for p in plans if p.variant == variant)
        extra = replace(winner, **{prop: 2 if prop == "lam" else True})
        if extra != winner:
            jobs.append((extra, suffix))
    for plan, suffix in jobs:
        out.append(export_one(folder, spec, plan, domain, ref, python_only, suffix))
        (folder/"verified.json").write_text(json.dumps(out, indent=2)+"\n")
    return dict(spec=asdict(spec), input_width=spec.width, max_x=spec.maximum,
                coverage="exhaustive" if full else "sampled", inputs=len(domain),
                grid_rows=len(rows), pareto=fronts, variants=out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--np", type=int, nargs="+", default=[10, 16])
    parser.add_argument("--epsilon", type=float, default=2.**-24)
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--output", default="results_astra.json")
    args = parser.parse_args()
    path = (ROOT/args.output).resolve()
    if path.parent != ROOT or path.suffix != ".json":
        raise ValueError("use a JSON filename within astra_optimizer")
    if not args.python_only and (not LIB.exists() or
            LIB.stat().st_mtime < (ROOT/"engine/replay.cpp").stat().st_mtime):
        build()
    results = dict(schema=1, verifier="Astra logical replay with symbolic HMR branch signs",
                   score_model="Supplied catalytic gradient, b-2 Toffolis and clean carries. "
                   "Kickmix uses native Z_POW and modeled synthesis. No Kaggle receipt.",
                   backend="python" if args.python_only else "cpp20", experiments=[])
    for n in args.np:
        spec = Spec(n, args.epsilon)
        folder = ROOT/"gates"/("np"+str(n) if path.name == "results_astra.json"
                               else path.stem+"_np"+str(n))
        results["experiments"].append(experiment(spec, folder, args.python_only))
        path.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
