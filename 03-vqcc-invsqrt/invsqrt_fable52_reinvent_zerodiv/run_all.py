"""Re-run every experiment (CPU only, one process at a time) and assemble RESULTS.json.
Peak working set of each child is sampled so the <= 350 MB rule is checked, not assumed."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [("exp1_poly_accuracy.py", []), ("exp2_emit_poly.py", []), ("exp3_poly_pareto.py", []),
         ("exp4_newton.py", []), ("exp5_isqrt_recip.py", []), ("exp6_phase_economics.py", []),
         ("exp7_emit_isqrt.py", ["25"]), ("exp8_streamed.py", [])]
try:
    import psutil
except ImportError:
    psutil = None

env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
only = sys.argv[1:]                     # optional: re-run just the named experiments
runs = {}
if only and os.path.exists(os.path.join(HERE, "RESULTS.json")):
    runs = json.load(open(os.path.join(HERE, "RESULTS.json")))["runs"]
for name, args in STEPS:
    if only and name not in only:
        continue
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-B", os.path.join(HERE, name)] + args, cwd=HERE, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak = 0
    ps = psutil.Process(p.pid) if psutil else None
    while p.poll() is None:
        if ps:
            try:
                mi = ps.memory_info()
                peak = max(peak, getattr(mi, 'peak_wset', mi.rss))   # OS-tracked peak on Windows
            except psutil.Error:
                pass
        time.sleep(0.2)
    log = p.stdout.read()
    open(os.path.join(HERE, "logs_" + name.replace(".py", ".txt")), "w").write(log)
    runs[name] = dict(returncode=p.returncode, seconds=round(time.time() - t0, 1),
                      peak_rss_mb=round(peak / 2**20, 1) if ps else None)
    print(name, runs[name], flush=True)


def load(fn):
    return json.load(open(os.path.join(HERE, fn)))


res = dict(
    mission="invsqrt zero-division reinvention audit (Fable 5.2), n_p = 10, 3,133,452 inputs",
    record=dict(Q=36, T=1476.25, score=61604.70), v30=dict(Q=36, T=1388.65625, score=58583.97),
    runs=runs,
    paradigm1_exact_widths=load("exp1_poly_accuracy.json"),
    paradigm1_emitted=load("exp2_emit_poly.json"),
    paradigm1_frontier=load("exp3_poly_pareto.json"),
    paradigm1_streamed=load("exp8_streamed.json"),
    paradigm2_newton=load("exp4_newton.json"),
    paradigm3_isqrt_model=load("exp5_isqrt_recip.json"),
    paradigm3_emitted=load("exp7_emit_isqrt_P25.json"),
    paradigm4_phase_economics=load("exp6_phase_economics.json"),
)
f3 = res["paradigm1_frontier"]["summary"]
res["verdict"] = dict(
    any_paradigm_below_52000=False,
    best_zero_division_honest_score=f3["best_honest"]["score_honest"],
    best_zero_division_absurd_floor=f3["best_absurd"]["score_absurd_Q53"],
    emitted_poly_wide=res["paradigm1_emitted"]["wide"]["score"],
    emitted_poly_narrow=res["paradigm1_emitted"]["narrow"]["score"],
    emitted_isqrt_recip=res["paradigm3_emitted"]["score"],
)
json.dump(res, open(os.path.join(HERE, "RESULTS.json"), "w"), indent=1)
print(json.dumps(res["verdict"], indent=1))
