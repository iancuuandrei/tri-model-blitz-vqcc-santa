import faulthandler, sys, time
faulthandler.dump_traceback_later(40, repeat=True, file=sys.stderr)
import guard, femoco as f, gn, anneal, progressive
t0 = time.time()
ref = f.Ref()
print("ref", time.time() - t0, flush=True)
th, w, e, _ = anneal.start("cold43", "sat1e-04-cold43")
print("start", time.time() - t0, flush=True)
P = progressive.Progressive(ref, th, w, e, 7, log=lambda s: print(s, flush=True))
print("init", time.time() - t0, flush=True)
P.pool, P.urgency = 2.0, 30.0
P.freeze(1024)
print("frozen", time.time() - t0, P.rms, 1e3 * P.val**0.5, flush=True)
import numpy as np
for k in range(3):
    ok = P.stage(np.zeros(P.theta.shape), 60, tol=0.03)
    print("step", k, ok, time.time() - t0, 1e3 * P.val**0.5, P.cg, flush=True)
