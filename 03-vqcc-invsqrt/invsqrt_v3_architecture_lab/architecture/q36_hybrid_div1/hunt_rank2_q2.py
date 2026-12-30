import os, sys, time, json, random
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
for p in (
    ROOT / "architecture" / "q36_hybrid_div1",
    ROOT / "architecture" / "q36_back_end",
    ROOT / "architecture" / "council58" / "skip",
    ROOT / "architecture" / "council58" / "skip" / "vendor",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from folded import correction
from rare import cols
import bm_opt, endpoint_opt
from opt_taps_hyb import adjust_pre_div2_hyb

H_CORR = correction()
top = json.loads((ROOT / "architecture" / "q36_hybrid_div1" / "top_taps_hyb.json").read_text())

x255 = np.arange(1, 256, dtype=np.int64)
k_r, q_in, P, _, k_orig = adjust_pre_div2_hyb(x255)
u255 = 2 * P + H_CORR[(P >> 7) + 2048]
v255 = q_in - 128
yk8 = (k_orig >= 8).astype(np.uint8)

for idx in range(min(3, len(top))):
    cand = top[idx]
    taps = {k: tuple(v) for k, v in cand["taps"].items()}
    y255, r255 = bm_opt.adjusted(q_in, u255, k_r, taps=taps)
    post = cols(y255, 25) + cols(v255, 3) + cols(r255, 2)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in post])
    t0 = time.time()
    rng = random.Random(1000 + idx)
    best_q1 = endpoint_opt._search_dual_q1(X, yk8, rng, n_u=3500)
    top_survs = [b[0] for b in best_q1[:10]]
    print(f"Cand #{idx} (M={cand['margin']:,}, ph={cand['phase']:.4f} T): best q1_neg_surv={top_survs[:6]} [{time.time()-t0:.1f}s]", flush=True)
    hit = None
    for q_idx, (surv, l0_m, la_m, lb_m) in enumerate(best_q1[:20]):
        if surv > 60:
            continue
        q1_v = endpoint_opt._eval_mask(X, l0_m) ^ (endpoint_opt._eval_mask(X, la_m) & endpoint_opt._eval_mask(X, lb_m))
        s_ix = np.flatnonzero(q1_v == 1)
        r2 = endpoint_opt._try_rank2_q2(X[s_ix], yk8[s_ix], rng, n_trials=4000)
        if r2 is not None:
            print(f"  *** RANK-2 Q2 HIT!! cand #{idx}, q1_idx={q_idx}, surv={surv} [{time.time()-t0:.1f}s] ***", flush=True)
            hit = dict(idx=idx, surv=surv, q1_masks=[int(l0_m), int(la_m), int(lb_m)], q2_masks=[int(z) for z in r2])
            break
    if hit is not None:
        (ROOT / "architecture" / "q36_hybrid_div1" / "rank2_q2_hit.json").write_text(json.dumps(hit, indent=2) + "\n")
        break
    else:
        print(f"  No rank-2 Q2 on cand #{idx} [{time.time()-t0:.1f}s]", flush=True)
