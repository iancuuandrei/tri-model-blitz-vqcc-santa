#!/usr/bin/env python3
"""Run V155 clean-source Apache-2.0 post-pass chain on native Windows Python (affine -> pubpass -> pubc3q -> squeeze -> alap -> links+s7hop -> pubpass -> tmerge)."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
TOOLS = WORK / "v155_src/tools"
PY = sys.executable

def run_py(script, args, env_extra=None):
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    r = subprocess.run([PY, "-B", str(TOOLS / script)] + [str(a) for a in args], env=env, capture_output=True, text=True)
    dt = time.time() - t0
    print(f"[{script}] rc={r.returncode} ({dt:.1f}s)", flush=True)
    out = (r.stdout or "").strip()
    if out:
        for ln in out.splitlines()[-8:]:
            print("  " + ln, flush=True)
    if r.returncode != 0 and r.stderr:
        for ln in r.stderr.strip().splitlines()[-8:]:
            print("  ERR: " + ln, flush=True)
    return r

def postchain(in_kmb, out_dir):
    in_kmb = Path(in_kmb).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = out_dir / "s0_in.kmb"
    shutil.copyfile(in_kmb, cur)

    # 1. P1 Affine pass
    aff_json = out_dir / "affine1.json"
    s1 = out_dir / "s1_aff.kmb"
    run_py("invsqrt_pp_affine.py", [cur, aff_json])
    r = run_py("invsqrt_pp_affwrite.py", [cur, aff_json, s1])
    if s1.exists() and "CHECK PASS" in (r.stdout or ""):
        cur = s1

    # 2. Public fixed point (pubpass + pubc3q)
    for it in range(1, 5):
        changed = False
        a = out_dir / f"p1_a_{it}.kmb"
        r = run_py("invsqrt_pp_pubpass.py", [cur, a, 6])
        if a.exists() and "CHECK against the input PASS" in (r.stdout or ""):
            cur = a
            changed = True
        b = out_dir / f"p1_b_{it}.kmb"
        r = run_py("invsqrt_pp_pubc3q.py", [cur, b])
        if b.exists() and "CHECK PASS" in (r.stdout or ""):
            cur = b
            changed = True
        if not changed:
            break

    # 3. Service chain: affine -> squeeze (SQ_P1=1) -> alap -> links + s7hop
    aff2 = out_dir / "affine2.json"
    s2 = out_dir / "s2_aff.kmb"
    run_py("invsqrt_pp_affine.py", [cur, aff2])
    r = run_py("invsqrt_pp_affwrite.py", [cur, aff2, s2])
    if s2.exists() and "CHECK PASS" in (r.stdout or ""):
        cur = s2

    for k in range(1, 6):
        sq = out_dir / f"s3_sq_{k}.kmb"
        run_py("invsqrt_pp_squeeze.py", [cur, sq], {"SQ_P1": "1"})
        if sq.exists():
            cur = sq
        else:
            break

    alap = out_dir / "s4_alap.kmb"
    r = run_py("invsqrt_pp_alap.py", [cur, alap])
    if alap.exists() and "CHECK PASS" in (r.stdout or ""):
        cur = alap

    links = out_dir / "links.json"
    hop = out_dir / "s5_hop.kmb"
    run_py("invsqrt_pp_links.py", [cur, links, 0])
    r = run_py("invsqrt_fc_s7hop.py", [cur, links, hop], {"FC_RELAX_ALL": "1"})
    if hop.exists() and "CHECK PASS" in (r.stdout or ""):
        cur = hop

    # 4. Second public fixed point
    for it in range(1, 5):
        changed = False
        a = out_dir / f"p2_a_{it}.kmb"
        r = run_py("invsqrt_pp_pubpass.py", [cur, a, 6])
        if a.exists() and "CHECK against the input PASS" in (r.stdout or ""):
            cur = a
            changed = True
        b = out_dir / f"p2_b_{it}.kmb"
        r = run_py("invsqrt_pp_pubc3q.py", [cur, b])
        if b.exists() and "CHECK PASS" in (r.stdout or ""):
            cur = b
            changed = True
        if not changed:
            break

    # 5. T-fold merge
    tf = out_dir / "s6_tfold.kmb"
    r = run_py("invsqrt_fc_s7tmerge.py", [cur, tf])
    if tf.exists() and "CHECK against the input PASS" in (r.stdout or ""):
        cur = tf

    final = out_dir / "final.kmb"
    shutil.copyfile(cur, final)
    print(f"=== FINAL: {final} ===", flush=True)
    return final

if __name__ == "__main__":
    if sys.argv[1] == "--compact":
        from compact_pass import optimize
        optimize(*sys.argv[2:])
        raise SystemExit(0)
    in_kmb = sys.argv[1]
    out_dir = sys.argv[2]
    postchain(in_kmb, out_dir)
