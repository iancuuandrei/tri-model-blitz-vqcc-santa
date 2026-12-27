import sys, os, subprocess
from elflib import *
from run_wm import *
PZ = load_puzzles(); SUB = load_sub()
EXE = os.path.join(HERE, "wm3.exe")
def run(pid, frac, ns, D, thr=4, deep=0, nodiv=0, seed=1):
    P = PZ[pid]; prog = SUB[pid]; step = int(len(prog) * frac)
    live, allv, need = window_at(P, prog, step)
    os.makedirs("work", exist_ok=True)
    inp = f"work/{pid}_win{int(frac*100)}.in"
    dump_puzzle(P, inp, pool=live, targets=need)
    rem_ops = len(prog) - step
    print(f"### {pid} step {step}/{len(prog)} live={len(live)} remaining targets={len(need)} frontier ops left={rem_ops} => {rem_ops/max(1,len(need)):.2f} ops/target")
    sys.stdout.flush()
    r = subprocess.run([EXE, "capacity", inp, str(ns), str(D), str(thr), str(seed), str(deep), str(nodiv)], capture_output=True, text=True)
    print(r.stdout); sys.stdout.flush()
if __name__ == "__main__":
    a = sys.argv
    run(a[1], float(a[2]), int(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 4, int(a[6]) if len(a) > 6 else 0, int(a[7]) if len(a) > 7 else 0)
