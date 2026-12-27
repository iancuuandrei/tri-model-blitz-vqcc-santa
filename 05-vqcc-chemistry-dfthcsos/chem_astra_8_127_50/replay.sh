#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run with bash replay.sh [rebuild|emit|train|verify|audit|search]. No network required.
set -euo pipefail
cd "$(dirname "$0")"
torch_python="${VQ_PYTHON:-$HOME/opus55_venv/bin/python}"
gpu() { CPUS=11 bash run.sh "$torch_python" -u "$@"; }
run_planner() { CPUS=10 bash run.sh build/plan words.npy "$1" --no-wires --engine "$2" --tries "$3" --k "$4" > "$1.json" 2> "$1.log"; }
generic=0,1,5,7,11
coded=2,3,4,6,8,9,10,12,13,14
all=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14
case "${1:-rebuild}" in
  rebuild)
    # The shipped guarded weights are deterministic inputs for the loader rebuild.
    gpu build.py
    VQ_E38_EARLY=16 VQ_E38_PEEL=0 VQ_E38_BUDGET=13 run_planner plans best 2 3,0,1,2
    VQ_E38_EARLY=30 VQ_E38_PEEL=1 VQ_E38_BUDGET=17 run_planner clean38 38 2 "$all"
    run_planner clean47 47 8 "$coded"
    VQ_E38_EARLY=22 VQ_E38_PEEL=1 VQ_E38_BUDGET=16 VQ_E38_ANCHORS=5 run_planner short38 38 8 "$coded"
    VQ_E38_EARLY=27 VQ_E38_PEEL=1 VQ_E38_BUDGET=17 VQ_E38_ANCHORS=3 run_planner alt38 38 8 "$generic"
    gpu emit.py guarded.npz replay plans clean38 clean47 short38 alt38
    gpu qhdl_screen.py replay
    gpu qualify.py replay
    ;;
  train)
    # Stages write local checkpoints. The original source table stays read-only.
    gpu chem.py
    gpu init.py 8 127 50
    gpu train.py 8 127 50 init8_127_50.npz scratch --cont 10 --steps 190 --fix 0
    gpu train.py 9 127 44 public slim --cont 0 --steps 170 --fix 3
    gpu train.py 8 127 50 public primary --cont 16 --steps 190 --fix 0
    gpu sweep.py
    gpu progressive.py main_cont.npz ordered
    gpu rank2.py slim_fix.npz slim_discrete --cycles 8 --sweeps 24 --iters 125
    gpu rank2.py main_fix.npz main_discrete --cycles 6 --sweeps 22 --iters 150
    gpu projected.py slim_discrete.npz slim_projected.npz
    gpu - <<'PY'
from projected import projected
for src,out,n in [('slim_projected','near44',18),('main_discrete','near50',8),('extra_fix','near51',7),('wide_fix','near48',7)]:
    projected(src+'.npz',out+'.npz',n,14)
PY
    gpu finish.py public.npz retrained_guard.npz --guard
    gpu checks.py
    gpu screen.py
    gpu onebody.py
    gpu rotate.py guarded near44_polish near50_polish near51_polish near48_polish
    gpu recheck.py
    ;;
  emit)
    gpu emit.py guarded.npz replay plans clean38 clean47 short38 alt38
    gpu qhdl_screen.py replay
    gpu qualify.py replay
    ;;
  verify) bash verify.sh "${2:-best}" ;;
  audit) gpu checks.py; gpu negative.py "${2:-best}"; gpu qhdl_screen.py "${2:-best}"; gpu qualify.py "${2:-best}" ;;
  search)
    # Generate new plans for an arbitrary feasible numerical trial with U,
    # angle_words and the six official arrays at the same width.
    gpu -c "from build import words; import sys; words(sys.argv[1], 'trial.npy')" "${2:?supply numerical NPZ}"
    CPUS=10 bash run.sh build/plan trial.npy trial_plans --no-wires --engine best --tries 8 >trial_plans.json
    gpu emit.py "$2" trial trial_plans
    gpu qhdl_screen.py trial
    gpu qualify.py trial
    ;;
  *) exit 2 ;;
esac
