#!/bin/bash
# usage: bash r2_run_showdown.sh BASIN BUDGET "arm1 arm2 ..." [tree]   -- 4 single-threaded processes at a time
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
B=$1; T=$2; TREE=${4:-astra}
printf '%s\n' $3 | xargs -P 4 -I{} sh -c "python -B r2_showdown.py $B {} $T $TREE > logs/r2_sd_${B}_{}_${TREE}.log 2>&1"
