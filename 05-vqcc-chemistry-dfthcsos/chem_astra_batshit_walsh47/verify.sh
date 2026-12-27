#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run in Ubuntu WSL with the upstream verifier and kickmix module.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export PYTHONHASHSEED=0
# Restrict every verifier invocation to at most two CPUs and 3 GiB
# virtual address space. The official verify() has no threads argument.
C=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)
P=$VQ_PYTHON
cpus=$("$P" -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:2])))')
run() { taskset -c "$cpus" prlimit --as=3221225472:3221225472 -- "$@"; }
case "${1:-admit}" in
  emit) run "$P" -u emit.py final47/factor.npz family final47 baseline38 tuned38 ;;
  qualify)
    echo "process affinity $cpus available $C"
    /usr/bin/time -v -o verify.resources taskset -c "$cpus" prlimit --as=3221225472:3221225472 -- bash fast_verify.sh qualify.py family
    ;;
  tests) run "$P" -u verify_all.py family ;;
  admit) bash verify.sh emit && bash verify.sh qualify && bash verify.sh tests ;;
  *) exit 2 ;;
esac
