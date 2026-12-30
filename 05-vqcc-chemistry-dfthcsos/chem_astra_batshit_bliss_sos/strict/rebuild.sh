#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Run in a freshly extracted source directory. No submitted circuit is an input.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export PYTHONHASHSEED=0
P="$VQ_PYTHON"
"$P" -c 'assert __debug__;import kickmix,numpy; print("NumPy",numpy.__version__,"kickmix",kickmix.__file__)'
opts=(-std=c++20 -march=native -O3)
so() { g++ "${opts[@]}" -fPIC -shared "$1.cc" -o "$2.so"; }
native() {
  so inherited/cuts cuts
  so subalgebra subalgebra
  so narrow libnarrow
  so finish libfinish
  so pad libpad
  g++ "${opts[@]}" relation.cc -o relation
  g++ "${opts[@]}" erase.cc -o erase
}
solve() {
  native
  mkdir -p deep
  "$P" -u recover.py . 2 3 4 6 8 9 10 12 13 14
  "$P" -u compose.py dump
  ./erase 6500 deep/choice 2 3 4 6 8 9 10 12 13 14
  "$P" -u pointplans.py deep points
  "$P" -u solve143.py generic 4 0 1 5 7 11
  "$P" -u emit.py inherited/guarded.npz rebuilt points generic
  "$P" -u negative.py rebuilt
  "$P" check.py rebuilt winner
}
strict() {
  native
  "$P" c4.py
  mkdir -p own-work/inherited
  cp -- *.py *.so relation own-work/
  cp -- inherited/*.py own-work/inherited/
  cp -- own/factor.npz own-work/inherited/guarded.npz
  (cd own-work && "$P" -u solve143.py generic 4 0 1 5 7 11)
  "$P" -u emit.py own/factor.npz rebuilt-strict own own-work/generic
  "$P" -u negative.py rebuilt-strict
  "$P" check.py rebuilt-strict strict
}
default=solve
if [[ ! -f spaces.json ]]; then default=strict; fi
case "${1:-$default}" in
  solve) solve ;;
  strict) strict ;;
  all) solve; strict ;;
  admit) solve; bash admit.sh rebuilt ;;
  *) echo "Use solve, strict, all or admit"; exit 2 ;;
esac
