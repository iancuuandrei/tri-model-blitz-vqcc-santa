#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p .temp
export TMPDIR="$PWD/.temp"
src="${KICKMIX_SRC:-../third_party/Qualtran/kickmix/src}"
k="$src/kickmix"
g++ -std=c++20 -O3 -march=native -fno-strict-aliasing \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -I"$src" \
    qualtran_replay.cpp "$k"/circuit/{circuit,op_type,circuit_util,mutable_circuit}.cc \
    "$k"/mem/{util,monotonic_arena}.cc "$k"/id/{bit_id,qubit_id}.cc "$k"/util/{binary_file_tools,fixed_precision_angle_128,fixed_width_int}.cc \
    "$k"/sim/sim.cc -o .temp/qualtran_replay
