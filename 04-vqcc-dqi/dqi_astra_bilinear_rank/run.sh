#!/usr/bin/env bash
# Run from WSL2. All writes, including compiler temporaries, remain here.
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export OMP_THREAD_LIMIT=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
build() {
    for name in walk all_pairs cyclic a3_orbits a4_orbits; do
        flags=()
        if [[ "$name" == all_pairs ]]; then flags=(-mprefer-vector-width=512); fi
        g++ -std=c++20 -O3 -march=native -Wall -Wextra "${flags[@]}" "$name.cpp" -o "$name"
    done
}
seeds() {
    "$py" fields.py
    "$py" extras.py
}
search() {
    # Three processes at most, each a single-threaded binary.
    (
        ./walk results/a1 650000000 239701 100000 10 seeds/a1_crt*.txt seeds/a1_ec*.txt
        ./walk results/ag3 140000000 239713 100000 10 seeds/a3_g2_*.txt
        ./walk results/ag4 140000000 239714 100000 14 seeds/a4_g2_*.txt
        ./walk results/ag1 70000000 239711 100000 10 seeds/a1_g2_*.txt
    ) & p1=$!
    (
        ./walk results/a2 650000000 239702 100000 14 seeds/a2_*.txt
        ./walk results/a3 550000000 239703 100000 10 seeds/a3_ec*.txt
    ) & p2=$!
    (
        ./walk results/a4 550000000 239704 100000 14 seeds/a4_tower*.txt
        ./walk results/dot4 170000000 239724 100000 10 seeds/dot4_*.txt
        ./walk results/dot8 100000000 239728 100000 10 seeds/dot8_*.txt
        ./walk results/dot2 160000000 239722 100000 16 seeds/dot2_*.txt
    ) & p3=$!
    failed=0
    for p in "$p1" "$p2" "$p3"; do wait "$p" || failed=1; done
    return "$failed"
}
smoke() {
    for key in a1 a2 a3 a4 dot2 dot4 dot8 leaf8; do
        case "$key" in
            a1) args=(seeds/a1_crt*.txt seeds/a1_ec*.txt) ;;
            a3) args=(seeds/a3_ec*.txt) ;;
            a4) args=(seeds/a4_tower*.txt) ;;
            *) args=(seeds/"$key"*.txt) ;;
        esac
        cap=10
        if [[ "$key" == dot* || "$key" == leaf8 ]]; then cap=9; fi
        ./walk "results/test_$key" 200000 1277 101 "$cap" "${args[@]}"
    done
}
symmetry() {
    "$py" leaf_bound.py
    "$py" orbits.py
    "$py" a3_orbits.py
    "$py" a4_orbits.py
    "$py" finish_a4.py
    "$py" proof_checks.py
}
verify() {
    "$py" audit.py
    "$py" emit.py
    "$py" simulate.py
    "$py" checks.py
    "$py" report.py
}
case "${1:-verify}" in
    build) build ;;
    seeds) seeds ;;
    smoke) smoke ;;
    search) search ;;
    symmetry) symmetry ;;
    verify) verify ;;
    all) build; seeds; smoke; search; symmetry; verify ;;
    *) echo 'usage: bash run.sh [build|seeds|smoke|search|symmetry|verify|all]' >&2; exit 2 ;;
esac
