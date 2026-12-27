#!/bin/bash
# Sequential chain: wait for dag pass 1, then mixed pass, then dag pass 2.
cd /d/tri-model-blitz/03-santa-2026-elf-calc/official_arena/claude_opus55_compiler_sub118k
while tasklist 2>/dev/null | grep -q opus55_v2.exe; do sleep 20; done
python py/assemble.py > logs/assemble_after_dag1.log 2>&1
cp submission_opus55_compiler.csv out/best_after_dag1.csv
out/opus55_v3.exe --mode pipe --variants q6 --secs 50 --base out/best_after_dag1.csv --hints out/hints2.json --out out/pipe_mixed1.csv --log logs/pipe_mixed1.tsv --threads 8 --only out/ids_mixed.txt > logs/pipe_mixed1.log 2>&1
python py/assemble.py > logs/assemble_after_mixed1.log 2>&1
cp submission_opus55_compiler.csv out/best_after_mixed1.csv
out/opus55_v3.exe --mode pipe --variants q6 --secs 40 --seed 5 --base out/best_after_mixed1.csv --hints out/hints2.json --out out/pipe_dag2.csv --log logs/pipe_dag2.tsv --threads 8 --only out/ids_dag.txt > logs/pipe_dag2.log 2>&1
python py/assemble.py > logs/assemble_after_dag2.log 2>&1
cp submission_opus55_compiler.csv out/best_after_dag2.csv
echo CHAIN1_DONE > logs/chain1.done
