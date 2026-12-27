#!/bin/bash
cd /d/tri-model-blitz/03-santa-2026-elf-calc/official_arena/claude_opus55_compiler_sub118k
# wait for the orphaned assemble (after dag1) to finish
python py/assemble.py > logs/assemble_after_dag1.log 2>&1
cp submission_opus55_compiler.csv out/best_after_dag1.csv
out/opus55_v4.exe --mode pipe --variants q8 --secs 50 --base out/best_after_dag1.csv --hints out/hints3.json --out out/pipe_mixed1.csv --log logs/pipe_mixed1.tsv --threads 8 --only out/ids_mixed.txt > logs/pipe_mixed1.log 2>&1
out/opus55_v4.exe --mode pipe --variants q8 --secs 45 --seed 5 --base out/pipe_mixed1.csv --hints out/hints3.json --out out/pipe_dag2.csv --log logs/pipe_dag2.tsv --threads 8 --only out/ids_dag2.txt > logs/pipe_dag2.log 2>&1
out/opus55_v4.exe --mode lns --secs 60 --seed 9 --base out/pipe_dag2.csv --out out/polish_dagwin.csv --log logs/polish_dagwin.tsv --threads 8 --only out/ids_dagwin.txt > logs/polish_dagwin.log 2>&1
python py/assemble.py > logs/assemble_after_dag2.log 2>&1
echo CHAIN2_DONE > logs/chain2.done
