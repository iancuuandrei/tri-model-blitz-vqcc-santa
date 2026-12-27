#!/bin/bash
cd /d/tri-model-blitz/03-santa-2026-elf-calc/official_arena/claude_opus55_compiler_sub118k
while [ ! -f logs/chain2.done ]; do sleep 30; done
python py/lists3.py > logs/lists3.log 2>&1
cp submission_opus55_compiler.csv out/best_after_chain2.csv
out/opus55_v4.exe --mode pipe --variants seeds --secs 90 --seed 11 --base out/best_after_chain2.csv --hints out/hints3.json --out out/pipe_close3.csv --log logs/pipe_close3.tsv --threads 8 --only out/ids_close3.txt > logs/pipe_close3.log 2>&1
out/opus55_v4.exe --mode lns --secs 60 --seed 13 --base out/pipe_close3.csv --out out/polish_won3.csv --log logs/polish_won3.tsv --threads 8 --only out/ids_won3.txt > logs/polish_won3.log 2>&1
out/opus55_v4.exe --mode lns --secs 20 --seed 17 --base out/polish_won3.csv --out out/polish_indep3.csv --log logs/polish_indep3.tsv --threads 8 --only out/ids_indep.txt > logs/polish_indep3.log 2>&1
python py/assemble.py > logs/assemble_after_chain3.log 2>&1
echo CHAIN3_DONE > logs/chain3.done
