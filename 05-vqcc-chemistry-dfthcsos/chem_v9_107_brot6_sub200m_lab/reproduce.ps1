# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location -LiteralPath $PSScriptRoot
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:TMP=$env:TEMP=$env:TMPDIR=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
g++ -O3 -march=native -ffast-math -shared -static-libgcc -static-libstdc++ -o givens.dll givens.cpp
g++ -O3 -march=native -ffast-math -shared -static-libgcc -static-libstdc++ -o masked.dll masked.cpp
python -B -u lab.py
python -B -u atlas_brot6.py
python -B -u span6_solver.py start
python -B -u measure.py omp
python -B -u span6_solver.py omp power best 6 1920 2
python -B -u measure.py power
python -B -u joint.py joint:best:pivot:6:550 axes:best:axes:6:550 hybrid:best:hybrid:6:550 pairs:best:pairs:6:550
python -B -u joint.py h850:best:hybrid:6:850 h1150:best:hybrid:6:1150 h350:best:hybrid:6:350 h700:best:hybrid:6:700 h850_7:best:hybrid:7:850
python -B -u joint.py star:star:hybrid:6:1150 comb:comb:hybrid:6:1150 exchange:exchange:hybrid:6:1150 pivoted:pivoted:hybrid:6:1150 balanced:balanced:hybrid:6:1150 h1350:best:hybrid:6:1350
python -B -u refine.py h1150 polish 1920 0 1150 7 1.8
python -B -u refine.py polish deep 1920 1150 1150 19 2.45
python -B -u masked.py check
python -B -u masked.py deep maskdeep 1920 1150 14 1.45
python -B -u masked.py h850 m850 1920 850 12 1.55
python -B -u series.py
python -B -u groups.py
python -B -u pursuit.py h1150:1150 h1350:1350
python -B -u masked.py tpm1150 strong 1920 1150 42 1.66
python -B -u masked.py pm1150 z1764 1764 1150 22 1.55
python -B -u masked.py pm1150 z1905 1905 1150 20 1.55
python -B -u witness.py psd strong
python -B -u witness.py raw strong
python -B -u -c "from groups import run; run(15,128,32,'strong');run(128,15,6,'strong');run(15,127,32,'z1905');run(28,63,24,'z1764')"
python -B -u native_groups.py 67:15:5 68:15:5 15:128:32 15:95:29 24:63:24 9:127:48 28:63:24

python -B -u exchange.py strong swap 1150 10
python -B -u witness.py psd swap
python -B -u witness.py raw swap
python -B -u -c "from groups import run; run(15,128,32,'swap',sweeps=10);run(128,15,6,'swap',sweeps=10)"
python -B -u bound.py strong:15:128 local67_15_5:67:15 local68_15_5:68:15 local15_128_32:15:128 local15_95_29:15:95 local24_63_24:24:63
python -B -u bound.py swap:15:128 z1764:28:63 d1143:9:127 d1425:15:95 d1512:24:63 local28_63_24:28:63
python -B -u calibrate.py
python -B -u scale.py
python -B -u -c "from groups import run; run(9,127,48,'z1143'); run(15,95,29,'z1425');run(24,63,24,'z1512')"
python -B -u bound.py z1143:9:127 z1425:15:95 z1512:24:63
python -B -u bound.py g128_15_6_swap:128:15
python -B -u summarize.py
python -B -u report.py
python -B -u chart.py

