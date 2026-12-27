source env.sh
cp "$sniper/kernels.cu" "$sniper/kernels_sm_120.cubin" .
"$sniper/santa_sniper" checkgpu 1 1 test.cases > checkgpu.log 2>&1
"$bin/dual" 127537 <test.pfmt > dual.test 2>dual.stderr
"$bin/rebuild" 931753 <test.pfmt > rebuild.test 2>rebuild.stderr
"$bin/hyperwalk" --time 60 --seed 730545 --pu0 0.035 --pu1 0.0001 --cycles 3 --rb 0.85 --deep 0.4 --verbose <hyper.pfmt >hyper.raw 2>hyper.log
"$bin/triwalk" --cpu --time 60 --seed 672321 --pu0 0.06 --pu1 0.0002 --cycles 4 --rb 0.75 --deep 0.3 --verbose <tri.pfmt >tri.raw 2>tri.log
