$b = "D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_opus56_femoco_physics_basin"
$py = "D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe"
$env:BASIN_PRIORITY = "normal"; $env:BASIN_THREADS = "9"
$jobs = @(
  @("f15_127_28", "own", "7", "q-f15"),
  @("cold43", "starter", "7", "q-starter"),
  @("cold43", "guarded", "7", "q-guardedtree"),
  @("cold43", "sat1e-04-cold43", "6", "q-brot6")
)
foreach ($j in $jobs) {
  & $py -B -u "$b\src\progressive.py" $j[0] $j[1] $j[2] *> "$b\logs\$($j[3]).log"
}
