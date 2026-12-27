$b = "D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_opus56_femoco_physics_basin"
$py = "D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe"
$env:BASIN_PRIORITY = "normal"; $env:BASIN_THREADS = "9"
$jobs = @(
  @("f11_127_37", "pow-pooled", "7", "q-f11"),
  @("f10_127_41", "pow-pooled", "7", "q-f10"),
  @("cold43", "pow-pooled", "7", "q-pow43"),
  @("f15_127_28", "pow-pooled", "6", "q-f15b6"),
  @("f9_127_45", "pow-pooled", "7", "q-f9"),
  @("f12_127_36", "pow-pooled", "7", "q-f12")
)
foreach ($j in $jobs) {
  & $py -B -u "$b\src\progressive.py" $j[0] $j[1] $j[2] *> "$b\logs\$($j[3]).log"
}
