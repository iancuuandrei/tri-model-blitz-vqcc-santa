# One job at a time; an interrupted job resumes from its last chunk (three tries each).
$b = "D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_opus56_femoco_physics_basin"
$py = "D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe"
$env:BASIN_PRIORITY = "normal"; $env:BASIN_THREADS = "10"
$jobs = @(
  @("cold43", "starter", "7", "q-starter"),
  @("cold43", "pow-pooled", "7", "q-pow43"),
  @("f11_127_37", "pow-pooled", "7", "q-f11"),
  @("f10_127_41", "pow-pooled", "7", "q-f10"),
  @("f15_127_28", "pow-pooled", "6", "q-f15b6"),
  @("cold43", "guarded", "7", "q-guardedtree"),
  @("f12_127_36", "pow-pooled", "7", "q-f12"),
  @("f9_127_45", "pow-pooled", "7", "q-f9")
)
foreach ($j in $jobs) {
  $log = "$b\logs\$($j[3]).log"
  if (Test-Path $log) { Remove-Item $log }
  for ($k = 0; $k -lt 3; $k++) {
    # leave the machine alone while other work needs the memory
    for ($t = 0; $t -lt 90 -and (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 1.3MB; $t++) { Start-Sleep 10 }
    & $py -B -u "$b\src\progressive.py" $j[0] $j[1] $j[2] *>> $log
    if ($LASTEXITCODE -eq 0) { break }
    "exit code $LASTEXITCODE at $(Get-Date -Format HH:mm:ss)" >> $log
    Start-Sleep 20
  }
}
