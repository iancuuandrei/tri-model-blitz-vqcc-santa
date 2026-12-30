# SPDX-License-Identifier: Apache-2.0
# Execute in a fresh sibling directory containing only this pilot's source,
# tree_max_followers.npy and license files. The original evidence is append-only.
. "$PSScriptRoot\pilot_env.ps1"
$source=Join-Path (Split-Path $PSScriptRoot) 'chem_astra_v7apex_rtx5050_allgreen'
if(Test-Path -LiteralPath 'runs'){throw 'Choose a clean replay directory'}
New-Item -ItemType Directory -Path 'runs\B\continuous','results','proof','.cudacache','runs\B\protected83\candidates\SHL320' | Out-Null
foreach($file in 'phase5','gap_corrected','events.jsonl','report.json'){
    Copy-Item -LiteralPath "$source\runs\B\continuous\$file" -Destination 'runs\B\continuous' -Recurse
}
if((Get-FileHash 'runs\B\continuous\report.json').Hash -ne '358596fe1eeaf10c71fba6df76f9a35cc5ddb258a4df753e762d9f931a0e7a69'){throw 'Incorrect #83 reference'}
if((Get-FileHash 'runs\B\continuous\phase5\state.json').Hash -ne '20ea17dec5cb50d8a8042a05e1dd90b448f95474e0f738ea46c5d5ddfcf1970d'){throw 'Incorrect phase5'}
Copy-Item -LiteralPath "$source\runs\B\endgame\candidates\null2\candidate.npz" -Destination control83.npz
Copy-Item -LiteralPath "$source\runs\B\probe\candidates\probe_protected\candidate.npz" -Destination control83_probe.npz
foreach($wave in 80,120,160,240,320){
    Copy-Item -LiteralPath "$source\runs\B\lock\turn1_$wave" -Destination 'runs\B\protected83' -Recurse
}
Copy-Item -LiteralPath "$source\runs\B\lock\events.jsonl" -Destination 'runs\B\protected83'
Copy-Item -LiteralPath "$source\runs\B\lock\candidates\SHL320\candidate.npz" -Destination 'runs\B\protected83\candidates\SHL320'
Invoke-Astra90Cpu readback.py control83.npz > control83.json
Invoke-Astra90Cpu readback.py control83_probe.npz > control83_probe.json
Invoke-Astra90Cpu readback.py runs\B\protected83\candidates\SHL320\candidate.npz > runs\B\protected83\candidates\SHL320\dfthc_math.json
Invoke-Astra90Cpu costs90.py
Invoke-Astra90Gpu B/probeR/refined B/lockR/probeR/refined/2 B/focusR/focus/lockR
Invoke-Astra90Cpu audit90.py B/continuous/phase5 B/continuous/gap_corrected B/probeR/refined B/lockR B/protected83
Invoke-Astra90Cpu endgame.py B --stage lockR --suffix _L
Invoke-Astra90Cpu coordinate90.py B lockR coordL
Invoke-Astra90Cpu endgame.py B --stage coordL --suffix _coord
Invoke-Astra90Cpu endgame.py B --stage focusR --suffix _F
foreach($method in 'refined','protected'){
    $suffix=$method.Substring(0,1).ToUpper()
    Invoke-Astra90Cpu align90.py B $method
    Invoke-Astra90Cpu round90.py B $method
    Invoke-Astra90Cpu round90.py B "align$method"
    Invoke-Astra90Gpu "B/cure$suffix/$method/125"
    Invoke-Astra90Cpu endgame.py B --stage "cure$suffix" --suffix "_cure$suffix"
    Invoke-Astra90Cpu audit90.py "B/cure$suffix" "B/cure$suffix/prelock"
    Invoke-Astra90Cpu round90.py B "cure$suffix"
}
Invoke-Astra90Gpu C/continuous
Invoke-Astra90Cpu audit90.py C/continuous/phase1 C/continuous/phase2 C/continuous/phase3 C/continuous/phase4 C/continuous/phase5 C/continuous/gap_corrected
$ec=(Get-Content -Raw results\diag_runs_C_continuous_gap_corrected.json | ConvertFrom-Json).e2_mHa
if($ec -gt 14.5){
    Invoke-Astra90Cpu nearest_gate90.py C
    Invoke-Astra90Cpu scope90.py
}
Invoke-Astra90Cpu ledger90.py
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used --format=csv > gpu_final.csv
Invoke-Astra90Cpu report90.py
Invoke-Astra90Cpu independent90.py
Invoke-Astra90Cpu report90.py

