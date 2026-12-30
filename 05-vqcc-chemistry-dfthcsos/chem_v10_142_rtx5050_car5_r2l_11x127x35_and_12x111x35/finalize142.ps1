# SPDX-License-Identifier: Apache-2.0
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES=''
$stamp=(Get-Date -Format yyyyMMdd_HHmmss)+"_"+$PID
function Confirm-DeviceIdle {
    $used=nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0
    if ($LASTEXITCODE -ne 0 -or $used.Trim() -ne '0') {throw "Device is not idle. Used MiB $used"}
    $now=Get-Date -Format o
    "$now used=$used MiB" | Tee-Object -FilePath "receipts\cpu_$stamp.txt" -Append
}
Confirm-DeviceIdle
$ladder=Get-ChildItem receipts\*.wave.json | ForEach-Object {Get-Content $_ -Raw | ConvertFrom-Json}
$want=@()
foreach ($n in 1473,1408) {
    $pass=@($ladder | Where-Object { $_.best.passed -and (($_.tag -match '^[a-z]+11_') -eq ($n -eq 1473)) } | Sort-Object {$_.projection.score})
    if (-not $pass.Count){throw "No passing table for A=$n"}
    $want+=$pass[0].tag
    foreach($row in $pass) {if ($row.projection.score -lt 259119820.09587416 -and $row.tag -notin $want){$want+=$row.tag}}
}
if(-not $args.Count){ $want | ConvertTo-Json | Set-Content receipts\selected.json }
$replay=@(Get-ChildItem exports\*.npz | Where-Object { -not (Test-Path ("receipts\"+$_.BaseName+".raw.json")) } | ForEach-Object FullName)
if ($replay.Count) {
    & $py -B -u raw142.py @replay > "logs\raw_$stamp.log"
    if($LASTEXITCODE -ne 0){throw "FCIDUMP replay failed"}
}
if($args.Count) { $chosen=$args; $want=@($want | Where-Object {$_ -in $chosen}); if(-not $want.Count){throw "No matching table"} }
foreach($tag in $want) {
    Confirm-DeviceIdle
    $raw=Get-Content "receipts\$tag.raw.json" -Raw | ConvertFrom-Json
    if (-not $raw.chemistry_pass) {throw "Raw check failed on $tag"}
    if(-not (Test-Path "receipts\$tag.compiled.json")){
        python -B -u compile142.py $tag > "logs\compile_${tag}_$stamp.log"
        if ($LASTEXITCODE -ne 0) {throw "Compile failed for $tag"}
    }
    if(-not (Test-Path "receipts\$tag.native.json")){
        python -B -u faults142.py $tag > "logs\faults_${tag}_$stamp.log"
        if ($LASTEXITCODE -ne 0) {throw "Fault tests failed for $tag"}
    }
    if(-not (Test-Path "receipts\$tag.official.json")){
        python -B -u official142.py $tag | Tee-Object -FilePath "logs\verify_${tag}_$stamp.log"
        if ($LASTEXITCODE -ne 0) {throw "Official smoke failed for $tag"}
    }
}
Confirm-DeviceIdle


