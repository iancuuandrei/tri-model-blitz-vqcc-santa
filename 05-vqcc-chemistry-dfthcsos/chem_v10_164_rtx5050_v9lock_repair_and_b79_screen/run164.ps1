# SPDX-License-Identifier: Apache-2.0
param([int]$WaitSeconds=1800)
. "$PSScriptRoot\env.ps1"
function Wait-TitanIdleDevice {
    $due=(Get-Date).AddSeconds($WaitSeconds)
    do {
        $mem=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
        $ids=@(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits -i 0 | Where-Object { $_ -match '^\d+$' })
        "$(Get-Date -Format o) $mem $($ids -join ',')" | Add-Content logs\availability.txt
        if($mem -eq 0 -and $ids.Count -eq 0){return}
        Start-Sleep -Seconds 12
    } while((Get-Date) -lt $due)
    throw 'Device still in use, no worker launched'
}
function Invoke-TitanWorker([string]$Tag,[string[]]$Params164) {
    Wait-TitanIdleDevice
    $stem="logs\$Tag-$(Get-Date -Format yyyyMMddTHHmmss)"
    nvidia-smi | Out-File "$stem.before.txt" -Encoding ascii
    & $py -u -B @Params164 1> "$stem.log" 2> "$stem.err"
    $rc=$LASTEXITCODE
    Start-Sleep -Seconds 2
    nvidia-smi | Out-File "$stem.after.txt" -Encoding ascii
    if($rc){throw "Worker $Tag failed ($rc), inspect $stem.err"}
}
foreach($shape in "16_79_25","15_79_27","17_79_24","20_63_22"){
    if(!(Test-Path "receipts\$shape.continuous.json")){
        Invoke-TitanWorker $shape @('screen164.py',$shape,'cold','210')
    }
    if(!(Test-Path "receipts\$shape.raw.json")){
        & $py -u -B replay164.py "inputs\$shape.npz" 1> "logs\$shape.raw.log" 2> "logs\$shape.raw.err"
        if($LASTEXITCODE){throw "Raw check failed for $shape"}
    }
    $rec=Get-Content "receipts\$shape.raw.json" -Raw | ConvertFrom-Json
    if($rec.e2_mHa -le 14.5){throw "Deep continuation gate opened for $shape"}
}
foreach($name in '9_127_48','9_127_45','12_111_33'){
    if(Test-Path "receipts\$name.summary.json"){continue}
    $seed=if($name -eq '12_111_33'){'12_111_33_high'}else{$name}
    Invoke-TitanWorker $name @('campaign164.py',$seed,'--tag',$name,'--resume')
}
Wait-TitanIdleDevice
nvidia-smi | Out-File logs\final-nvidia-smi.txt -Encoding ascii
