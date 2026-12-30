# SPDX-License-Identifier: Apache-2.0
. "$PSScriptRoot\env.ps1"
foreach($shape in "16_79_25","15_79_27","17_79_24","20_63_22"){
 if(Test-Path "receipts\$shape.continuous.json"){continue}
 nvidia-smi | Out-File "logs\$shape.pre.txt" -Encoding ascii
 & $py -u -B screen164.py $shape cold 210 1> "logs\$shape.log" 2> "logs\$shape.err"
 if($LASTEXITCODE){exit $LASTEXITCODE}
 Start-Sleep -Seconds 2
 nvidia-smi | Out-File "logs\$shape.post.txt" -Encoding ascii
}
