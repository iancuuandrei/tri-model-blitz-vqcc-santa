. .\env.ps1
$name=Get-Date -Format yyyyMMdd_HHmmss
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv | Tee-Object -FilePath "receipts\before_$name.txt"
& $py -B -u worker142.py @args 1> "logs\$name.log" 2> "logs\$name.err"
$rc=$LASTEXITCODE
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv | Tee-Object -FilePath "receipts\after_$name.txt"
Get-Content "logs\$name.err" -Tail 18
exit $rc
