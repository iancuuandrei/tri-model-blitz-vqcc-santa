# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$roots=Get-ChildItem -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' | ForEach-Object {Get-ItemProperty -LiteralPath $_.PSPath}
$ubuntu=$roots | Where-Object {$_.DistributionName -eq 'Ubuntu'}
if(!$ubuntu -or $ubuntu.BasePath -notmatch '^(\\\\\?\\)?D:\\'){throw 'This recipe uses unlinked allocator pages on a D:-resident Ubuntu disk.'}
foreach ($draw in 0,1,2) {
    if (Test-Path -LiteralPath ".\receipts\official-$draw.json") {
        $receipt=Get-Content -Raw -LiteralPath ".\receipts\official-$draw.json" | ConvertFrom-Json
        $inputHash=(Get-Content -Raw -LiteralPath .\dqi.resources.json | ConvertFrom-Json).sha256
        if ($receipt.circuit_sha256 -ne $inputHash -or $receipt.verified_shots -ne 102400 -or $receipt.status -ne 'PASS' -or ($receipt.phase_errors+$receipt.value_errors) -ne 0) {throw 'Existing receipt failed validation'}
        Write-Output "Retaining completed draw $draw"
        continue
    }
    $linux='/mnt/d/'+$PSScriptRoot.Substring(3).Replace('\','/')
    wsl.exe -d Ubuntu --cd / -e bash -c 'cd "$1" && exec bash scope.sh bash certify.sh dqi.kmb receipts "$2"' runner $linux $draw
    if ($LASTEXITCODE){throw "Check the time and memory receipts for draw $draw"}
}
