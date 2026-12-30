# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$root=(Get-Location).Path
if ($root -ne $PSScriptRoot) { throw 'Run this script from the #160 folder.' }
$items=Get-ChildItem -LiteralPath $root -File -Recurse | Where-Object { $_.Name -ne 'SHA256SUMS.txt' } | Sort-Object FullName
$lines=foreach ($file in $items) {
    $relative=[System.IO.Path]::GetRelativePath($root,$file.FullName).Replace('\','/')
    $hash=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $relative"
}
$lines | Set-Content -LiteralPath SHA256SUMS.txt -Encoding utf8
$count=0
foreach ($record in Get-Content -LiteralPath SHA256SUMS.txt) {
    $pair=$record -split '  ',2
    $path=Join-Path $root $pair[1]
    $stream=[System.IO.File]::OpenRead($path)
    try { $actual=[System.Convert]::ToHexString([System.Security.Cryptography.SHA256]::HashData($stream)) }
    finally { $stream.Dispose() }
    if ($actual -ne $pair[0]) { throw "Mismatch in $path" }
    $count++
}
if ($count -ne $items.Count) { throw 'File count mismatch' }
Write-Output "Validated $count hashes."
Get-FileHash -LiteralPath 'REPORT.md','results.json','SHA256SUMS.txt','job_04de_v10_a100_gl11_dict_sub190m.py','official_C.json' | Format-List Path,Hash

