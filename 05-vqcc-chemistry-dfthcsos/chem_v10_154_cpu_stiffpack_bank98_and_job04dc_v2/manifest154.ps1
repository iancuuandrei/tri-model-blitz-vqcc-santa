# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$basePath = (Get-Location).Path
$files = @(Get-ChildItem -LiteralPath $basePath -Recurse -Force -File |
    Where-Object { $_.FullName -ne (Join-Path $basePath 'SHA256SUMS.txt') } |
    Sort-Object -Property FullName)
$lines = foreach ($file in $files) {
    $relative = [IO.Path]::GetRelativePath($basePath, $file.FullName).Replace('\','/')
    if ($relative.StartsWith('..') -or $file.LinkType) { throw 'Unexpected path' }
    $digest = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    "$digest  $relative"
}
[IO.File]::WriteAllText((Join-Path $basePath 'SHA256SUMS.txt'), ($lines -join [char]10) + [char]10, [Text.UTF8Encoding]::new($false))
foreach ($line in (Get-Content -LiteralPath SHA256SUMS.txt)) {
    if ((Get-FileHash -LiteralPath ($line.Substring(66))).Hash -ne $line.Substring(0,64)) { throw "Invalid digest $line" }
}
Write-Output "Validated $($files.Count) file hashes"
Get-FileHash -LiteralPath 'REPORT.md','results.json','job_04dc_v10_a100_bank98_mega_sub240m_v2.py','SHA256SUMS.txt' | Format-List Path,Hash

