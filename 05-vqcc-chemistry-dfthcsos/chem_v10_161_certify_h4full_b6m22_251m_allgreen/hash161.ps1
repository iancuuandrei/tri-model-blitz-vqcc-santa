# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$manifest=Join-Path $PSScriptRoot 'SHA256SUMS.txt'
$files=@(Get-ChildItem -LiteralPath $PSScriptRoot -Force -File -Recurse | Where-Object FullName -NE $manifest | Sort-Object FullName)
$lines=foreach($f in $files){
   $relative=[IO.Path]::GetRelativePath($PSScriptRoot,$f.FullName).Replace('\','/')
   "$((Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant())  $relative"
}
[IO.File]::WriteAllText($manifest,($lines -join "`n")+"`n",[Text.UTF8Encoding]::new($false))
$entries=Get-Content -LiteralPath $manifest
if($entries.Count -ne $files.Count){throw 'File count mismatch'}
foreach($entry in $entries){
  $digest,$name=$entry -split '  ',2
  if((Get-FileHash -LiteralPath $name -Algorithm SHA256).Hash -ne $digest){throw "Mismatch $name"}
}
Write-Output "Verified $($entries.Count) entries"
Get-FileHash release\best.zip,source.zip,SHA256SUMS.txt | ForEach-Object {"$($_.Hash.ToLowerInvariant())  $($_.Path)"}
