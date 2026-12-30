# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:GOMAXPROCS='1'
$env:GOMEMLIMIT='48MiB'
$env:TEMP=$env:TMP=$PSScriptRoot
$remote='gdrive:vqcc_chem_colab_v9_sub200m/'
$files=@('colab_v9_sub200m.tar.gz','README_COLAB.md','SHA256SUMS.txt','FeMoCo_V9_SUB200M_Colab.ipynb')
$allow=Join-Path $PSScriptRoot 'four_files.txt'
$files | Set-Content -LiteralPath $allow -Encoding ascii
$opts=@('--transfers','1','--checkers','1','--buffer-size','1M','--drive-chunk-size','4M','--multi-thread-streams','0','--retries','3','--low-level-retries','5','--log-level','ERROR')
$verified=@()
$verify=Join-Path $PSScriptRoot 'roundtrip113'
if (Test-Path -LiteralPath $verify) {throw 'unexpected verification directory'}
New-Item -ItemType Directory -Path $verify | Out-Null
function Invoke-V9Rclone {
    param([string[]]$Params)
    for ($i=0; $i -lt 5; $i++) {
        $response=& rclone @Params @opts
        if (!$LASTEXITCODE) {return $response}
        Start-Sleep -Seconds 23
    }
    throw 'Drive transfer failed'
}
try {
    Invoke-V9Rclone -Params @('copy',$PSScriptRoot,$remote,'--files-from',$allow,'--immutable','--checksum')
    Write-Output 'Four files copied'
    Invoke-V9Rclone -Params @('copy',$remote,$verify,'--files-from',$allow,'--checksum')
    foreach ($item in $files) {
        $local=Join-Path $PSScriptRoot $item
        $tmp=Join-Path $verify $item
        $hash=(Get-FileHash -LiteralPath $local -Algorithm SHA256).Hash.ToLowerInvariant()
        $got=(Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $got) {throw "remote SHA-256 mismatch $item"}
        $verified+=[ordered]@{name=$item; sha256=$hash; downloaded_sha256=$got; bytes=(Get-Item -LiteralPath $tmp).Length}
        Write-Output "Verified $item $got"
    }
    $listing=Invoke-V9Rclone -Params @('lsjson',$remote,'--files-only','--max-depth','1')
    $rows=$listing | ConvertFrom-Json
    foreach($file in $files) {
        $entry=@($rows | Where-Object Name -eq $file)
        if($entry.Count -ne 1 -or $entry[0].Size -ne (Get-Item -LiteralPath (Join-Path $PSScriptRoot $file)).Length){throw $file}
    }
    $book=($rows | Where-Object Name -eq 'FeMoCo_V9_SUB200M_Colab.ipynb').ID
    if (!$book) {throw 'notebook ID missing'}
    $obj=[ordered]@{remote=$remote; differences=0; files=$verified; listing=$rows; colab="https://colab.research.google.com/drive/$book"}
    $obj | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $PSScriptRoot 'drive_receipt.json')
    Write-Output $obj.colab
} finally {
    if ((Resolve-Path -LiteralPath $verify).Path -ne (Join-Path $PSScriptRoot 'roundtrip113')) {throw 'temp path mismatch'}
    foreach ($item in $files) {
        $tmp=Join-Path $verify $item
        if (Test-Path -LiteralPath $tmp -PathType Leaf) {Remove-Item -LiteralPath $tmp}
    }
    if (!(Get-ChildItem -LiteralPath $verify -Force)) {Remove-Item -LiteralPath $verify}
}
