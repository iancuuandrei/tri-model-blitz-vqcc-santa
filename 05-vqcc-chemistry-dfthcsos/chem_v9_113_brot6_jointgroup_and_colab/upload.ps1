# SPDX-License-Identifier: Apache-2.0
$ErrorActionPreference='Stop'
$env:OMP_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:GOMAXPROCS='1'
$env:GOMEMLIMIT='48MiB'
$env:TEMP=$env:TMP=$PSScriptRoot
$remote='gdrive:vqcc_chem_colab_v9_sub200m/'
$files=@('colab_v9_sub200m.tar.gz','README_COLAB.md','SHA256SUMS.txt','FeMoCo_V9_SUB200M_Colab.ipynb')
$opts=@('--transfers','1','--checkers','1','--buffer-size','1M','--drive-chunk-size','4M','--multi-thread-streams','0','--retries','3','--low-level-retries','4','--log-level','ERROR')
$verified=@()
foreach ($item in $files) {
    $local=Join-Path $PSScriptRoot $item
    $dest=$remote+$item
    $tmp=Join-Path $PSScriptRoot ($item+'.download-113')
    if (Test-Path -LiteralPath $tmp) {throw "unexpected temp file $tmp"}
    $hash=(Get-FileHash -LiteralPath $local -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Output "Uploading $item"
    & rclone copyto $local $dest --immutable @opts
    if ($LASTEXITCODE) {throw "upload failed $item"}
    try {
        & rclone copyto $dest $tmp @opts
        if ($LASTEXITCODE) {throw "download failed $item"}
        $got=(Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $got) {throw "remote SHA-256 mismatch $item"}
        $verified+=[ordered]@{name=$item; sha256=$hash; downloaded_sha256=$got; bytes=(Get-Item -LiteralPath $tmp).Length}
        Write-Output "Verified $item $got"
    } finally {
        if (Test-Path -LiteralPath $tmp -PathType Leaf) {
            if ((Split-Path -Parent (Resolve-Path -LiteralPath $tmp).Path) -ne $PSScriptRoot) {throw 'temp path mismatch'}
            Remove-Item -LiteralPath $tmp
        }
    }
}
$listing=& rclone lsjson $remote --files-only --max-depth 1 @opts
if ($LASTEXITCODE) {throw 'lsjson failed'}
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
