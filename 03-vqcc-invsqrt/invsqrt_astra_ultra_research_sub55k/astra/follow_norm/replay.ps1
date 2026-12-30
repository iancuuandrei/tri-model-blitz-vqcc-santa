param([switch]$Quick)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TMP=$PSScriptRoot
$env:TEMP=$PSScriptRoot
$env:TMPDIR=$PSScriptRoot
$env:XDG_CACHE_HOME=$PSScriptRoot
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:RAYON_NUM_THREADS='1'
$env:BLIS_NUM_THREADS='1'
function Assert-LastReplayExit {
    if($LASTEXITCODE -ne 0) {throw "The preceding command exited with code $LASTEXITCODE"}
}
if(!(Test-Path -LiteralPath 'clean')) {
    python -B -c "from env_local import *;extract('clean')"
    Assert-LastReplayExit
}
$tag = 'replay_' + [guid]::NewGuid().ToString('N').Substring(0,8)
$dir = Join-Path $PSScriptRoot $tag
if(Test-Path -LiteralPath $dir){throw 'Expected a fresh replay directory'}
try {
    python -B -u emit_release.py $tag
    Assert-LastReplayExit
    python -B -c "from env_local import *;from extend_proof import extended;import zipfile;z=zipfile.ZipFile('norm9475-source.zip');assert z.read('vendor/norm_root.py')==Path('$tag/vendor/norm_root.py').read_bytes();assert z.read('branches.py').decode()==extended(Path('$tag/branches.py').read_text());assert digest('norm9475-source.zip')==json.load(open('package.json'))['archive_sha256'];assert all((Path('$tag')/k).resolve().is_relative_to(Path('$tag').resolve()) for k in z.namelist());z.extractall('$tag')"
    Assert-LastReplayExit
    .\run.ps1 $tag 'build,ledger,rebuild,verify_logic,edges'
    python -B -u interface.py $tag
    Assert-LastReplayExit
    python -B -u proof_norm.py $tag
    Assert-LastReplayExit
    python -B -u compare_tapes.py $tag
    Assert-LastReplayExit
    wsl.exe --exec bash ./roundtrip.sh $tag
    Assert-LastReplayExit
    if(!$Quick) { .\run.ps1 $tag 'branches,proof_rewrites,domain,audit_cost' }
    Write-Output "Receipts in $dir\output and $tag.*"
} finally {
    $base = [System.IO.Path]::GetFullPath($dir) + '\'
    if ($base.StartsWith($PSScriptRoot + '\replay_', [StringComparison]::OrdinalIgnoreCase) -and (Test-Path -LiteralPath $dir)) {
        foreach ($file in (Get-ChildItem -LiteralPath $dir -File -Recurse)) {
            if ($file.Extension -in '.kmb','.kmx','.npz' -and [System.IO.Path]::GetFullPath($file.FullName).StartsWith($base,[StringComparison]::OrdinalIgnoreCase)) {
                Remove-Item -LiteralPath $file.FullName
            }
        }
    }
}
