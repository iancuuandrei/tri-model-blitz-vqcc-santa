# SPDX-License-Identifier: Apache-2.0
param(
    [ValidateSet('numerical','probes','rebuild','score','test')][string]$Mode='test',
    [ValidateSet('26','27','8')][string]$Variant='27',
    [ValidatePattern('^[a-zA-Z0-9_]+$')][string]$Prefix='replay'
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:TEMP=$PSScriptRoot
$env:TMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
function Invoke-HybridPython {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) {throw "Numerical stage failed at $args"}
}
function Invoke-HybridWSL {
    wsl.exe --exec bash run.sh @args
    if ($LASTEXITCODE -ne 0) {throw "WSL stage failed at $args"}
}
$dest="$Prefix$Variant"
New-Item -ItemType Directory -Force -Path runs | Out-Null
switch ($Mode) {
    test { Invoke-HybridWSL test_hybrid.py }
    score {
        Invoke-HybridPython -c "import zipfile,pathlib; p=pathlib.Path('$dest'); p.mkdir(); z=zipfile.ZipFile('paired$Variant.zip'); assert all(n=='dfthcsos/'+pathlib.PurePosixPath(n).name for n in z.namelist()); z.extractall(p)"
        Invoke-HybridWSL score "$dest/dfthcsos"
    }
    rebuild {
        $path=if ($Variant -eq '8') {'routed8.npz'} else {"packed$Variant.npz"}
        ./certify.ps1 $path $dest
        if ((Get-FileHash "$dest.zip").Hash -ne (Get-FileHash "paired$Variant.zip").Hash) {
            throw 'ZIP bytes differ. Check the Python, NumPy, kickmix and zlib versions.'
        }
    }
    probes {
        Invoke-HybridPython fit.py "runs/${Prefix}q7" 7 22 7
        Invoke-HybridPython fit.py "runs/${Prefix}q6" 6 22 7 --steps 7
        Invoke-HybridPython fit.py "runs/${Prefix}q8" 8 24 8
        Invoke-HybridPython reduce.py "runs/${Prefix}r29" 29 5010 --cycles 8 --steps 13 --rounds 13
    }
    numerical {
        if ($Variant -eq '8') {
            Invoke-HybridPython route.py eight "$dest.npz"
        } else {
            Invoke-HybridPython reduce.py "runs/${Prefix}r27" 27 5400 --steps 11 --rounds 13 --cycles 6
            if ($Variant -eq '26') {
                Invoke-HybridPython reduce.py "runs/${Prefix}r26" 26 5245 --src "runs/${Prefix}r27.npz" --leverage --steps 13 --rounds 13 --cycles 7
                Invoke-HybridPython finish.py "runs/${Prefix}r26.npz" "${dest}ready" --sweeps 10 --goal 0.01969
                $high=58
            } else {
                Invoke-HybridPython finish.py "runs/${Prefix}r27.npz" "${dest}ready" --sweeps 6
                $high=60
            }
            Invoke-HybridPython gauge.py "${dest}ready.npz" "${dest}tuned.npz"
            Invoke-HybridPython route.py "${dest}tuned.npz" "$dest.npz" --high $high --search
            Invoke-HybridPython race.py "${dest}tuned.npz" "${dest}race.json"
        }
        ./certify.ps1 "$dest.npz" $dest
    }
}
