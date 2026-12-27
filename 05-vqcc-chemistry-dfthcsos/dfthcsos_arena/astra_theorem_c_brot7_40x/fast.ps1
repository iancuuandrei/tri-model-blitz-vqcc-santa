# SPDX-License-Identifier: Apache-2.0
# Optional acceleration for heavily contended WSL DrvFs. Requires PowerShell 7.4+.
param(
    [ValidateSet('smoke','test','score','build','certify','qualify','audit')][string]$Mode = 'smoke',
    [string]$InputFile = 'ready.npz',
    [string]$Destination = 'submission',
    [int]$Batch = 4,
    [int]$Fold = 2
)
$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion -lt [version]'7.4') { throw 'Binary pipes require pwsh 7.4+' }
Set-Location -LiteralPath $PSScriptRoot
$root = (Get-Item ../..).FullName
$stage = 'dfthcsos_arena/astra_theorem_c_brot7_40x'
$rootWsl = '/mnt/d/tri-model-blitz/04-google-quantum-vqcc'
$stageWsl = "$rootWsl/$stage"
$site = '.venv/lib/python3.13/site-packages'
$official = 'data/official'
$verifier = "$official/verifiers/dfthcsos"
if ($InputFile -notmatch '^(runs/)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.npz$' -or
    $Destination -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$') { throw 'Use simple names under this workspace.' }
$inputs = @('numpy','numpy.libs','scipy','scipy.libs','scipy_openblas32') | ForEach-Object {"$site/$_"}
$inputs += @("$official/kickmix/kickmix.so", "$verifier/scoreinfra", "$verifier/__init__.py",
             "$verifier/verify.py", "$verifier/FeMoCo76o113e.fixed_shifts.npz", "$verifier/FeMoCo76o113e.fcidump")
if ($Mode -in 'build','certify','qualify') {
    if ($Mode -ne 'qualify') {$inputs += @("$stage/$InputFile","$stage/compiler7.py")}
    if (Test-Path -LiteralPath $Destination) { throw 'Use a new output directory.' }
}
if ($Mode -in 'test','qualify') {
    $inputs += @(Get-ChildItem -File -Filter '*.py' | ForEach-Object {"$stage/$($_.Name)"})
    $inputs += @("$stage/tests")
}
if ($Mode -in 'score','audit') { $inputs += @("$stage/$Destination") }
if ($Mode -eq 'audit') { $inputs += @("$stage/audit_submission.py", "$stage/compiler7.py") }
if ($Mode -in 'audit','test','build','smoke') {
    $inputs = $inputs | Where-Object {$_ -notlike '*.fcidump'}
}
$lines = foreach ($name in $inputs) {
    if ($name.StartsWith('.venv')) {continue}
    foreach ($file in Get-ChildItem -LiteralPath "$root/$name" -Recurse -File) {
        if ($file.Extension -ne '.pyc') {
            $rel = $file.FullName.Substring($root.Length+1).Replace('\','/')
            $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            "$hash  $rel"
        }
    }
}
$check = "mirror-$Mode-$Destination.sha256"
[IO.File]::WriteAllText("$PSScriptRoot/$check", ($lines -join "`n") + "`n", [Text.Encoding]::ASCII)
$inputs += @("$stage/$check")
New-Item -ItemType Directory -Force .ram | Out-Null
$cmd = @'
set -eu
cd "$1/$2"
mount -t tmpfs -o size=1G tmpfs .ram
cd .ram
tar --no-same-owner -xzf -
sha256sum --quiet -c "$2/mirror-$3-$5.sha256" >&2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD" XDG_CACHE_HOME="$PWD" PYTHONNOUSERSITE=1
exec 8<.
export PYTHONPATH="/proc/self/fd/8/data/official/kickmix:/proc/self/fd/8/data/official/verifiers:/proc/self/fd/8/.venv/lib/python3.13/site-packages"
py="$1/.venv/bin/python"
verifier="$PWD/data/official/verifiers/dfthcsos/verify.py"
mkdir -p "$2"
cd "$2"
case "$3" in
  smoke) "$py" -c 'from dfthcsos.verify import verify; import kickmix, scipy, numpy; print(verify.__module__, kickmix.__file__, scipy.__version__, numpy.__version__); b=kickmix.CircuitBuilder(); b.create_quantum_register(3,"selection"); print(b.finish_circuit())' ;;
  test) "$py" -S -m unittest discover -s tests -v ;;
  audit) "$py" -S audit_submission.py "$5" ;;
  score) "$py" -S "$verifier" "$5" ;;
  build|certify|qualify)
         if [ "$3" = qualify ]; then
            "$py" -S -m unittest discover -s tests -v >&2
            for i in {1..300}; do
               [ ! -e "$1/$2/$4.sha256" ] || break
               sleep 3
            done
            cp "$1/$2/$4" "$4"
            sha256sum --quiet -c "$1/$2/$4.sha256" >&2
         fi
         "$py" -S -u compiler7.py "$4" "$5" --batch "$6" --fold "$7" >&2
         if [ "$3" != build ]; then
            echo 'Starting default verification' >&2
            "$py" -S "$verifier" "$5" > "$5.raw.json" || { cat "$5.raw.json" >&2; exit 1; }
            cat "$5.raw.json" >&2
            sha256sum "$5"/* > "$5.sha256"
            tar -czf - "$5" "$5.raw.json" "$5.sha256"
         else
            tar -czf - "$5"
         fi ;;
esac
'@
$wslArgs = @('--exec','unshare','--user','--map-root-user','--mount','--propagation','private',
             'bash','-c',$cmd.Replace("`r",''),'runner',$rootWsl,$stage,$Mode,$InputFile,$Destination,$Batch,$Fold)
$tarArgs = @('-czf','-','--exclude','__pycache__','--exclude','*.pyc','-C',$root) + $inputs
if ($Mode -in 'build','certify','qualify') {
    tar.exe @tarArgs | wsl.exe @wslArgs | tar.exe -xzf -
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath "$Destination/submission.npz")) {throw 'Build failed'}
} elseif ($Mode -eq 'audit') {
    tar.exe @tarArgs | wsl.exe @wslArgs > "$Destination.audit.json"
    if ($LASTEXITCODE -ne 0) {throw 'Symbolic circuit audit failed'}
    Get-Content -LiteralPath "$Destination.audit.json"
} elseif ($Mode -eq 'score') {
    tar.exe @tarArgs | wsl.exe @wslArgs > "$Destination.raw.json"
    if ($LASTEXITCODE -ne 0) {throw 'Official verification failed'}
    Get-Content -LiteralPath "$Destination.raw.json"
} else {
    tar.exe @tarArgs | wsl.exe @wslArgs
    if ($LASTEXITCODE -ne 0) {throw 'WSL run failed'}
}
