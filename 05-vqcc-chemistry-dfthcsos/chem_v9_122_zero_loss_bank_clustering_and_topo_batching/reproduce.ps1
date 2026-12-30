# SPDX-License-Identifier: Apache-2.0
# Run in a new sibling under sota_strike containing the Apache sources, LICENSE
# and NOTICE from this directory. The #100 through #112 dependencies are read-only.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:TEMP=$env:TMP=$PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE='1'
$env:RSS122='120000000'
function Invoke-VerifiedPython122 {
    python -B -u @args
    if ($LASTEXITCODE -ne 0) {throw "Stopped at $args"}
}
Invoke-VerifiedPython122 metrics.py
Invoke-VerifiedPython122 optimizer.py margin b24 champ F03 F07
Invoke-VerifiedPython122 coherence.py
Invoke-VerifiedPython122 shear.py
Invoke-VerifiedPython122 champion.py
Invoke-VerifiedPython122 preserve.py plan
Invoke-VerifiedPython122 repair.py 40
Invoke-VerifiedPython122 multiedit.py
Invoke-VerifiedPython122 -c 'from multiedit import margin;[margin(k,2) for k in (8,9,10)]'
Invoke-VerifiedPython122 -c "from chem122 import *; raw,pins=reference();np.savez('h1_screen.npz',h=raw['h1_thc'],electrons=raw['electrons'],ecore=raw['ecore']);print(peak())"
Invoke-VerifiedPython122 polish.py margin_multi5 margin_multi6 margin_multi7 margin_multi8 margin_multi9 margin_multi10 champ_repair
Invoke-VerifiedPython122 locked.py 10 9
Invoke-VerifiedPython122 pair_polish.py
Invoke-VerifiedPython122 orbital.py
Invoke-VerifiedPython122 control.py
Invoke-VerifiedPython122 compile122.py build champ
Invoke-VerifiedPython122 compile122.py recover champ
Invoke-VerifiedPython122 release.py assemble
Invoke-VerifiedPython122 preserve.py emit row
Invoke-VerifiedPython122 chem122.py champ champ_best champ_row champ_preserved champ_cluster margin margin_cluster margin_cells F03 F03_cluster F07 F07_cluster b24 b24_cluster champ_repair champ_polishrepair margin_repair1 margin_repair2 margin_repair3 margin_repair4 margin_repair5 margin_multi4 margin_multi5 margin_multi6 margin_multi7 margin_multi10 margin_polishmulti5 margin_polishmulti6 margin_polishmulti7 margin_polishmulti8 margin_polishmulti9 margin_polishmulti10 margin_locked9 margin_locked10 margin_pair20 margin_rank20 margin_control margin_polishcontrol
Invoke-VerifiedPython122 release.py pack
$env:RSS122='264000000'
Invoke-VerifiedPython122 compile122.py build margin F03 F07 b24
$env:RSS122='120000000'
Invoke-VerifiedPython122 batch.py margin_cluster b24_cluster champ_cluster F03_cluster F07_cluster margin_cells margin_rank20
foreach ($family in @('margin','F03','F07','b24','champ_row','champ_preserved','champ_cluster','margin_cluster','F03_cluster','F07_cluster','b24_cluster','margin_cells','margin_rank20')) {
    Invoke-VerifiedPython122 compile122.py recover $family
}
Invoke-VerifiedPython122 rank29.py margin
Invoke-VerifiedPython122 summarize.py
