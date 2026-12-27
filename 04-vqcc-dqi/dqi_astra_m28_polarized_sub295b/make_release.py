# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path(__file__).resolve().parent/'standalone'
def edit(name,fn):
    p=src/name
    old=p.read_text()
    new=fn(old)
    assert old!=new,name
    p.write_text(new,newline='\n')
def pack(s):
    s=s.replace('configure_native verify_windows apply_jet','configure_native verify_windows correction_space stage_trace apply_jet')
    return s.replace('qualify.ps1 build_heap.ps1 workspace_heap.cc storage_probe.py','qualify.ps1 requirements.txt')
edit('pack.py',pack)
def verify(s):
    s=s.replace(',[switch]$DiskTier','')
    start=s.index('        if ($DiskTier) {')
    end=s.index('        $result=$LASTEXITCODE',start)
    s=s[:start]+'''        wsl.exe -e bash limit.sh python -uB validate.py official $member receipts/full --threads 2 --draws $draw *> $log
'''+s[end:]
    assert 'LD_PRELOAD' not in s
    return s
edit('qualify.ps1',verify)
def rebuild(s):
    pos="    Test-CompilerProcess 'native emission'"
    assert s.count(pos)==1
    return s.replace(pos,pos+"""
    & $Python -Bu correction_space.py > receipts/correction-space.json
    Test-CompilerProcess 'quadratic correction spaces'""")
edit('rebuild.ps1',rebuild)
def notice(s):
    start=s.index('The workspace storage option follows')
    end=s.index('New contributions include',start)
    return s[:start]+'\n'+s[end:]+"""
The standalone v7 provider selection adapts Syed Asad Ali's v7_pipeline
and normalized V3 import configuration. The Windows build uses its own
source manifest. The correction-space enumeration and the native boundary
replay are local diagnostic contributions released under Apache-2.0.
"""
edit('NOTICE',notice)
edit('README.md',lambda s:s.replace('The final circuit comes from','Run the native build in REBUILD.md to compile from the included source. The build needs no Kaggle files or WSL. The independent verification step uses the competition installation.\\n\\nThe final circuit comes from'.replace('\\n','\n')))
edit('sat_prove_polarized_gf16_r5.py',lambda s:s.replace('from scratch (< 8 seconds):','from scratch:'))
def methods(s):
    assert '## Can the five' not in s
    return s.rstrip()+"""

## Can the five GF(16) points share their remaining corrections?

The packaged correction_space.py works on the actual emitted linear forms. It asks whether extra sharing is possible if the 25 mixed gates per field product are fixed and every replacement correction lies in the span of the existing corrections for its input. It allows arbitrary linear fanout to all destinations. It does not impose a separate circuit at each evaluation point.

Modulo linear terms an AND of linear forms a and b has alternating matrix abᵀ + baᵀ. A nonzero such matrix has rank two. For a matrix M, choose i,j with Mᵢⱼ = 1. Its rank is two exactly when it is the alternating product of rows i and j. This gives a direct test without a SAT timeout.

* For the shared 12-bit input the five four-dimensional correction spaces form a direct sum of dimension 20. Of the 1,048,575 nonzero combinations, exactly 25 have rank two. Every one belongs to a single point. Projecting the desired quadratic outputs onto any one point requires dimension four. This proves a minimum of 20 ANDs within that span.
* A degree-one unit has two 12-bit coefficients. Its five 16-dimensional spaces form a direct sum of dimension 80. Restrict its inputs to (z,tz) for the 16 subfield scalars t, and to (0,z). On each restriction the images lie in a common sum of five four-dimensional spaces. An independent enumeration of that 20-dimensional sum finds 25 rank-two members, again supported at a single point.
* For each point, all 65,535 nonzero combinations of its 16 basis matrices survive at least 14 of the 17 restrictions. Any two nonzero point contributions must therefore overlap on some restriction. The direct sum and the 20-dimensional enumeration would give rank at least four on that restriction. Restricting an AND cannot increase its rank, so an AND in this 80-dimensional span can involve only one point. The output projection has rank 16 at every point by the fifth input evaluation. It remains at 16 for every longer prefix.

This leaves 80 corrections per unit and 20 per shared word. With three independent units and m independent words their spaces are on disjoint variables. A nonzero contribution from two disjoint variables would give a block diagonal matrix of rank at least four. Thus the schedule with these mixed terms and correction spans costs at least 3 × 80 + (3 × 25 + 20)m for m ≥ 5, and the emitter attains it. Allowing auxiliary quadratic forms outside the span, changing mixed terms or exploiting correlated inputs requires a separate analysis.

## Relating the remaining gap to the score

The three shared draws give 131,398.604 mean gates in S1 and 89,623.202 in S3. Their nominal gaps to the ledger are 9,056.604 and 6,834.202. The 62,646 static forward gates in S1 are unconditional. They exceed the inferred M28 forward split by 6,963 under the same-accounting assumption. Replacing 71 independent 19-gate reciprocals by 15-gate reciprocals would save only 284 gates before changes in the surrounding circuit. That counterfactual cannot explain the entire converter gap. The sixteen 154-gate centre updates are already present here.

As an accounting exercise, assigning S1 and S3 the public ledger figures while keeping this circuit's S2 and S4 means gives 313,234.759 gates. At 889 qubits that is 294.904 billion with no errors, 296.258 billion with one and 297.411 billion with two. These are projections using the measured repetition factors. No circuit attaining them was produced. A new circuit changes the sampled inputs through its digest.

## Error evidence

stage_trace.py replays all four flagged batches from their original seeds with one continuous simulator per batch. It cuts the locally built file only at compiler stage tags and checks every final flagged lane against the engine. A boundary is marked unusual if its count of changed physical qubits exceeds the maximum among the other 255 successful shots in that batch. The first such boundaries were the converter return for the default batch 23 and fusion-proof-B batch 118, the synthesis return for polarized-E batch 256, and the extraction return for default batch 377. These comparisons locate observable discrepancies. They do not identify a unique defective instruction. All 1,024 diagnostic inputs are already part of the five-draw sweep.
"""
edit('METHOD.md',methods)
print('Prepared release sources and audit scripts')

