# Reproducing Astra 95

Run native PowerShell from this directory. The supplied Python environment and local Google score package must be at the paths pinned in [env94.ps1](env94.ps1) and [inputs95.json](inputs95.json). All numerical programs call the Windows working-set limiter. Set the imported paths and one-thread CPU environment first.

## Validate the saved experiment

```powershell
. .\env94.ps1
& $py -B manifest95.py --verify
& python -B schema95.py
& $py -B verify95.py synthetic/r8_p1_fb0 synthetic/r8_p1_fb2 synthetic/r6_p1_fb0 synthetic/r6_p1_fb2
```

The manifest covers all files except itself and Python bytecode. The last command decompresses and decodes each instruction sequence against the saved 1,473-row fixtures. Each trace must pass two independent decoders in both directions. The first decoder also injects four output or phase errors and removes two gates. All six changes must fail. The second decoder checks every scratch bit and phase expression, including all measurement results. These are symbolic checks. No executable submission circuits or official shots are generated.

## Regenerate the numerical and compiler outputs

Use a fresh source copy at the same directory depth under the same official package, with only the Python, C++, PowerShell, license and notice files. Keep this evidence directory intact. The trainer rejects an occupied GPU and a pre-existing run name. All GPU commands below run serially, each returning the device to zero before the next. Run CPU-only programs under the environment script, which sets CUDA_VISIBLE_DEVICES to -1, BLAS and OpenMP thread counts to one, and temporary paths inside this directory.

```powershell
. .\env94.ps1
.\native95.ps1
& $py -u -B init95.py
& $py -u -B codes95.py
& $py -u -B layout95.py
& $py -u -B compile95.py
& $py -u -B compile95.py --chains
& $py -u -B proof95.py pilot
& $py -u -B direct95.py S1_r8_12_fb2
foreach($r in 11,9,22) {
    .\gpu95.ps1 "signed$r" screen95.py $r 15000
    & $py -u -B evaluate95.py "runs/signed$r"
}
& $py -u -B gate95.py
.\diagnostics95.ps1
```

The local reference cache is built by the unmodified official reader from the raw molecular file. Hashes of the raw source, loader and each cache array are checked on reuse. Input files are opened read-only. The #83 continuous manifest is checked before any array is read. No historical submission or fitted table is used for initialization.

The signed tests use zero GAMMA and no positivity cone. The 11-group case restarts the same #83 refined state independently for each penalty. The 9-group case restarts a direct signed eigenmatrix construction with seed 42. The 22-group case shares 10,000 signed iterations at β = 10⁻⁶ from a direct seed-42 construction, followed by five separate 5,000-iteration branches. The warm-up is common to the five paths. The implementation skips multiplications by zero in this last case. The checks use a gap retraction and 140 iterations of orthogonal copy rotation followed by evaluate_dfthc_vectors. The unrotated values are in the individual CPU receipts. Sign purity is the absolute trace divided by the matrix nuclear norm, with squared values also recorded. Copy tax is half the sum of the squared column ℓ₁ norm minus the squared algebraic column sum.

The original 11-group trainer used the supplied 1,040 MiB Windows working-set setting. Its recorded high-water mark was 1,040 MiB plus one 4 KiB page. The setting was tightened on the running process, then capped at 1,038 MiB in [working_set.py](working_set.py) for all subsequent work and reproduction. The high-water mark remains in the logs. The signed 11- and 9-group logs predate the optional 22-group branch in [screen95.py](screen95.py) and the associated zero-coefficient shortcut in [apex.py](apex.py).

The native plane search is compiled with the x86-64-v2 target. The original native target produced an access violation in this build. The source-built steering and leader libraries use the native target. An early auxiliary 3+8 test used correlated follower data as its second input and was stopped. The saved independent 3+8 test randomizes that input while preserving the legal sign gauge.

For a matched β drop of at least 1.5 mHa with effective λ at most 49, the diagnostic runs all 320 unconstrained waves. Paths still above 20 mHa use a reduced inner iteration budget of 18% and a 650-step final weight solve. The chemistry checks remain identical. Only a smaller, physically viable shape would justify moving the constrained solver to that shape.

## Constrained ladder

Each GPU arm starts at the same hash-checked #83 state. Packet orders come from the same disjoint-edge search. The nested parity code is selected by a simulated local rounding cost, independently of final chemistry. Low-bit Fejér signs are evaluated in radians with analytical derivatives. The trainer checks those derivatives against the supplied council equations on a complete bank, also checking the exact zero derivative on both excluded banks. Guidance starts before wave one. Every hard decision must admit a completion of its affine constraint system. At wave 205 the solver adds a conditional lattice penalty. The 76 one-body positions are absent from GPU training.

The CPU solver tests both, four, or all active followers and the no-release control according to the run commands. It orders the 32 largest-magnitude one-body eigenvectors first. Positions 76–79 prime mixed bank 4. Every candidate must preserve its 2-body angle words. The dual and compensation offsets, fixed-weight reads, and any subsequent coupled changes to W and the offsets are recorded separately. Changing W can affect the two-body error. A passing chemistry receipt and a matching full proof are both required before projecting a competitive result.

The four primary runs use 165 steps for waves 1–12, 125 through wave 246, 80 thereafter and 650 at wave 320. Each also starts with 96 continuous guided iterations. All four accepted 37,816 steps. The first ten columns of the S1 table precede the constrained chain. S4 uses four rank-6, six rank-8 and four rank-10 followers. The seed 2041 identifies the lock convention. The actual nested masks are fixed by candidate 289 of the seed-9542 screen in codes95.json.

```powershell
foreach($name in 'S1_r8_12_fb2','S2_r8_14_planted','S3_r6_14_planted','S4_graded_14_planted'){
    .\gpu95.ps1 $name train95.py $name $name 1 base 1
    .\post95.ps1 -Label $name
    foreach($part in 'all','4','2','0'){
        $opts=@()
        if ($name.StartsWith('S1_') -and $part -eq 'all'){$opts+='--optimize'}
        & $py -u -B proof95.py "runs/$name/patch$part/initial.npz" @opts
    }
}
$base='runs/S1_r8_12_fb2/patchall'
& $py -u -B rescue95.py $base 1 floor
& $py -u -B rescue95.py $base 4 joint
foreach($idx in 0,1,2,3){& $py -u -B proof95.py "$base/joint$idx.npz"}
& $py -u -B scale95.py "$base/joint1.npz"
& $py -u -B readback95.py "$base/joint1.npz" "$base/joint1.proof/proof.json"
Copy-Item -LiteralPath .\independent_closest.json -Destination .\independent_primary.json
Copy-Item -LiteralPath .\proof_closest.json -Destination .\proof_primary.json
& $py -u -B marginal95.py S1_r8_12_fb2
& $py -u -B bzero95.py runs/S2_r8_14_planted/patch0/initial.npz runs/S3_r6_14_planted/patch0/initial.npz synthetic/r6_p1_fb0/fixture.npy synthetic/r8_p1_fb0/fixture.npy
```

The timing and process IDs in diagnostic logs are observations. They are not deterministic artifacts. The initial CPU-only one-body pilots in this folder are development diagnostics on continuous Y, with just four two-body rows supplied to the mixed-bank lock. Their intermediate algorithms evolved during implementation. They are excluded from all ranked comparison tables. The direct-rounding negative control and the physical submissions use the full two-body grid. No scores are imputed to failed chemistry tables.

The additional B0 search compares 5+5+5 and 8+7 decompositions on the same recorded words. The saved alternate proofs reference the corresponding original B1–B14 traces. Reported coverage counts refer to distinct directed addresses in one replay, without multiplying by the number of decoders.

## Follow-up controls

The late release tests use the exact S1 wave-240 checkpoint. All 11,182 early positions are reinserted and checked with exact feasible locks, with zero forced choices in that shared prefix. Only waves 241–320 are trained again. Compare these as conditioned continuations. The prefix was guided by S1 throughout.

```powershell
& $py -u -B graded95.py
foreach($part in 'all','4','2','0'){
    & $py -u -B proof95.py "runs/S4_graded_14_planted/patch$part/nested.npz"
}
& $py -u -B bzero95.py runs/S4_graded_14_planted/patch0/initial.npz
.\gpu95.ps1 R8_suffix8 suffix95.py R8_suffix8 8
.\post95.ps1 -Label R8_suffix8 -Counts '0,15'
foreach($part in 'all','0'){& $py -u -B proof95.py "runs/R8_suffix8/patch$part/initial.npz"}
.\gpu95.ps1 R0_open suffix95.py R0_open 0
.\post95.ps1 -Label R0_open -Counts '0' -Fast -Proof
.\gpu95.ps1 R3_suffix3 suffix95.py R3_suffix3 3
.\post95.ps1 -Label R3_suffix3 -Counts '15,0'
& $py -u -B proof95.py runs/R3_suffix3/patchall/initial.npz
& $py -u -B proof95.py runs/R3_suffix3/patch0/initial.npz
& $py -u -B tune95.py runs/R3_suffix3/patchall
& $py -u -B tune95.py runs/R3_suffix3/patchall merge
& $py -u -B retune95.py
& $py -u -B retune95.py merge
& $py -u -B scale95.py runs/R3_suffix3/patchall/initial.npz
& $py -u -B ledger95.py
```

The optional nested S4 fit computes the minimum weighted rounding cost for every high-bank label, reducing each label to the incident rank for narrower packets. The reassembly computes its proof from those new words. The zero-input alternatives in this folder are separate from the schedules used for the matched release-count comparison.

All five safety and measurement conditions are checked independently. The trainers check a device mutex, check that the driver reports an empty GPU, reserve at most 1,190 MiB through Torch, sample device use against 1,500 MiB, and log the Windows peak working set. Hardware telemetry is sampled. The CPU receipts also report the working set, process ID and CUDA visibility. No program in the training or evaluation path invokes a remote runner.


R3 passed the local physics gates, so its leaders were re-emitted with the #94 delayed-anchor cache scheduler. That CPU-only pass used up to four independent workers, each with a single native steering thread and one BLAS thread. The longer schedule on B7 initially found no admissible paired plane at the requested dimension. The second pass tried B3, B7 and B9 again, with at most two workers. Schedule selection retains the cheaper verified legal trace at every position. The original, first-pass and final counts are independently recoverable from the proof, long and retry directories under the fully released R3 table. Copy scaling leaves the words unchanged. The solver-level scaling receipts retain the initial circuit count, and the final ledger uses the schedule selected by the full word hash.

## Reconstruct the final evidence

```powershell
$folder='runs/R3_suffix3/patchall'
& $py -u -B readback95.py "$folder/initial_scale/scale2.npz" "$folder/retry/proof.json"
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_final.csv
& $py -B report95.py
& $py -B discovery95.py
& python -B schema95.py
& $py -B manifest95.py
.\audit95.ps1
```

The independent reader reloads the molecular data directly from the raw file. It requires the complete official metric dictionary and candidate digest to match the original CPU receipt, along with zero phase or scratch errors across all loaders. Ineligible tables have no score. The passing control did not beat the supplied historical result. No score is certified by this local procedure.
