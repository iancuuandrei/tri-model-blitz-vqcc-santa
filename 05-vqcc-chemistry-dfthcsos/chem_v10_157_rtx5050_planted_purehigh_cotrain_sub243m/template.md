## VERIFIED chemistry

The VERIFIED label applies to every value in this section. The reference package hashes are pinned in [official.json](official.json). The FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. [raw.py](raw.py) reparses the reference and calls the unmodified angle-word evaluator for complete tables. The required limits are both errors at most 20 mHa, E_gap above 3.914898, Lambda above 49, and a valid gap domain.

| VERIFIED table | e₁ mHa | e₂ mHa | E_gap | Lambda | λ effective |
|---|---:|---:|---:|---:|---:|
@TABLES@

The cpu_ rows are shorter controls using FP32 increments, FP64 residual checks and no StageLM. The hybrid_dense15 row starts from a copy of the GPU checkpoint at stage 103, with 213 angles fixed, and completes locking in 44 CPU stages. The H1 rows apply bank98 compression to the corresponding dense tables. The H1 screen raised the hybrid errors from 19.521 and 25.462 mHa to 56.779 and 28.696 mHa. These CPU and hybrid results cannot establish end-to-end GPU performance. Each completed grid was checked over all addresses, including the bank shared between the one-body and two-body rows. The reported fits are finite searches. None of the failures proves an architecture impossible.

### VERIFIED continuous inputs and GPU push

| VERIFIED checkpoint | e₂ mHa | λ effective |
|---|---:|---:|
| [11_127_35](receipts/continuous_11_127_35.json) | 11.629350771 | 46.964332690 |
| [11_127_37](receipts/continuous_11_127_37.json) | 10.526600404 | 46.942606438 |
| [12_111_35](receipts/continuous_12_111_35.json) | 12.608567296 | 46.993010149 |
| [15_95_29_high](receipts/continuous_15_95_29_high.json) | 12.242964350 | 47.554240805 |
| [CPU15](receipts/continuous_CPU15.json) | 12.394460750 | 46.994519878 |

Continuous replay uses ideal one-body eigenvectors with the unmodified vector evaluator. These measurements do not certify a discrete loader. The 15/95/29 deep pass ran for 790.146 seconds of numerical work, saving the lower two-body error at the expense of higher effective lambda. It missed the PROJECTED target of 11.6 mHa.

@DIAGNOSTIC@

## VERIFIED compiler finding

A planted control must already exist on the incoming word and survive the XOR transition. With an independent dither for each batch, the low bits can change even when both endpoints are bank-constant. On entry from a full-width predecessor the mixed part can still have rank 30. To use the cheaper emitter on the first marked transition, constrain the predecessor as well, or explicitly account for that entry cost.

Each row below is a VERIFIED isolated loader on 1,473 addresses. The three matched cases keep the same carrier and source word data. The entry case has an unrestricted predecessor. The independent case uses different bank residues at both endpoints. The shared case uses identical residues. All used 64 native shots per address per direction, rejected at least 11 mutations, used at most 128 qubits, and recorded zero word, phase, scratch, selection and Z_POW errors.

| VERIFIED fixture | Entry CCX | Independent CCX | Shared CCX | Shared controls including car5 |
|---|---:|---:|---:|---:|
| m=20 | [293](probe/m20_entry.json) | [230](probe/m20_independent.json) | [217](probe/m20_shared.json) | 15 |
| m=16 | [293](probe/m16_entry.json) | [203](probe/m16_independent.json) | [185](probe/m16_shared.json) | 19 |
| m=14 | [293](probe/m14_entry.json) | [190](probe/m14_independent.json) | [170](probe/m14_shared.json) | 21 |

| VERIFIED fitted transition | CCX | Q | Preserved high controls |
|---|---:|---:|---:|
@PAIRS@

## PROJECTED resource arithmetic

All values in this section are PROJECTED, assuming λ effective 46.93, Q 405, fixed Toffoli cost 6,245, B0 cost 278 and full leaders priced at 270 CCX. The entry uses the assumed leader price, and later transitions credit only the low planes available on both endpoints. Pair prices substitute for whole families. This is a conditional sensitivity calculation. Actual loader prices can vary. See [projections.json](projections.json).

| PROJECTED schedule | Brief CCX | Independent CCX | Independent score | Shared CCX | Shared score |
|---|---:|---:|---:|---:|---:|
| P7_m16_35 | 3463 | 3656 | 257,673,154.05 | 3548 | 253,567,717.65 |
| P9_mix_35 | 3389 | 3603 | 255,658,449.15 | 3474 | 250,754,733.45 |
| P11_sota_35 | 3206 | 3470 | 250,602,680.25 | 3306 | 244,368,499.05 |

## VERIFIED implementation and resource limits

The GPU solve uses strict FP32 normal products with TITAN_TF32=0 and both PyTorch TF32 flags disabled. The inherited solver retains FP64 angular coordinates, residual anchors and trust checks. The lock beta is 5e-7. The main ladder orders by Schur stiffness. Adaptive arms weight stiffness by the squared grid stride. Both compare floor and ceil using the current residual gradient and local quadratic cost. Each milestone refreshes legal residues for free banks. Frozen residues stay fixed. The shared arm also constrains B7 so that all seven marked transitions can preserve the same controls.

An initial implementation padded 12 rows while indexing from address 76. The frozen-residue assertion stopped that exploratory run, which is excluded from all results. The corrected implementation pads 76 rows. [Exhaustive tests](checks/grid_exhaustive.json) matched the scalar minimum in 1,050 cases and checked frozen residues. [Additional tests](checks/grid_tests.json) checked signed gauge conversion and the periodic-guide gradient.

@RESOURCES@

## Reproduction

Use a clean copy of this directory for new runs. The supplied controls and local continuations have already been replayed. [hybrid.ps1](hybrid.ps1) records the fallback path used during external device contention. [env.ps1](env.ps1) selects Windows Python and the read-only Google verifier. Continuous seeds were downloaded with read-only rclone copy from the supplied job04c folders. The source labels, shapes and file hashes are in [inputs/starts.json](inputs/starts.json). The packed trees come from #150, the 12/111/35 tree comes from the local job04c winner, and the 15/95/29 seed is #149 CPU15. All added code is Apache-2.0. No submission or remote write occurred.

The following Windows commands use the saved checkpoints. Run only on an idle RTX. The queue skips completed locks. Launch host.ps1 separately during training or after all locks have finished. The CPU bank screen uses the completed dense table. Replay uses a fresh process after the GPU and host fit workers exit.

~~~powershell
. .\env.ps1
& $py -B exhaustive.py
python -B unit.py
python -B probe.py
python -B prices.py
python -B actual_cpu.py
& $py -B -u deep.py
.\queue.ps1
.\host.ps1
.\bank.ps1
.\replay.ps1
python -B diagnostic.py
python -B full_diagnostic.py
python -B windows.py
python -B refine.py
python -B densecompile.py (0..14)
python -B full_dense.py
python -B windows_dense.py
.\replay.ps1
python -B report.py
python -B hashes.py
~~~