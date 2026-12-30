<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproducing experiment 146

Use native Windows PowerShell. All commands below assume the experiment workspace as the current directory. Each replay refreshes the corresponding receipt. To preserve the recorded results, work from a fresh copy under the same competition directory. The thread and scratch locations are set in [env.ps1](env.ps1). The GPU Python interpreter is the existing competition virtual environment. The compiler and cost audit use the installed Windows Python 3.13 with the official native Kickmix extension.

## Inputs and provenance

- The inputs folder contains only the five explicit #102 R9 files copied from its inputs/r9 folder and the continuous seeds generated in this experiment. The original corrected checkpoint is checked against SHA-256 c3244ad24ebf0a97c574eb59e4a854fe601c0d148c3c957f95097c7372c332fe.
- The training code, covariance and grid solvers, 1-body annealer, packed target, context, trees, and Apache notices come from the #139 workspace, which included the #135 NVIDIA kernels. [adapt146.py](adapt146.py) generates the local continuation and locking variants. [fit146.py](fit146.py) combines discrete sweeps with the #04da one-body and coupled objectives. All previously generated checkpoints and event logs influence resume behavior.
- The bank and compiler folders contain Apache sources, notices and native components from #144, including #143's generalized compiler. The local copies adapt partial banks and selection widths. The synthetic checks use one loader per size and no chemistry assertions.
- The raw evaluator, fixed shifts and FeMoCo76o113e FCIDUMP are read from the original official Windows verifier directory. [raw146.py](raw146.py) checks their hashes and verifies the reconstructed vectors. Raw replay can run independently of GPU search. The continuous format stores the physical offset directly. Seven-bit exports store the shifted offset and subtract the sum of W along the basis axis during evaluation.

## Replay the numerical results

```powershell
. .\env.ps1
python -B cost146.py
$files = @(Get-ChildItem -LiteralPath exports -Filter '*.npz' | ForEach-Object { 'exports/' + $_.Name })
& $py -u -B raw146.py inputs/corrected.npz inputs/9_127_48.npz inputs/9_127_45.npz inputs/9_111_47.npz inputs/8_118_53.npz @files
```

[results.json](results.json) reports raw-evaluator values. Floating-point solver estimates appear separately. The raw classification uses both error limits, the gap domain, Lambda above 49 and E_gap above 3.914898. Only seven-bit tables qualify for compilation.

## Fresh training

Use empty runs, exports, receipts and logs directories and the five #102 inputs. Run only on an idle RTX 5050, with no other GPU worker. [guard135.py](guard135.py) enforces worker admission and samples memory. [campaign146.py](campaign146.py) launches each GPU stage serially and checks release before starting the next one.

```powershell
. .\env.ps1
& $py -B adapt146.py
& $py -u -B raw146.py inputs/corrected.npz
& $py -u -B campaign146.py
```

The elapsed-time budgets can change the optimization trajectory between runs. The 48-copy lock uses 200 steps per early stage and the 45-copy lock uses 240. Both use a geometric 320-stage schedule with periodic LM polish. The cold starts lock only at or below 15 mHa continuous error. Run the independent replay commands above for all saved variants and cold checkpoints.

The optional follower entry point is [bankrun146.py](bankrun146.py). It requires a passing seven-bit base and an idle GPU. [promote146.py](comp/promote146.py) requires a passing raw receipt and runs the full 15-loader verification from the comp folder. These conditional paths do not furnish results without a qualifying table.

