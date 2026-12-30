# Omega CPU replay and trainer interface

New code is Apache-2.0. The NumPy module imports only NumPy, Python standard-library modules and the side-effect-free bank_solver82 module. The local Windows research drivers import common.py, which sets a hard working-set limit and isolates the CPU process. Run each driver in its own process. Do not import a research driver into a trainer.

## Native setup

Use the original directory depth so common.py can find the official verifier. Use a fresh copy under the same parent to keep this run's scored receipts and trace files unchanged. NumPy, SciPy, g++ 13 and psutil are needed. PyTorch is optional for the CPU autograd test. The tests use float64. No CUDA calls are needed.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TMP = $PWD.Path
$env:TEMP = $PWD.Path
$env:TMPDIR = $PWD.Path
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
python -B build85.py
& $py -B score82.py prep
& $py -B score82.py controls
& $py -B score82.py submission_base_11_127_37.npz
& $py -B score82.py (Get-ChildItem tables\ref_*.npz | Where-Object Name -NotLike 'ref_pair*' | ForEach-Object { 'tables/' + $_.Name })
~~~

The supplied bank_solver82_v2.dll is the #82 native dependency for angle-cost tables. Its source is bank_solver82.cpp. The new native target is omega_perm85.dll. Both use a single calling thread. The prebuilt binaries require x86-64-v3. Rebuild before using another architecture. The original measurements used the binary identified in results/build85_initial.json. The final source adds gauge-aware ordering for nonterminal L6 chains. The one-lock L6 and L12 paths are unchanged and verified by replay.

## Experiments

These commands are in dependency order. The drivers skip already saved tables and order caches. For a fresh fit keep only the original bases, strict control, reference tables and reference pair metadata in a separate replay copy. Do not combine cached orders from different base hashes. The compiler and scorer must run with assertions enabled.

~~~powershell
& $py -B -u run85.py A,42,2,24,12,6,9 A,42,2,16,12,6,9 A,42,2,22,12,6,9 A,42,2,18,12,6,9
& $py -B -u run85.py A,42,1,30,6,6,9 A,42,1,22,6,6,9 B,42,2,24,12,6,9 B,42,2,16,12,6,9
& $py -B -u run85.py B,42,2,22,12,6,9 B,42,2,18,12,6,9 B,42,1,30,6,6,9 B,42,1,22,6,6,9
& $py -B -u run85.py A,42,4,24,12,3,9 A,37,2,24,12,6,9 A,42,6,24,12,2,9 A,42,8,24,12,1,9 A,42,11,24,12,1,9
& $py -B -u control85.py
& $py -B -u train85.py C,42,2,24,12,6,9 C,42,2,16,12,6,9 CG,42,1,30,6,6,9 C,42,1,22,6,6,9 C,42,2,22,12,6,9 C,42,2,18,12,6,9
& $py -B -u trust85.py RA,42,2,22,12,6,16 CT,42,2,24,12,6,9 CT,42,1,30,6,6,9 CP,42,2,16,12,10,14
& $py -B -u trust85.py RA,37,2,24,12,6,20
& $py -B -u terminal85.py
& $py -B -u trust85.py RCT,42,1,30,6,6,24
& $py -B -u resume85.py RCT_42_1_30_6,16,0.02
& $py -B -u scale6_85.py 42,1,30 37,1,30 42,1,22 42,2,30 37,2,30 42,4,30 42,6,30 42,8,30 42,11,30
& $py -B -u triple85.py 16
& $py -B -u trust85.py RX,42,2,16,12,10,32 G,42,1,30,6,6,9
& $py -B -u fine85.py RX_42_2_16_12,32
& $py -B -u close85.py V ZRX 32 .006 .00000058
& $py -B -u close85.py V2 V 42 .018 .0000011
& $py -B -u polish85.py V V3 32
& $py -B -u close85.py V4 V2 26 .012 .00000078
& $py -B -u close85.py V5 V3 40 .018 .00000094
& $py -B -u polish85.py V4 V6 28
& $py -B -u polish85.py V5 V7 25
& $py -B -u close85.py V8 V6 24 .017 .00000081
& $py -B -u close85.py V9 V7 25 .018 .00000084
& $py -B -u offset85.py VO V7
& $py -B -u triple85.py 18
if (-not (Get-Content receipts\X_42_2_18_12.json -Raw | ConvertFrom-Json).passed) {
    & $py -B -u trust85.py RX,42,2,18,12,10,30
    & $py -B -u emit85.py full:RX_42_2_18_12 beam:RX_42_2_18_12
}
& $py -B -u score82.py tables/order_37_1_6_905_3.npz tables/order_37_2_12_85_3.npz
& $py -B -u tests85.py
& $py -B -u cpu_torch85.py
& $py -B -u emit85.py full:curve beam:A_42_2_24_12
& $py -B -u strong85.py RA_37_2_24_12 T_37_1_30_6
& $py -B -u emit85.py full:RX_42_2_16_12 beam:RX_42_2_16_12
& $py -B -u emit85.py full:RA_42_2_22_12 beam:RA_42_2_22_12 full:CT_42_2_24_12 beam:CT_42_2_24_12 beam:CP_42_2_16_12
& $py -B -u emit85.py suffix:rest
& $py -B -u bridge85.py
& $py -B -u replaykernel85.py
& $py -B -u audit85.py
& $py -B -u publish85.py
& $py -B -u chart85.py
& $py -B -u package85.py
& .\seal85.ps1
~~~

The score entry point uses the official raw reader and checks raw and cached hashes. It writes one receipt per file and updates the PID and peak RSS. The audit independently decodes the saved traces, binds every before and after word to each archive and repeats the six negative controls. Small floating-point changes between BLAS versions can change matching branches. Use the archived hashes for this run.

## Trainer integration

~~~python
import numpy as np
import omega_cotrain85 as omega
import bank_solver82 as bank
P = bank.output_basis(24, 82)
H = bank.curvature(q, tree, W, matched_eigenvalues)
# gauge is [1473,5], high-bank constant and repeated across the 15 nodes.
proposal = omega.lock_suffix(q, tree, W, H, gauge, locks=2, m=24,
                             L=12, basis_seeds=(82,), trials=6)
idx = proposal['order']                   # new slot -> old source
q2, W2 = proposal['q'], proposal['W']
words = q2[:, 60:].reshape(-1, 3, 5)
cert = omega.compile_chain(words, proposal['P'], 12, beam=8)
~~~

Supply the same physical H as run85.weighted with alpha 0.12 to match this study. The example uses the unaugmented curvature. Move every row-indexed buffer with idx. W2 already carries the 11 within-rho permutations. The copy offsets stay fixed. Reconstruct H2_I as offset + W2.sum(1). A change in sign frame changes the orientation of some earlier angles. Recompute angles or transform their velocities and reset curvature history before resuming the optimizer.

The optional relax(theta, H_suffix, P, order) callback receives signed bins in the destination gauge and returns an array with the same shape. Pass an independently constructed physical objective to the loss below. The refit(q, W, order) callback receives the final integer candidate and transported weights. Preserve the submitted words on zero-amplitude branches.

~~~python
# theta_rad is in the physical, post-sign chart. The trainer must include
# the first 76 rows as optimized variables or constant tensors.
theta = theta_rad[:, 60:].reshape(-1, 3, 5) * (64.0 / np.pi)
loss = loss_chem + mu * omega.parity_loss_l12(theta, P, rank_weight=0.35)
loss.backward()
~~~

A tensor with shape [A,5] requests word-level checks. With several nodes the default constrains adjacent deltas. Set zero=True for zero word checks. The output rank penalty always acts on differences between neighboring rows of each delta, cancelling the bank intercept. The low loss averages over all low checks, nodes, lanes, and six payload bits. The rank term averages over its own independent check set. The unobserved part of the last singleton bank contributes no checks. Smooth cardinal signs have zero derivative at exact integers. Use a bounded fractional displacement at initialization.

At projection time use project_chain with initial set to a feasible current suffix to re-open the deltas. A common XOR alone preserves all deltas. Recompute c,V through validate_chain after every step. The CPU bridge invokes #80 in a child to avoid loading its research environment into the trainer. The trace-saving driver uses the static two-phase emitter on L6. The bridge deliberately uses the original narrow emitter and may return different counts.
