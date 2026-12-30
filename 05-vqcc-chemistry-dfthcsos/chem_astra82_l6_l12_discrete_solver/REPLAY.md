# CPU replay and trainer interface

Use native Windows PowerShell from this folder. The published package needs NumPy. Cross-bank Hungarian assignment also uses SciPy. The optional rebuild uses g++ 13 and psutil on the system Python. The standalone library consists of bank_solver82.py, bank_solver82.cpp, the compiled bank_solver82_v2.dll, build82.py and LICENSE. The included binary targets x86-64-v3. Rebuild before loading it on a different CPU. No external GPU, trainer or physics modules are imported by the solver.

## Environment and fast checks

~~~powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TMP = $PWD.Path
$env:TEMP = $PWD.Path
$py = 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
python -B build82.py
& $py -B tests82.py
& $py -B score82.py tables/extra06.npz tables/j24_12.npz tables/j22_12.npz
& $py -B audit82.py
& $py -B extend_audit82.py
& $py -B limit_audit82.py
~~~

The last three commands read the saved artifacts, replay gates, and regenerate CSVs. The score reader overwrites the corresponding receipt with a new PID and working-set observation. When preserving the original hashes, run the replay on a separate local copy at the same relative depth. No salts, WSL or accelerator steps are used. The input archive hashes and official dependency paths are in cache/prep.json. Raw caches are derived from the official checked FCIDUMP. They can be regenerated with score82.py prep followed by score82.py controls.

## Trainer example

~~~python
import numpy as np
import bank_solver82 as b
# q is the post-sign uint8 table. evals is indexed by submitted one-body
# row after the absolute-overlap Hungarian pairing on the ideal Hamiltonian.
H = b.curvature(q, tree_edges, W, evals)
P = b.output_basis(24, seed=82)
fit = b.fit_pair(q[:,65:70], q[:,70:75], H[:,65:70], H[:,70:75],
                 P=P, L=12, steps=1024, seed=82)
take = fit['order']
q_new = q[take].copy()
q_new[:,65:70] = fit['prev']
q_new[:,70:75] = fit['words']
W_new = W.reshape(-1,W.shape[-1])[take[76:]-76].reshape(W.shape)
c, V = b.materialize(b.pack5(q_new[:,65:70] ^ q_new[:,70:75]), P, 12)
~~~

The example uses pure physical curvature. pair82.py adds a 0.12-weighted fixed-offset one-body contribution on two-body rows. fit_pair confines swaps to a bank and a group, so the high gauge stays valid. For shapes with a different B, explicitly pass group IDs. The default groups are 76 one-body rows followed by 127 rows per rho. Always carry every other row-indexed trainer array with the same permutation. If the preceding transition is already locked, check it again. The fit changes both endpoints. For an existing chain use extend or extend_costs, which preserve the entire incoming suffix of XORs. The returned tail includes the updated former first node. The wrapper does not touch environment variables, threads, devices or the working directory.

- fit and fit_costs accept post-sign words, nonnegative per-bin-squared weights or arbitrary [A,5,64] costs. fit uses exact fixed-order L15 optimization. fit_full additionally supports Hungarian moves. Cross-gauge moves require invariant endpoint payloads or explicit repricing in the new gauge, as in rematch82.py.
- Each output basis P has shape [m,30]. Columns are in lane-major order with the least significant bit first. The solver returns c[H,30] and V[H,L,m]. For each legal slot, D = c XOR ((F V P) mod 2). The final partial bank uses a valid unobserved extension. The common M16 gauge is recovered by XOR of bits 6 and 5. All movement costs use signed bins −32 through 31.
- prices returns the exact minimum and a packed winning word for every syndrome. For large check spaces stream one bank at a time. joint optimizes a shared-P L15 chain over at most 512 syndromes. All kernels run on the calling thread. Use one call per CPU worker.
- For L below 15, the solver performs weighted prefix elimination, exact scoring of feasible whole-word coordinate flips, randomized order proposals and deterministic pair swaps. It gives a feasible local solution. It provides no global bound on the best feasible chemistry.

## Research driver order

Run serially with the environment above. The scripts are checkpoint-aware where indicated. Preserve the names of all saved receipts. Each solver or compiler reads only its own local input snapshots and the external official modules.

1. Run score82.py prep and controls, then experiment82.py all for the fixed k14 discrete grids. Run ladder82.py to obtain the 15 matched results and five frozen-D14 two-lock stresses. Run emit82.py with the f1 names and gauge. Run static82.py on the L6 and L8 f1 names.
2. Run polish82.py with arguments k_24_15,1,1,1 and k_22_15,1,1,1, then residual82.py with pk_22_15,try22,6,0.10 and pk_24_15,try24,6,0.10. Each comma-separated tuple is one argument. Run emit82.py try22 try24.
3. Run rematch82.py 24 1 2 4 6 8 10 11. For each two-digit depth nn run residual82.py r_24_15_nn,tailnn,8,0.10 except depth 06, which uses 0.065. Continue with tail06,extra06,10,0.04. Run scale22.py, followed by residual82.py wide02,rev22,7,0.10. Run finalpass82.py tail wide stress extra06 rev22 and emit82.py pass_extra06. The latter uses slower 3+8 leaders and paired-plane beam search.
4. Run pair82.py with 24,12 22,12 18,12 16,12 30,6 22,6. For each m,L run structured82.py pair_m_L,jm_L,9,0.10 with digits in place of m and L. Continue with j18_12,end18,18,0.038 and j16_12,end16,18,0.038. Run emit82.py with all pair, j and end names, then static82.py on the four L6 results. Run finalpass82.py j24_12 j22_12, then scale12.py 24 2 4 6 8 10 11.
5. Run limit82.py, emit82.py limit16, scale12.py 16 2 and finalpass82.py limit16. Run audit82.py, extend_audit82.py, limit_audit82.py, then publish82.py. When workers have exited, use finish82.ps1 to check the processes, build the standalone archive and update the manifest. No reference directory is used as a working directory. Repeated floating-point optimizations can follow different assignment branches across BLAS or CPU builds. Treat the archived per-table measurements and traces as the evidence of this run.


