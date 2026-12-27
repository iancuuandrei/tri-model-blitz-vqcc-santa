# Reproducing the supporting diagnostics

The top-level source archive builds the candidate independently. In its driver directory the verification option runs the Google verifier and the native arithmetic tests can be added with the diagnostics option. The receipts in the reference folder are the parent team's Google receipts. I computed their new stage and macro tables against a byte-identical fresh build.

## Reading the evidence

The candidate and reference folders carry separately hashed official receipts, including the draw-to-salt mapping in verifier-run-0-1-2.json. The engine files belong to the candidate. Their inputs and masks coincide with the corresponding Google draws. They do not add independent shots.

In each profile directory, calls.csv attributes costs by the source call tree. Parent identifies the enclosing invocation. start_T counts the prior raw nonlinear gates in that stage. Inclusive rows overlap. For summation use own_T, own_lowered_T and own_mean_T. Each .loops.csv path lists source line numbers from the outermost instrumented call to the measured operation, with its leaf call id under parent. The raw counters are taken on the generating arithmetic. HMR includes del_and and does not include unrelated R operations. The two liveness measures are complementary. The source allocator reports clean qubits available for a new allocation and the final idle-window scan counts only uninterrupted intervals after known resets. A physically untouched qubit can remain allocated inside a live word.

The reference coverage files add entry counts for Python arithmetic and linear helpers, including routines without nonlinear operations. Loop entries refer to successful iterations of CPython FOR_ITER instructions. A function spanning the stage transition can accumulate charges in a stage it entered before the transition. These zero-entry parent records are intentional. The separate per-call table covers every charged source path. The unit of the exit and peak columns is allocated qubits, with min_clean measured against 889. The gate profile is reconciled to the raw stage, then the compiler's local rewrite maps place the costs on the final circuit. The replacement of the two F10 middle terms by a product of sums uses the first middle term as a reporting slot.

## Optional control census

In the driver directory after an ordinary candidate rebuild, copy profile_all.py and test_schedule.py from research into the directory. Set VQCC_HOST to the benchmark project and export its path to WSL in the same manner as replay.ps1. Run the following in a fresh source extraction with no profile0 directory. The diagnostic only emits the key round trip. It leaves out the intervening converter, sampler, and scan. Those stages are included in both complete circuits.

~~~powershell
python -B prepare.py profile0 --early
python -B init_stack.py profile0
python -B stack_config.py profile0
python -B profile_control.py
python -B profile_all.py
wsl.exe -e bash scope.sh python -uB profile0/run.py
wsl.exe -e bash scope.sh python -Bu test_schedule.py
~~~

For a full independent parent rebuild start in another clean source extraction. Repeat the arithmetic fixture and compiler preparation steps of replay.ps1, omitting only the extract_opt.py invocation. The parent final static count is 332,413, so the candidate assertion at the end of replay.ps1 does not apply to the control. Use the same native jet macro generation, stack/run.py and local_lower.py steps. Rename this generated stack directory to control. Copy the reference receipts from the evidence archive to receipts/reference. With the optional control census generated, use the following commands for attribution.

~~~powershell
python -B account.py compile control/local/first.kmb receipts/reference_counts
wsl.exe -e bash limit.sh receipts/replay_control python -Bu account.py salts control/local/first.kmb receipts/reference_counts receipts/reference
rustc --edition=2021 -O -C codegen-units=1 -C target-cpu=native -o tmp/guard_replay.exe guard_replay.rs
python -B gate_profile.py reference
~~~

The source archive contains the full rank-window certificate. The supplementary scripts in research test its one-direction extensions and the combined half-step. RANK_CERTIFICATE.md describes their inputs and scope. No gate stream is needed for either matrix search.
