# Reproducing Astra 98

This is a native Windows experiment with one RTX 5050 Laptop GPU. Work from the directory containing this file with PowerShell 7. The numerical environment in env94.ps1 is Python 3.13.7 with PyTorch 2.11.0+cu128, NumPy 2.5.5 and SciPy. Compilation uses the local MinGW g++. System Python supplies jsonschema. Local code and modifications are Apache-2.0. The official reference, fixed shifts and scoring code remain external.

## Verify the preserved table

Run the following command in this directory.

~~~powershell
pwsh -NoProfile -File .\verify98.ps1
~~~

The verifier script is CPU-only. It checks every file against the SHA-256 index before and after the replay. It reruns both trellis checks, re-evaluates the continuous and partially locked tables from raw FCIDUMP, reopens the exported archive with the original chemistry reader and replays the archived physical gate streams in both directions. The original source tables, stored chemistry dictionaries, loader digests, phase coefficients, scratch bits and six mutations per packet are checked. Symbolic scripts operate on compressed JSON gate streams. They produce no binary submission circuits. Scores are local projections.

The independent chemistry path reads the original FCIDUMP in a separate process with CUDA hidden. The primary numerical code caches verified arrays from the same raw loader. CPU scripts cap their Windows working set before numerical imports. The 1,038 MiB request reserves four MiB of accounting margin. The four thread-count variables for OpenBLAS, OpenMP, MKL and NumExpr are one. Device setup uses a mutex, asserts an empty GPU, limits the caching allocator to 1,190 MiB and checks device use at logged stages against 1,500 MiB. The CSV records device release. Peak hardware memory between samples is not directly instrumented.

## Input chain and isolated regeneration

Preserve the completed experiment. To rebuild, copy the packaged root source files with extensions .py, .cpp and .ps1 plus LICENSE, NOTICE and retained notices to a fresh sibling under the same sota_strike directory. Leave generated libraries, logs, manifests, caches, data and run folders out of the copy. Start98 and baseline98 require the two named upstream cold experiments in their original locations. The official package lives under ../../data/official/verifiers/dfthcsos. The discovery validator expects ../chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json with digest d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6.

The licensed #96 code transfer and original source hashes are logged in import98.json. Import98, adapt98 and locks98 describe source preparation, including the initial mixed-chain edits. The packaged source files include subsequent refinements and are the execution versions. Do not rerun source preparation during a numerical rebuild.

- The 11/127/37 state comes from ../chem_astra_gpu96_2xcont_shl1280_disjoint_sub255m/runs/depth/k137. The state manifest SHA-256 is f3a9915bb4bba99db8f98992def6aa5ec87070e1eee95856c5befe65c47b65d4. It continues the #83 cold, #95 signed and #96 depth chain.
- The 9/127/48 state comes from ../chem_astra_gpu90_r10_r9_leafcure/runs/C/continuous/phase5. The manifest SHA-256 is b6432a28192acc6ca55cfead6e4721aee7215753533f3d70287157f51a0bdc77. The 62k label follows the experiment brief. The original solver records 600 PSD initialization steps, 7,600 positive steps and 55,500 signed steps. The final 10,000 already have zero base and tangent weight. Only the added 75,000 steps are new to this trajectory.
- The solver starts from raw U and W before evaluation-only offsets, with every manifest array verified. Both starting errors are independently recomputed. The older-grid comparisons are authenticated against the original #96 endgame base and joint0_0 table. The #96 winning score comes only from its independent receipt. The two-body words and tree of each coefficient start must exactly match the base.

## Run order

Use a fresh directory as above. Stop on any nonzero exit. The actual run overlapped independent CPU jobs with the serial GPU stages. The following order is equivalent for replaying the inputs without concurrency between stages. Source-only reproducibility does not imply bitwise-identical retraining across hardware and numerical library versions.

~~~powershell
. .\env94.ps1
& $py -u -B start98.py
& $py -u -B baseline98.py
.\build98.ps1
& $py -u -B unit98.py
.\gpu95.ps1 depth depth98.py depth 11
& $py -u -B checkpoint98.py depth
.\gpu98.ps1 probe
.\gpu98.ps1 shl
& $py -u -B mid98.py
.\track2.ps1
if(Test-Path 'runs\R9SHL320\cpu.json'){.\follow9.ps1}
.\primary98.ps1
& $py -u -B resolver98.py 2
~~~

Each GPU launch requires zero occupied device memory. The 11-group branch carries one L-BFGS trajectory for 90,000 steps. The extra 10,000-step solve uses a fresh history from 217k. The 64-wave choice uses minimum unshifted CPU e₂. SHL1280 denotes the 1,144-wave schedule used by #96. It budgets 148 steps for the first 48 waves, 114 through wave 984, 80 in the tail and 650 at closure. CPU partial-lock checks evaluate the continuous values of the unlocked coordinates. Mid98 uses sealed state hashes and can read while the GPU moves to later waves.

The rank-nine branch runs another uninterrupted 75,000 signed steps with β = 10⁻⁵ and γ = 0. Checkpoint98 may be run with depth9 --partial in a separate CPU process to read the first four checkpoints during that stage. Track2 runs the same reader on remaining endpoints after the GPU exits. The unrounded final CPU e_c controls a 13.0 mHa gate. The open gate starts the short SHL320 probe. Follow9 optionally fits the one-body part on the same grid when its e₂ is at most 21 mHa. This extra screen limits work on the short branch and does not change the 13.0 mHa decision.

Primary98 runs the endgame, verifies the low-λ start, and launches the main H1 through H5 variants with four independent single-thread workers. Resolver98 reads the sealed initial results and selects further fixed-assignment budgets from the first coupled endpoint. The job lists and parameters are recorded in primary.plan.json and resolver.plan.jsonl. In a sequential rerun the order of independent workers can differ. The exact numerical test points, seeds and schedules are archived in the per-arm configuration files. H2B3 uses a four-node chain with one eight-bit and two ten-bit constraints. The retained order has no exemptions on the one-body prefix or mixed bank. The optional imp settings search legal edge orders before and after optimizing the ordinary prefix. Conditional update costs are only proposal criteria.

## Older-grid controls

The P-prefixed comparison jobs start from the older grid. Every candidate uses a fresh coefficient and word fit. The slash-separated spec gives run name, design name, assignment cycles, restarts, discrete sweeps and options. The comparison recipes below apply to the observed control trajectories.

~~~powershell
& $py -u -B waves98.py bonus 4 PH1/H1/6/2/27/std PH2B3/H2B3/5/1/24/std PH2/H2/6/1/24/std PH1mix/H1mix/6/2/24/std
& $py -u -B waves98.py ordered 3 PH1soft/H1/6/1/35/imp1,quad6 PH2soft/H2/6/1/34/imp2,quad6 PH3soft/H3safe/6/2/34/imp1,quad6
& $py -u -B waves98.py terminalcontrol 1 PH1right/H1right/6/1/37/std PH1reorder/H1mix/6/1/34/imp8,quad7 PH2lite/H2lite/7/1/31/imp7,quad7
& $py -u -B continue98.py firstfit 3 PH1mix/fit/6 PH2B3/fit/5 PH2/fit/5 PH1/fit/6
& $py -u -B bank98.py PH1mix
.\refine98.ps1
.\continue_pair98.ps1
& $py -u -B continue98.py deeper 1 PH1reorder/deep PH2lite/fit/6
& $py -u -B exact98.py extensions/PH1mixfit/step5.npz PE1 5
& $py -u -B block98.py diagnostic98.json extensions/PH1mixfit/step5 extensions/PH1more/step3 extensions/PH1fit/step4 arms/PH1right/coupled0 extensions/PH2B3fit/step1
& $py -u -B relax98.py extensions/PH1more/step5.npz PR1 7
$path=(Get-Content 'extensions\PH1rightfit\best.json' -Raw | ConvertFrom-Json).path
.\close98.ps1 $path PH1close
& $py -u -B exact98.py $path PEright 1
~~~

The L12 bank extension prices the conditional four-row XOR restriction in a common coset. The ranking approximates interactions across row sets. A complete nonlinear objective comparison controls replacement. The unit test separately reconstructs the omitted quadratic cross term. The row-by-row extension computes the actual assignment at each proposed change and includes the induced rank correction from the gap constraint. It rejects a sweep unless the predicted final errors agree with a new full reconstruction to within 10⁻⁹ Ha. The blockwise diagnostic optimizes W without enforcing simultaneous chemistry criteria. Relax98 alternates block W fitting, legal parity updates and fixed-assignment continuation on physical words. All pass decisions use the unmodified reader.

## Compilation and independent replay

The D-CHEM-0032 implementation uses the #96 terminal functional and deferred low-monomial search. Every emitted trace is reread and checked against the exact table. The rank-20 and rank-22 costs are targets. A valid fallback can cost more on particular words. The score uses actual replayed CCX. The one-body and two-body preparation cost for the winning shape is 6,439 and Q is 405. A fixed-word normalization continuation can reuse a proof only with identical angle words and tree, followed by full replay.

~~~powershell
.\compile98.ps1 PR1 tuned 2
& $py -u -B sharpen98.py PR1 1
.\compile98.ps1 PH1reorderfit tuned 1
~~~
 
The extra lower-cost controls use the same calibration and the same measured compiler. For local regeneration, run the following after the preceding stages. The single-row and relaxation trials below depend on the indicated saved endpoints. If a separate retraining selects a different path, retain the first passing receipt and record the divergence.

~~~powershell
.\extra98.ps1
& $py -u -B continue98.py midfit 1 H1allordered/fit/6
.\retry98.ps1 H1fit N1all 7
.\retry98.ps1 H1mixfit N1mix 5
& $py -u -B regrow98.py extensions/H1allorderedfit/step2.npz N1cheaper 6
.\retry98.ps1 H1allorderedfit N1final 5
& $py -u -B tight98.py PH1reorderfit
& $py -u -B lead98.py PH1reorderfit 1
& $py -u -B lead394_98.py PH1reorderfit 1
foreach($k in 3,9){& $py -u -B leader96.py PH1reorderfit $k}
& $py -u -B batch96.py arms/PH1reorderfit gather
.\compile98.ps1 H1rightfit fast 1
.\compile98.ps1 H1orderedfit tuned 2
& $py -u -B tight98.py H1orderedfit
& $py -u -B lead98.py H1orderedfit 2
& $py -u -B lead394_98.py H1orderedfit 2
& $py -u -B queue96.py proof arms fast 3 PEright H5pairfit
& $py -u -B queue96.py proof arms fast 1 H5fit
& $py -u -B queue96.py proof arms tuned 3 N1mix
& $py -u -B lambda96.py arms/N1mix/result.npz
& $py -u -B tight98.py N1mix
& $py -u -B lead98.py N1mix 3
~~~

The terminal and leader refinements work on immutable words. The stronger follower search extends the 3/4/5 low-monomial order to more permutations. The additional 95-plane attempts record failure as well as success. The focused leader runs use seeds 189 and 394 with budgets of 23 and 33 million, respectively. The proof aggregator selects a cheaper trace only after independent decoding. Each normalization run leaves angle words and tree unchanged. Its replay recomputes the projected score with the cheaper verified trace and its own measured λ_eff.

The trial log bank_test3.log records a numerical audit of simultaneous four-row replacements. The earlier development diagnostics bank_test.log and bank_test2.log documented the initially omitted cross term. The final implementation uses an independent full-objective test before restoring a bank and includes the corrective term in its direct test. The status printer and intermediate summary files do not control feasibility.
 
The final all-m20 trial has a short dependency chain. After primary98 and the older-grid comparison, run extra98, midfit, and the H1allorderedfit continuation as above. The solver selected the second recovered weight fit, then a normalization fit on precisely those words. The additional single-row and alternate descent experiments are retained for comparison.

~~~powershell
& $py -u -B jointfit96.py extensions/N1final/step0.npz N1joint 4
& $py -u -B queue96.py proof arms tuned 4 N1final
& $py -u -B lambda96.py arms/N1final/result.npz
& $py -u -B dual98.py N1final
& $py -u -B tight98.py N1final
& $py -u -B lead98.py N1final 4
& $py -u -B lead394_98.py N1final 4
& $py -u -B initial98.py N1final
& $py -u -B batch96.py arms/N1final gather
~~~

Dual98 retains the first normalization summary in original.json and starts a second search from the unscaled passing table. Flex98 adds a squared penalty for exceeding a two-body margin while preserving the original assignment-aware one-body loss and gap retraction. The archive selected by the lowest passing λ_eff has to match the original angle words and tree exactly. Initial98 tries one first-packet schedule. Seed-dependent wire scheduling may yield no improvement. The gather step reads only verified traces on the correct word digest.

## Regenerate the evidence

At the end of the numerical queues, every passing promoted table must have its complete proof. The independent all-table replay evaluates them on one fresh raw FCIDUMP parse. The lower score among fully replayed candidates wins. The verification command in the first section rereads the final selection on its own.

~~~powershell
& $py -u -B vectors98.py
& $py -u -B replay96.py
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.free,utilization.gpu --format=csv | Set-Content -Encoding ascii gpu_final.csv
& $py -u -B audit98.py
& $py -u -B data98.py
& $py -u -B report98.py
& $py -u -B chart98.py
& python -B schema98.py
& $py -B manifest98.py
& $py -B manifest98.py --verify
~~~

Do not modify the proof index or mix different word digests. The winning archive and proof index must match the independent receipt. The file-set digest is deterministic for the preserved files. Elapsed times and process metadata are expected to differ on regeneration.

