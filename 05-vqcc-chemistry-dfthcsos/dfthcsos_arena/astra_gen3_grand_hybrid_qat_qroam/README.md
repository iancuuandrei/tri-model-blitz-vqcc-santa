# Real FeMoCo76o113e · grand hybrid

**2.686103× over the Google sample** on the unmodified local verifier. The best cost is **1,249,244,457.566352**, down 34.79% from the previous team record. The requested 4×–15× range starts at 838,899,897.08 and was missed. The multiplier compares resource scores. Wall-clock time for classical verification varies with WSL and host load.

[Winning ZIP](official_grand_hybrid_dfthcsos.zip) · [Receipt](official_verify_receipt.json) · [All results](results_grand_hybrid.json) · [Input hashes](INPUTS.sha256) · [Artifact hashes](SHA256SUMS)

## Certified runs

All entries have R = 65, B = 132, brot = 8, k2 = 4, J = 3 and 25 circuits. The verifier simulated 64 shots at each of 8,656 addresses. Every circuit uses zero Z_POW gates. Neither the official code nor the fixed symmetry shifts were changed. Nothing was uploaded.

| Raw CLI output | C | Active addresses | Max circuit Q | Total Q | ANGLES T | Total T | Score | Gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Compiler control](paired8.raw.json) | 31 | 5,558 | 123 | 424 | 41,900 | 64,437 | 1,313,955,769 | 2.553815× |
| [Refitted](paired27.raw.json) | 27 | 5,476 | 128 | 421 | 39,250 | 59,325 | 1,251,551,743 | 2.681151× |
| [Best](paired26.raw.json) | 26 | 5,321 | 128 | 421 | 38,100 | 57,564 | 1,249,244,458 | 2.686103× |

The winning errors are **0.0112300052 Ha** and **0.0196900000 Ha**. Lambda is 336.806397 Ha, E_gap is 3.968116 Ha and lambda_eff is 51.548303. At these metrics and 421 qubits, 4× would leave 19,191.71 Toffolis for ANGLES after the 19,464 heuristic Toffolis. This compiler uses an even number across two passes, so it would need to reach 19,190. At 15× the heuristic alone exceeds the budget. Both statements apply only to this configuration.

The reference is 3,355,599,588.3155375. The previous eight-bit submission scored 1,915,589,098.028098. The winning ZIP SHA-256 is `28a68b6247496986bdd3b29a5d82aedb32f34ce3252c5141e8b95e8514e35d71`. The verifier's canonical digest is `1a1d03223b161c4dc8b7a04297a0199fac8c10630a5e2099e33cdc925f608605`. It covers KMB bytes and six factorization arrays. [deliver.py](deliver.py) recomputes it independently, checks the packaged shifts and score arithmetic, and compares each ZIP member with the files actually verified.

## Method and evidence limits

* [fit.py](fit.py) loads both starting archives and associates their interpolation copies with the shared ten-bit parents. It fits the packed symmetric-pair residual F = XᵀX − H using the exact gradient XF of ‖F‖²/4, with a preconditioned L-BFGS-B solve. Joint stages differentiate through all 75 tree rotations. The four sinusoidal penalties use the incoming amplitude and a row sensitivity estimate. Search evaluations use float32 arrays and all reported checkpoint errors use the full float64 target.
* [reduce.py](reduce.py) trims active rows, projects each group's copy matrices, compresses C by eigendecomposition, and alternates weight solves with grid moves. A change d in one packed projector adds dzᵀ + zdᵀ to F, with z = wᵀX + ‖w‖²d/2. [fit.py](fit.py) checks this update sequentially and retains cross terms from earlier accepted moves. [finish.py](finish.py) optimizes offsets and scales within the actual two-body error ball. [gauge.py](gauge.py) rotates the augmented copies orthogonally to reduce the LCU norm.
* The compact 65 × 60 trials have 3,976 addresses and need 12 selection bits. After QAT, weight optimization and integer search, the final two-body errors were [0.198073 Ha at 6 bits](runs/q6.json), [0.093004 Ha at 7 bits](runs/q7.json) and [0.049416 Ha at 8 bits](runs/q8.json). The copy counts were 22, 22 and 24. The 8-bit continuous warm-up briefly reached 0.019778 Ha. Its discretized tensor failed. The [5,010-row pruning trial](runs/r29.json) also failed. These are finite searches. They do not prove a precision or shape impossible.
* [route.py](route.py) removes redundant half turns by propagating signs to the parent. It carries a preceding word only at zero incoming amplitude. An integral maximum flow assigns every nonzero-weight orbital to a unique accessible slot in a rectangular lookup. Entire groups move with their offsets. Individual orbitals move with their weights within the group. Inactive rows share slots with no physical effect. The saved U is decoded from the completed table.
* [paired.py](paired.py) builds a basis of indicators on six low bits and splits selected indicators on a seventh bit. Two disjoint high selectors a and b have ab = 0. For two desired low functions f and g, `(a XOR g) AND (b XOR f) XOR (f AND g) = af XOR bg`. The first product costs one CCX. The second depends only on the low slot, so a single accumulated correction per output uses CX and X. The prefix ladder and basis are erased with HMR and outcome-conditioned CZ. In the 27-copy run the 60 × 92 layout costs 630 paired products, 58 high products, 85 basis products and 12 steering products per circuit.
* [race.py](race.py) screens all 14 public batch widths. It measures front-packed and Gray-order transitions, factors GF(2) lane differences and checks residual splits over λ = 1, 2, 4, 8, 16. The screening cost for SelectCopy omits phase repair and relaxes slice ranks. The paired estimate omits steering and assumes an assignment exists. See [the per-circuit data](race27.json). [selectcopy.py](selectcopy.py) implements the alternative with clean ancillas, direct base writes, GF(2) fanout and bilinear measurement-phase repair. [compete.py](compete.py) emits representative first circuits. Only the complete families in the table have official scores.
* [audit.py](audit.py) reads the actual KMB gates and evaluates bitsets for all 16,384 selection states, including the unused tail. Word inputs are independent formal variables. Every HMR has a separate phase coefficient, and all must vanish. It also checks selection restoration, clean workspace, output XOR, gate vocabulary and Toffoli count. [Tests](test_hybrid.py) include a negative phase control.

### Direct circuit comparisons

On the winning tensor, [paired two- and four-word circuits](other-widths26.json) used 40,812 and 39,710 ANGLES Toffolis. Three words gave 38,100. These counts come from emitting all circuits and checking the resulting gates. [Detailed sweep](race26.json) · [First-circuit alternatives](compiled-race26.json).

[qualify.py](qualify.py) regenerated all 50 KMB files of the two refits byte for byte. It compiled and symbolically checked each competing three-word SelectCopy circuit on the same orbitals in front-packed Gray order. [For 27 copies](comparison27.json) SelectCopy-4 used 78,000 ANGLES Toffolis across both passes versus 39,250 with paired lookup. [For 26 copies](comparison26.json) the counts were 76,000 and 38,100. The competing circuits were audited locally and have no separate official score. See [the circuit replay log](runs/full-qualification.log) and [all eleven passing WSL tests](runs/wsl-tests.log).

The 26-copy refit begins at the unscaled 27-copy checkpoint. It estimates the residual from removing each projector using the reciprocal diagonal of the inverse regularized projector Gram matrix. This retained 5,245 two-body rows. Its 58 × 92 placement uses 609 paired products, 56 high products, 85 basis products and 12 steering products per circuit. Fewer copies also increased the normalization cost, so rank by itself does not predict the final score.

## Reproduction

Run inside this directory in the same project checkout. The training scripts use native Windows Python 3.13 with NumPy 2.4.4 and SciPy 1.18.1. [replay.ps1](replay.ps1) sets OMP, OpenBLAS and MKL threads to four. It uses WSL2 for kickmix and Google's verifier. Use fresh prefixes for repeat runs. The saved packed grids are the deterministic circuit inputs. Floating-point retraining can vary with BLAS and convergence.

```powershell
wsl.exe --exec sha256sum --quiet -c INPUTS.sha256
wsl.exe --exec sha256sum --quiet -c SHA256SUMS
./replay.ps1 test
./replay.ps1 score 26 scoreRun
./replay.ps1 rebuild 26 buildRun
./replay.ps1 numerical 26 trainRun
./replay.ps1 probes 27 probeRun
python -B race.py tuned26.npz replay-race.json
wsl.exe --exec bash run.sh compete.py tuned26.npz replay-competitors.json
wsl.exe --exec bash run.sh qualify.py
wsl.exe --exec bash run.sh widths.py
python -B deliver.py paired8 paired27 paired26
```

The score and rebuild modes accept 8, 27 or 26 as the second argument. Numerical mode 26 also retrains the 27-copy starting point. The final Jacobi solver ignores numerically zero crossings before normalizing the rotation. An earlier 26-copy run failed its internal Gram-preservation assertion and was discarded before compilation. Saved grids allow exact circuit replay independently of that numerical safeguard. The last command consolidates the three original certified runs and refreshes the artifact manifest. For exactly the same circuit statistics and archive bytes, use the rebuild mode.

The score command extracts the ZIP. The stock CLI requires a directory as its single input. The following direct WSL command verifies the same delivered bytes with the default seed, salt and shot count.

```bash
set -eu
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" XDG_CACHE_HOME="$PWD"
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers"
mkdir replay-archive
"$ROOT/.venv/bin/python" -m zipfile -e official_grand_hybrid_dfthcsos.zip replay-archive
(cd replay-archive && sha256sum -c ../submission.sha256)
"$ROOT/.venv/bin/python" "$ROOT/data/official/verifiers/dfthcsos/verify.py" replay-archive/dfthcsos
```

The official verifier SHA-256 is `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. The original 128,128,348-byte FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The CLI reads that file independently of the training cache.

## License and dependencies

New source and generated submissions are released under [Apache-2.0](LICENSE). The previous Apache-2.0 team's two archives and its read-only one-body coordinate routine supply starting data and numerical alignment. The ten-bit grid, Moonshot FeMoCo caches, prior implementations, official verifier, kickmix and packaged system data remain in their original locations under their original terms. No third-party solver, leaderboard submission or external download is included in the submission ZIP.
