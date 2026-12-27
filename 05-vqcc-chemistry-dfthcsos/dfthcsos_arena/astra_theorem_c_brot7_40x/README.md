# Real FeMoCo76o113e DFTHC-SOS

**Best local PASS · 1.751732×** against the Google sample, with a score of **1,915,589,098.028098**. The requested 20×–41× target was missed. The lowest score came from eight-bit words with k2 = 4. Seven-bit words required more orbital rows to meet the same two-body tolerance. The ratio measures the quantum cost model. It does not describe the runtime of the classical verifier.

## Verified artifacts

* [Best submission](submission/) · [Raw verifier JSON](submission.raw.json) · [Receipt with speedup](official_verify_receipt.json) · [ZIP](official_dfthcsos.zip) · [File checksums](submission.sha256)
* [Best seven-bit submission](lean7/) · [Raw verifier JSON](lean7.raw.json) · [Receipt with speedup](lean7_verify_receipt.json) · [ZIP](lean7_dfthcsos.zip) · [File checksums](lean7.sha256)
* [Seven-bit control](control7/) · [Raw verifier JSON](control7.raw.json) · [Receipt with speedup](control7_verify_receipt.json) · [ZIP](control7_dfthcsos.zip) · [Separate symbolic audit](control7.audit.json)
* [Methods and shape experiments](METHODS.md) · [Projection experiments](probe.json) · [Compact fits](compact.json) · [Input hashes](INPUTS.sha256)

| Run | R × B × C | brot | J | Max circuit Q | Total Q | Total T | Score | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Best | 65 × 132 × 31 | 8 | 7 | 128 | 456 | 87,349 | 1,915,589,098 | 1.751732× |
| Seven-bit adaptive | 65 × 159 × 31 | 7 | 4 | 123 | 428 | 115,598 | 2,475,599,968 | 1.355469× |
| Control | 65 × 180 × 31 | 7 | 4 | 124 | 428 | 146,274 | 3,230,668,713 | 1.038670× |

| Run | error_1 (Ha) | error_2 (Ha) | Lambda (Ha) | E_gap (Ha) | ANGLES T | Shots |
|---|---:|---:|---:|---:|---:|---:|
| Best | 0.0119035664 | 0.0199284066 | 296.601001 | 3.925000 | 64,812 | 553,984 |
| Seven-bit adaptive | 0.0188772908 | 0.0199700000 | 313.432369 | 4.019692 | 91,238 | 666,304 |
| Control | 0.0192509744 | 0.0199325329 | 324.526369 | 4.129094 | 117,800 | 753,664 |

All certified runs use k2 = 4 and zero Z_POW. The best grid uses 5,558 active addresses out of 8,656. At fixed shape, normalization, batch width and qubit count, even removing all ANGLES Toffolis leaves 22,537 Toffolis and a score above 494 million. The 20× threshold is about 167.8 million. Reaching it requires a different tensor fit. The four proposed compact fits all missed the 0.020 Ha bound even before rounding. These runs leave open whether better compact fits exist.

The best canonical submission SHA-256 is `c8ae40aaf5b63a7a72eabb3ff6041f6f5855dedca339f2ce2e8c6830a82d14fa`. Its ZIP SHA-256 is `e23df7d07cb83446fd4d5a7fbe0729d5b359f596c8ee05df1cecc68cd61b872b`. [SHA256SUMS](SHA256SUMS) covers the archives and source. [Source and saved grids](source_and_grids.zip) can be extracted in the project's dfthcsos_arena directory for replay.

Each raw JSON file is the CLI output. [receipt.py](receipt.py) independently checks the score arithmetic, counters, shot count, angle width, physical bounds and file hashes. It adds k2, Q_tot, T_tot, Z_POW, shape and speedup in a separate JSON file. The denominator for the speedup calculation is the candidate score. The numerator is Google's local sample score 3,355,599,588.3155375. A PASS requires the original simulation and coefficient reconstruction. The numerical probes do not count as official passes.

## Replay from the saved tensors

Run these commands in Ubuntu WSL2. The script selects the requested project interpreter and prepends the packaged kickmix and verifier paths. Fresh build destinations prevent stale batches from entering a family.

```bash
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/astra_theorem_c_brot7_40x
sha256sum -c INPUTS.sha256
sha256sum -c SHA256SUMS
sha256sum -c submission.sha256
sha256sum -c lean7.sha256
sha256sum -c control7.sha256
bash run.sh test
bash run.sh score submission replay-best.json
bash run.sh compiler7.py lean8.npz replay-best --batch 7 --fold 1
bash run.sh score replay-best replay-best-built.json
bash run.sh score lean7 replay-lean7.json
bash run.sh compiler7.py ready7b.npz replay-lean7 --batch 4 --fold 2
bash run.sh score replay-lean7 replay-lean7-built.json
bash run.sh compiler7.py ready3.npz replay-control --batch 4 --fold 2
bash run.sh score replay-control replay-control-built.json
bash run.sh audit_submission.py control7
```

For a direct CLI call, use the following commands at the same location.

```bash
ROOT=/mnt/d/tri-model-blitz/04-google-quantum-vqcc
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/data/official/kickmix:$ROOT/data/official/verifiers"
"$ROOT/.venv/bin/python" "$ROOT/data/official/verifiers/dfthcsos/verify.py" submission
```

The optional [fast.ps1](fast.ps1) runs the same software on a private transient tmpfs mounted at `.ram` inside this workspace. This avoids most WSL shared-drive stalls. PowerShell 7.4 or newer is needed for binary pipes. The wrapper transfers the unmodified official package and the numerical dependencies from the project, checks the verifier, simulator, inputs and FCIDUMP against a host-side SHA-256 manifest, and runs the CLI with its original default settings. The CLI independently hashes the FCIDUMP and fixed shift. It receives no override for salt, shots or seed. The RAM workspace disappears with the process. The archive returned to Windows includes the certified submission and hashes of its bytes.

```powershell
./fast.ps1 test
./fast.ps1 certify lean8.npz replayBest 7 1
./fast.ps1 certify ready7b.npz replaySeven 4 2
./fast.ps1 audit -Destination replayBest
$env:PYTHONPATH = (Resolve-Path ../../data/official/verifiers).Path
python -B receipt.py --folder replayBest --label replayBest
```

The pinned [official verifier](../../data/official/verifiers/dfthcsos/verify.py) SHA-256 is `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`. The packaged 128,128,348-byte FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`. The control was scored as submission and the best run as lean8. The delivery names are control7 and submission respectively. The raw verifier outputs and all submitted bytes were retained and rechecked after renaming. The original host-side manifests are in [runs/verification](runs/verification/). The [control staging manifest](mirror-certify.sha256) and [best staging manifest](mirror-qualify-lean8.sha256) reflect source snapshots at launch. The best run used the separately hashed [input grid](lean8.npz.sha256) after staging the runtime.

## Numerical reproduction

[train.ps1](train.ps1) records the actual optimizer settings and stage order. These experiments used native Windows Python 3.13, NumPy 2.4.4 and SciPy 1.18.1 with OMP_NUM_THREADS = 4 and one or four OpenBLAS threads. The WSL project environment had NumPy 2.5.5 and SciPy 1.18.1. GPU frameworks were absent from the specified environment. Floating-point trajectories can vary with BLAS, so saved angle grids provide the reproducible circuit inputs. Rerunning the numerical probes regenerates their experiment logs.

```powershell
./train.ps1 probes
./train.ps1 seven
./train.ps1 lean7
./train.ps1 lean8
```

The adaptive seven-bit grid has 8,891 active addresses among 10,411. Its second error has just 0.030 mHa of headroom. The canonical submission SHA-256 is `0ebd8f27b28c1120092e2f526997a6fc445a3e0d07fb7dc89122d9e5729f590f`. The control's corresponding hash is `1e96411e743ad46545c77a0f8bd7981fdb5d4d7e646bde70f7d321155c77abe2`. Preserve the exact weights and grids for verification.

The weight-training seed is the existing [ten-bit fitted grid](../island_astra_v2_sparseframe/refined.npz). Its source hash is pinned in INPUTS.sha256. [audit_data.py](audit_data.py) inspects both pairs of real FeMoCo caches and the official sample. [compact.py](compact.py) generates the separate quartimax initialization and trains the four requested compact shapes. [lift.py](lift.py) and [adaptive.py](adaptive.py) construct precision mixtures. [refit.py](refit.py), [grid.py](grid.py), [polish.py](polish.py) and [align.py](align.py) optimize the actual decoded representation. Tests are in [tests](tests/).

The code written here is distributed under [Apache-2.0](LICENSE). The input data and upstream software retain their original terms. No external submission was made.
