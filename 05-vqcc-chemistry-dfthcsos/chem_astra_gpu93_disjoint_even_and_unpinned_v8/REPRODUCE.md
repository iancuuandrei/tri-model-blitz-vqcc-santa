# Reproducing Astra 93

The experiment uses native Windows PowerShell, Python 3.13.7, NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.11.0+cu128 and an RTX 5050 Laptop GPU. The archived reports are tied to the exact words, W, offsets, tree, shifts, input hashes and gate traces. Results vary across solver and driver versions.

## Verify the evidence in place

Start native PowerShell in this directory. The following commands do not update the stored evidence. The first script selects the local GPU virtual environment and disables CUDA by default.

~~~powershell
. .\env93.ps1
& $py -B checksums92.py
& $py -B quality93.py
& $py -u -B check_best93.py
~~~

The last command checks the official source and input hashes, reparses the original FCIDUMP, evaluates the [selected archive](hybrids/multi37/single/refit/bridge/table.npz) with the unmodified angle-word evaluator, decodes all 15 compressed gate lists, checks both directions and rejects six faults per loader. It must reproduce [independent_best.json](independent_best.json) and the [15-loader receipt](hybrids/multi37/single/refit/bridge/full/proof.json). The expected pass count is 3,923. The projected score is 271,521,356.5395857. The conditional record export was omitted because this exceeds the #89 score.

## Inputs and provenance

All external inputs were read-only. Relative paths below start at the experiment directory.

- The official package is under ../../data/official/verifiers/dfthcsos/. The raw FeMoCo76o113e FCIDUMP has SHA-256 e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd. Fixed shifts have SHA-256 7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87. [readback.py](readback.py) pins the original math and reference modules. [receipt92.py](receipt92.py) also checks the preparation model hash.
- The GPU reads ../chem_v4_council/council_01/chair/femoco_ref_cache.npz. The [control audit](raw_controls.json) pins its SHA-256 along with the reference inputs. The separate local fci_cache holds arrays from an original FCIDUMP parse. The raw readers bypass it.
- #78 supplies ../chem_astra_v6apex_rtx5050_allgreen/submission_base_11_127_37.npz and submission_base_11_127_42.npz. Continuous states are runs/D/continuous/gap_corrected for 37 and runs/A/continuous/gap_corrected for 42 under that same sibling. Each state manifest and array is checked. These are warm continuations of cold-reference solutions.
- #92 supplies the licensed solver, DLLs and exact adjacent seeds from ../chem_astra_gpu92_v8omega_pilot/. The original pilot tables are used as controls. The disjoint code inverts the pilot permutation to recover the guide-coordinate curvature and reads the matching #78 factors. The extra C++ kernels are [quad93.cpp](quad93.cpp) and [coset93.cpp](coset93.cpp).
- Symbolic m20 and m22 compilation adapts the #89 follower and column utilities to return operation lists. The supplied #89 numerical tables do not enter the optimizer. The #89 summary and the three verification JSON files were checked in ../chem_astra89_certify_v7apex_267m_allgreen/verify_logs/. That certification belongs to the incumbent.
- Code is under [Apache-2.0](LICENSE). See [NOTICE](NOTICE), notices/ and the retained source85 notices for upstream credit. The verifier and molecular inputs remain external.

## Rebuild or rerun

Use a fresh source-only copy at the same directory depth on a machine with the referenced sibling inputs. Keep the archived run intact. Include root Python, C++, PowerShell and DLL files, REPRODUCE.md, LICENSE, NOTICE and notices. No existing prep, runs, hybrids, fci_cache or results directories are needed. The replay script checks for prior experiment output before launching.

The original run reused the #92 DLLs for bank_solver82_v2, omega_perm85, local92, swaps92, hybrid77 and planes. It compiled the new kernels and the #89 planes source locally. In the clean copy, the following commands reproduce those compile steps using MinGW g++.

~~~powershell
. .\env93.ps1
g++ -std=c++17 -O3 -march=x86-64-v3 -shared -static -o quad93.dll quad93.cpp
g++ -std=c++17 -O3 -march=x86-64-v3 -shared -static -o coset93.dll coset93.cpp
g++ -std=c++20 -O2 -march=x86-64-v3 -fno-tree-vectorize -mstackrealign -shared -static -o planes89.dll planes89.cpp
& $py -u -B replay93.py
~~~

The system Python must have jsonschema installed. The replay runs all CPU and GPU jobs serially. During the measured run, some independent single-threaded CPU jobs overlapped while the GPU jobs were strictly serial. The script replays the numerical schedule and assertions. A full retraining from a clean directory was not repeated for this release. Process IDs, timestamps, logs, manifests and floating-point optimizer paths can vary. The archived trials were independently re-evaluated in [raw_replays.json](raw_replays.json).

The first disjoint preparation attempt stopped on a reduction-axis error before a seed was saved. The first fresh-offset attempt stopped before fitting because the density start was absent. The corrections are in [prep93.py](prep93.py) and [recover93.py](recover93.py). The corrected schedule alone is in [replay93.py](replay93.py). One early SciPy warning notes that the one-thread setting is passed directly to HiGHS.

## Experiment map

1. [controls93.py](controls93.py) checks the source tables. [audit_inputs93.py](audit_inputs93.py) compares 18 controls and reorder checks with fresh raw input. The disjoint schedule preserves the order of every pair of Givens splits with a shared coordinate. No operation crosses the boundary between the 76 one-body addresses and two-body rows, or between two ρ groups.
2. [prep93.py](prep93.py) solves a weighted matching over commuting splits. Joint row swaps price all locked pairs under the same permutation. [coset93.py](coset93.py) improves the m16 initialization using the best ten relaxed common syndromes plus the incumbent, then shortlists up to 56 word choices per row and eliminates the fourth parity-check row. Both row order and code search are heuristic.
3. [train93.py](train93.py) uses a separate root for each locked pair. The first wave uses a 91% guide prior, and the improved initialization uses 94%. CPU fits alternate common-XOR proposals and joint weight and offset updates. A disjoint four-lock fit starts only after raw acceptance of two locks. Neither shape passed the next gate. No seven-lock fit was run.
4. [train92.py](train92.py) at zero prior and [matched93.py](matched93.py) leave 60 free prefix columns. [all65.py](all65.py) also releases the five B12 columns and hardens the shared root progressively. The 12-wave controls preserve 746 accepted GPU steps and the #92 CPU recovery budgets. The 110-wave arm uses 2,902 steps. The fresh-offset diagnostics recompute the density after W changes. The larger intervention changes the timing of the root projection and discrete proposals.
5. [hybrid93.py](hybrid93.py) prices odd transitions while holding previous XORs exact. [triple93.py](triple93.py) changes only the free prefix order. [bridge93.py](bridge93.py) interpolates two W and offset fits on a common two-body grid, retracts the gap and polishes the one-body rows. The best accepted interpolation fraction was 0.40. [onebody93.py](onebody93.py) tests root changes under an exact reassignment check.
6. [audit93.py](audit93.py) validates every table and all 150 passing loaders. [allraw93.py](allraw93.py) checks every trial from one fresh CPU-only FCIDUMP parse. [publish93.py](publish93.py) emits the comparison, ledger and discovery record. [schema93.py](schema93.py) validates all 19 required fields in the council contract. [quality93.py](quality93.py) cross-checks the final ledger and report.

## Resource envelope

The native thread variables OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS are 1. Chemistry readers require CUDA_VISIBLE_DEVICES=-1 and check that Torch is absent. The hard Python working-set maximum is 1,040 MiB. The GPU runner takes a local mutex, requires an idle device, caps the Torch allocator at 1,460 MiB and checks at each stage. The [GPU job ledger](gpu_jobs.csv) records actual maxima and the [exit sample](gpu_final.csv) records the release. GPU optimization losses are internal diagnostics. Only the original CPU angle-word evaluator supplies the final chemistry columns.

