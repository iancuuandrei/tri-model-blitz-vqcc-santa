# FeMoCo V8 on Colab

## Launch

1. Open FeMoCo_V8_Colab_A100.ipynb from My Drive / vqcc_chem_colab_v8 with Google Colaboratory.
2. Select Runtime → Change runtime type → A100 or H100 GPU. Choose the mode in the first cell.
3. Run all and approve the Google Drive mount. After a disconnect, repeat with the same mode. Only run one session per mode.

The notebook checks the archive SHA-256, creates a fresh directory under /content/work, builds all 16 shared libraries and runs the CPU tests with CUDA hidden. The GPU preflight compiles and loads the kernels using the detected compute capability. A failed preflight stops the job before training. Use the standard Colab PyTorch environment with Python 3.11+, NumPy 2+, SciPy and g++ with C++20. The GPU allocation is controlled by Colab. No runtime is started by sharing these files.

## Modes

- `11_127_37_500k` continues the #96 k137 state (11.05547 mHa after correction) to 250k, 375k and 500k. Each depth has independent SHL1280 and SHL2560 locks from the same weights. The #96 historical SHL winner used the separate k137reset branch. This run uses k137 as requested.
- `multiseed_11_127_37` uses Cholesky and PSD initialization, 7,600 positive warm-up steps and 250k signed steps for seeds 42, 101, 2026 and 777, then SHL1280. Nonbaseline seeds vary the initial cluster and vectors. All four use the #83 refined tree.
- `r9_r10_revival` uses the #90 phase-5 states for 10/127/43 and 9/127/48. The 9/127/45 branch uses #90 rank reduction from 48. Continuous cone steps use q² weights, initialized with a 1e-10 floor, β=1e-5 and γ=0. The step labels include prior signed iterations of 62k or 55.5k. Each branch runs to 250k and 350k with SHL1280 at both depths. Locks use the signed #96 solver. Smaller tables use the full 4+7 compiler with zero sign gauge and their actual address counts. The R11 disjoint compiler is specific to 1,473 addresses.

SHL1280 uses the original 984+160 waves. SHL2560 uses 1,968+160 with 300, 530, 568 and 570 waves through 332, 1,072, 3,462 and 11,182 locks. The remaining 160 waves cover 25,008 and the full grid. Both keep every milestone exact. Signed training uses β=1e-5 and γ=0.

For R11 each passing base enters a two-seed sweep (966, 2026). It includes the original rank-22 B2close layout and requested rank-20 variant with three L12 pairs, four L12 pairs with rank 20 or 18, and B14 d80 with rank 20 or 18. B2close attempts joint and fixed-assignment rescue. Passing candidates get fixed-word normalization and symbolic compilation. D-CHEM-0032 uses #96's council96 port with preserved anchors, terminal functional T and deferred 3/4/5 schedules. The historical 281, 270 and 237 CCX targets depend on the table. No constant is substituted for a replayed count.

## Recovery and evidence

Outputs appear under `MyDrive/vqcc_chem_colab_v8/runs/<mode>/`. The Drive journal contains incremental ZIP files named by sequence and SHA-256. Keep the entire sequence. Each fresh extraction restores verified transactions and skips finished stages. A partial write has no committed filename. The runner polls every 15 seconds and publishes available solver snapshots every 600 seconds and at major stage boundaries. Continuous states are saved every 10k iterations and at endpoints. Locks save every 80 waves and at exact milestones. Interrupted CPU stages can restart from their last committed boundary. Restarts and continuous depth boundaries reset L-BFGS history. Exact trajectory identity across machines or restarts is not guaranteed. A hard disconnect can lose work since the last Drive commit.

RESULTS.md lists measurements. best_submission.npz and best_proof.json appear only after a passing angle-word readback and both symbolic replays. VERIFIED means local checks passed. The two decoders test both directions for every live address, 90 mutations, no Z_POW and at most 128 loader qubits. The directed counts are 44,190 for R11, 40,380 for R10 and 36,570 for R9. Total algorithm Q is distinct from loader width. PROJECTED uses the official preparation model, actual replayed CCX counts and measured λ_eff. CERTIFIED requires a separate official evaluation. The NPZ is a factorization, not a complete competition circuit submission. This notebook performs no certification or submission.

A separate Windows CPU replay on the original winning #96 table reproduced 3,675 CCX/pass, 44,190 checks, 90/90 mutations and 262.081105M PROJECTED. No winner, cached integrals, generated circuit, binary library or account data is bundled. Linux compilation was only partially verified locally under the WSL memory ceiling. The full Colab run, throughput and score improvements are unmeasured.

## Source and CLI

The solver and modifications are Apache-2.0. See LICENSE and the retained notices. Unmodified competition data, shifts and scoring modules are separate official inputs under dfthcsos. Their hashes and the exact cold-state hashes are in inputs.json.

Run `bash build_linux_so.sh` in a fresh extraction, then `python -B colab_run_v8.py --mode 11_127_37_500k --drive /content/drive/MyDrive/vqcc_chem_colab_v8`. Add `--plan` to print the schedule without device access. COLAB_MAX_VRAM_MIB defaults to a 40,000 MiB PyTorch allocator ceiling, further limited to 95% of device memory. COLAB_MAX_RSS_MIB defaults to a 32,000 MiB soft warning per process. These settings do not reserve memory or limit external allocations.
