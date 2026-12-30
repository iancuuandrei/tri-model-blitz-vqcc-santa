# Execution environment

All experiment outputs are local to this directory. The native Windows runner uses the Apache-2.0 code and notices retained here. The GPU driver and PyTorch's bundled NVRTC compile the chart kernels. The working-set limiter runs before Torch or the verifier is imported.

The run uses two native Python installations. The GPU environment runs the numerical work and both symbolic replayers. The system interpreter has jsonschema for Draft 2020-12 validation. The version and source pins are in each run's events log and inputs94.json.

PowerShell sets OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS to one. TEMP, TMP, TMPDIR, TORCH_HOME and cache paths belong here. The trainer sets one Torch CPU thread, uses the RTX 5050 exclusively, rejects an occupied device, disables TF32 and limits Torch reservations to 1,460 MiB. Its guard checks device usage at 2,048 MiB. The process working-set limit is 1,040 MiB. Check the sample and allocator peaks separately. The former are periodic measurements of device memory, while the latter come from the Torch allocator. Final memory comes from nvidia-smi after trainer exit.

Every reported chemistry number comes from a CPU-only verifier process with CUDA_VISIBLE_DEVICES=-1, one math thread and no Torch import. Reference hashes are checked against the installed Google package. Cache formation parses the raw molecular file once in fcicache90.py. raw93.py performs fresh checks using the original FCIDUMP and fixed shifts. The training objective, stiffness model, synthetic data and copy optimizer are never used as chemistry receipts.

