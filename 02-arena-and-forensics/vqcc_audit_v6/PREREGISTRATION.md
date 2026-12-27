# Pre-registration of official DQI salts (written before any auditor run)

Written 2026-12-26 04:20 local time, before the auditor ran any official verifier on the
310.896B circuit (`dqi_neon_elliptic_sub300b/v1_certified_310.896b/dqi_wave3_v1_q889.kmb`,
expected SHA-256 `2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba`).

## What was already on disk

- One official receipt by the builder, default salt `""`: PASS, 0/0 errors, 310,895,830,024.78.
- Three Rust kickmix-engine 0.6.0 prescreens by the builder (not official): `""` 0/0,
  `fusion-proof-A` 0/0, `fusion-proof-B` **2 value errors** (313,539,016,798.26).

## Salts chosen (fixed now, all results reported whatever they show)

1. Primary 3-salt official certificate = `""`, `fusion-proof-A`, `fusion-proof-B`.
   These are the builder's own 3-salt protocol names. They were used for the earlier 312.34B
   certification in the same folder and for this circuit's Rust prescreen. Running the official
   verifier on exactly these salts completes the builder's protocol like for like. It also tests
   whether the prescreen's 2 value errors on `fusion-proof-B` reproduce in Google's verifier.
   Choosing other names after seeing the prescreen would be cherry-picking.
   The auditor reruns the default salt too, so all three receipts come from one auditor session.
2. Supplementary robustness draws (fresh, never run by anyone): `vqcc-audit-v6-A`, `vqcc-audit-v6-B`.

## Fixed run conditions

- Unmodified `verifiers/dqi/verify_submission_dqi.py` (SHA-256 f14274bc...4e65) and
  `kickmix/kickmix.so` (SHA-256 c66b3216...005e) from `04-google-quantum-vqcc/data/official`.
- `--max-workers 2` (the verifier's name for the brief's `--threads 2`), all other options default
  (102,400 shots per salt, batch 256, log2-delta -128).
- WSL memory capped at 3.5 GiB with `systemd-run --user --scope -p MemoryMax=3584M -p MemorySwapMax=0`.
- No Kaggle upload.

## Amendment 04:27 (before any successful auditor run)

The first default-salt run under the 3.5 GiB cgroup cap was OOM-killed after 266 s
(kernel: `Memory cgroup out of memory: Killed process (python) anon-rss:3661900kB`; evidence in
`receipts/dqi_310896/oom_attempt_3p5gib/`). The kill came after 266 s, longer than the builder's
complete 242 s run. The inferred cause is the parent's final `circuit.reaction_depth()` call on the
67M-operation circuit, made after the worker pool has exited. A memory trace on the next run tests
that inference. Worker count would not change that step. The 3.5 GiB cap looks infeasible for this
circuit with the unmodified verifier, so it is raised to 6 GiB and the cgroup peak is recorded per
run. Salts and all other conditions are unchanged.

## Confirmation 04:49

The 6 GiB default-salt run completed (PASS, 0/0, 310,895,830,024.7844, the same value as the builder's
receipt). Its memory trace (`official_default.json.memtrace`) shows the two workers exiting at about
1,027 s (7 → 5 processes). The parent then climbs from 1.7 GB to a 4.599 GiB cgroup peak at
1,125-1,157 s, during the verifier's closing `operation_statistics()` / `reaction_depth()` calls.
That confirms the OOM cause: the unmodified verifier needs about 4.6 GiB for this 599 MB circuit
whatever the worker count, so a 3.5 GiB cap cannot pass.
