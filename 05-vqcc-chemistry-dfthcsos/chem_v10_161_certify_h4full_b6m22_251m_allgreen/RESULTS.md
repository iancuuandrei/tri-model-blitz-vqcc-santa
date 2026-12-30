<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo 161 · 11/127/35 · H4full B8L15 B6m22

**CERTIFIED locally, 3/3 PASS under Ubuntu WSL.** The score was **255,867,012.90521103** at 3,587 CCX per pass, 13,419 walk Toffolis and 405 qubits. Lower scores win. This is 417,240.55696681 (0.163336%) above #148 at 255,449,772.34824422. The candidate saved 9 CCX per pass. At #148's λ_eff the lower circuit cost saves 342,196.61 points. At the new circuit cost the increase in λ_eff adds 759,437.17 points. The measured λ_eff requires at most 3576 CCX per pass to beat #148. At the measured circuit cost, λ_eff must be below 47.0035158088.

| Salt | Status | Verified shots | Peak KiB | Score |
|---|---|---:|---:|---:|
| (empty) | PASS | 94,272 | 943,808 | 255,867,012.90521103 |
| v10_161_salt1 | PASS | 94,272 | 942,000 | 255,867,012.90521103 |
| v10_161_salt2 | PASS | 94,272 | 942,864 | 255,867,012.90521103 |

The three serial invocations used the unmodified Google verifier, three distinct derived seeds, 64 shots per address covering both directions and 282,816 verified shots in total. No errors were reported. The hashes of the release and official files matched before and after the runs. The separate Windows official run passed at 255,867,012.90521103 for 94,272 shots. No upload was made.

## Fixed-word replay

| Raw FCIDUMP | e1 (mHa) | e2 (mHa) | E_gap (Ha) | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|
| Original | 19.972882952704 | 19.998833013674 | 3.914904000001 | 285.179732534416 | 47.091146491748 |
| Selected | 19.994510708181 | 19.994959656453 | 3.921380067080 | 284.584868700910 | 47.080289308822 |

Both raw evaluations passed with gap in domain. The coupled CPU optimization varied W and H2_I. Allowing a slightly larger gap gave both residuals room to pass the stricter 19.995 mHa polish cutoff. Only those two NPY entries changed. All angle words and tree edges are byte-identical. The original, selected and three WSL receipts are in verify_logs.

## Compiled transitions

#159 classified all batches as car5_random. The five parity columns match across batches and are constant within each 16-address bank. The actual input has six followers at B3, B4, B8, B10, B12 and B14, plus one soft leader at B6. B7, B9, B11 and B13 are dense. The 3,495 target was missed by 92 CCX. The counts are achieved costs for these circuits. No optimality claim is made.

| Loader | M16 rank | L | Engine | CCX | Width | Mutations rejected by single-loader test |
|---|---:|---:|---|---:|---:|---:|
| B0 | 30 | 15 | cache89_153 | 278 | 128 | 11 |
| B1 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B2 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B3 | 20 | 15 | priority66_153 | 225 | 128 | 11 |
| B4 | 20 | 15 | priority66_153 | 225 | 128 | 11 |
| B5 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B6 | 22 | 15 | priority66_153 | 238 | 128 | 11 |
| B7 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B8 | 16 | 15 | engine47_v10 | 203 | 128 | 11 |
| B9 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B10 | 16 | 12 | priority66_153 | 176 | 128 | 11 |
| B11 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B12 | 16 | 12 | priority66_153 | 176 | 128 | 11 |
| B13 | 30 | 15 | cache89_153 | 270 | 128 | 11 |
| B14 | 16 | 12 | priority66_153 | 176 | 128 | 11 |

All 15 batches underwent the #159 deep search. The selected schedules and their source receipts are listed in src/pins.json. The family check used four sets of 16 shots per address per direction, with zero word, selection, scratch or phase failures and zero Z_POW or conditional CCZ gates. The independent ZIP audit verified all 44,190 directed address transitions and rejected 315 symbolic mutations and 30 additional last-address faults. The native Kickmix tests separately rejected 30 injected faults.

## Reproduction and limits

The isolated build matched all 19 release members and the entire ZIP byte for byte. It also reproduced the source archive. See src/REPRODUCE.md for the fixed-schedule build and the WSL invocation.

Windows peak RSS was 218,005,504 bytes. An initial import-only probe detected a dependency resetting the working-set ceiling to 247,996,416 bytes and stopped at 90,034,176 bytes RSS before any compilation. A local alias then enforced a requested 218,000,000-byte limit (217,997,312 after page rounding). The compiler and verifier workers checked the hard maximum after imports. WSL peak process RSS was 943,808 KiB (921.687500 MiB) via GNU time -v under a 912 MiB systemd limit.

| Artifact | SHA-256 |
|---|---|
| release/best.zip | 2e7e59784e08ea80a16f5c09d39e809049764ab39bf80c9a97b1283620ff5d38 |
| source.zip | c94d495f41a3819b1edd296e5f0ab967e52b502744bce23ee25d6485658593e7 |
| Original NPZ | 7ed4a21bdcaa1976937024ef8ad79ec2fc2be3ec19b7ad1809634592cdee0d97 |
| Selected NPZ | dcfa45a87a79ca0185a8310ead8ab13131b24bfa879b6fb61cf1f45c01d035a5 |
| Official submission digest | c6c9733da6bf8deecf88255e97f916344713792db2ae56baa9c270425bf88f5a |
| Official verify.py | 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d |
| Official FCIDUMP | e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd |
| Hybrid compiler | 0a6b1e19b4f635eeb1c339126e0a281cc9207d813db394666867e48e48df4fc6 |
