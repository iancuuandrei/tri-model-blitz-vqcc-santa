# VQCC prize-eligibility audit v6 (2026-12-26)

Independent clean-room audit of the seven current VQCC champions against Google's prize rules and
the organizer clarification in discussion/768065. Champion folders and official verifiers were read
only. Every rebuild ran in a fresh directory, from the champion's source archive or, where none
exists, from a copy of its current source files. That was WSL ext4 except for the 310.896B lowering
step, which ran in a fresh Windows tree. Every official run used Google's unmodified
verifier and kickmix binary. Nothing was uploaded to Kaggle.

Machine-readable results are in [audit_results.json](audit_results.json). The packager is
[build_and_certify_vqcc_submission.py](build_and_certify_vqcc_submission.py), and its output is
[submission_vqcc_audited.zip](submission_vqcc_audited.zip) with
[its certificate](submission_vqcc_audited.certificate.json).

## Verdict

| Champion | Claimed | Official 3-salt mean (this audit) | Clean rebuild | Prize ledger |
|---|---:|---:|---|---|
| invsqrt Q39 `invsqrt_astra_q35_clean` | 62,965.17 | **62,965.17147** | byte-identical (3/3 artifacts) | **YELLOW** |
| invsqrt Q36 `invsqrt_astra_q36_cleanroom_sub58k` | 73,194.58 | 73,194.58476 | byte-identical (4/4) | **YELLOW** |
| DQI wave2 `dqi_neon_infotheory_adaptive/wave2` | 311.579B | **311,579,358,671.55** (0/0 errors, 3 salts) | byte-identical (raw and final), needs a sibling folder | **YELLOW** |
| DQI 310.896B `dqi_neon_elliptic_sub300b` | 310.896B | **311,776,963,141.71** (2 value errors in 307,200 shots) | byte-identical (5/5 stages), no archive | **RED** (claim not reproduced) |
| chem winner `winner.zip` | 250.866M | 250,866,395.30 | byte-identical (16/16) | **RED** |
| chem strict `strict.zip` | 253.486M | 253,485,517.90 | byte-identical from `source.zip`; **fails** from `strict-source.zip` | **RED** |
| chem neon `chem_neon_qromplan_sub243m/best.zip` | 254.662M | 254,662,225.16 | emission byte-identical; search not replayed | **RED** |

Geometric means of the official 3-salt means, with Google's sample-submission reference costs:

| Configuration | invsqrt | DQI | chem | GM |
|---|---|---|---|---:|
| **Best overall, verified** | Q39 62,965.17 | wave2 311.579B | winner 250.866M | **32.587160** |
| Same, but the 310.896B circuit at its honest 3-salt mean | Q39 | 311.777B | winner | 32.580274 |
| Same, with the 1-salt "310.896B" figure (not supported) | Q39 | 310.896B | winner | 32.611024 |
| **Strict 100% generator-included** | | | | **undefined: no chemistry artifact qualifies** |
| Closest to strict (for information only, still RED on chem) | Q39 | wave2 | strict 253.486M | 32.474536 |

The short version:

1. **310.896B is a one-salt number.** On the builder's own three salts the unmodified verifier finds
   2 value errors on `fusion-proof-B`, and the 3-salt mean is 311.777B, worse than wave2's 311.579B.
   The circuit itself rebuilds from source and its new `xform3_polarized` algebra is exactly correct.
2. **No chemistry champion is prize-clean under the strict reading.** All three load the
   `angle_words` table and Givens tree of an external public factorization. The match is byte for
   byte for the winner, and for every live word of strict and neon, which edit only about 1,345 dead
   words. No archive contains the training code that produced the table. `guarded.npz` only nudges `W`/`H2_I` by at
   most 4.2e-7. The winner additionally depends on `spaces.json`, distilled from public
   netlist-derived text plans that are not in the archive.
3. **invsqrt and DQI wave2 circuits are generated from Apache-2.0 source and rebuild exactly**, but
   inherit small upstream tables and witnesses whose search code this audit could not find in the
   archives. They meet the organizers' rule as reported, once wave2's missing sibling dependency is
   packaged. They are YELLOW under the brief's stricter "optimizer for every saved table" reading.

## Rules basis

**Primary text not retrieved.** Kaggle renders discussions client-side. A fetch of
discussion/768065 and of the earlier host thread 752010 returned only the page title. The rule
below therefore comes from two secondary records on disk, quoted verbatim:

- acceleratorer-vqcc `kaggle/digests/2026-12-23.md`: "**Reuse** (thread 768065, pinned, Tanuj
  Khattar). Open-source `.kmb` and `.kmx` files may be reused under their licences for the
  leaderboard and medals. Cash prizes need an Apache-2.0 generator that emits every submitted file."
- acceleratorer-vqcc `kaggle/threads/kg-752010.md` (host clarification): "prize eligibility requires
  a circuit generator that produces the exact submitted circuits for all benchmarks."

The official rules (captured copy in the same repository) add: §A5a, the winning Submission "and the
source code used to generate the Submission" are licensed Apache 2.0, with a carve-out for "input
data or pretrained models with an incompatible license"; §B7, the delivered code "must be capable of
generating the winning Submission" and "should include training code, inference code".

The brief asks for a stricter standard: optimization code for every saved parameter or table, and
no precomputed external netlist or search table without its generator. Both readings are applied:

| Code | Criterion |
|---|---|
| L | Apache-2.0 LICENSE text and a NOTICE with upstream attributions in the source archive |
| G | Every submitted file is emitted by the archived generator, and an isolated rebuild reproduces its SHA-256 |
| X | No public KMB/KMX or netlist is a build input, nor any table distilled from one |
| O | Producing code (search, fit or training) for every saved table that shapes the circuit is in the archive (strict reading; rules §B7 "training code") |
| V | Unmodified official verifier, 3 distinct salts, full shot counts |

GREEN means the criterion is met. YELLOW means it is met under the organizers' rule as reported but
fails the strict reading, or a packaging defect exists that can be fixed without changing a
circuit. RED means a failure that repackaging cannot fix.

## Ledger

### invsqrt Q39, 62,965.17 (`invsqrt_astra_q35_clean`) — YELLOW

| | Result |
|---|---|
| L | GREEN. LICENSE (Apache-2.0), NOTICE, NOTICE.upstream and the upstream LICENSES/ set are in the archive. |
| G | GREEN. `build.py --workspace reproduction` from `invsqrt_source_and_evidence.zip` (SHA-256 `2c766267…`) reproduced the V155 parent `b4ba2126…`, the matched control `1505a5dc…` and the champion `acc44a88…` byte for byte in 2,912 s. Every evidence `.kmb`/`.kmx` was deleted from the extraction first. |
| X | GREEN. The generator rejects compiled members in the upstream archive; the upstream V155 tree enters as source only. |
| O | YELLOW. The fitted angle table has its LP and HiGHS fitting scripts. The upstream V155 generator carries small JSON program, configuration and accumulator tables (`cfg_*.json`, `prog/*.json`, `cub_*_acc.json`, `sc8_q*.prog.json`, `m7_prog_*.json`, `angles.json`, `router.json`). This audit did not establish that the search producing each one ships with it. The V155 credits also note one unpublished upstream data file (`m9dev.json`) that Quantum 2026 replaced with its own derivation. |
| V | GREEN. Three builder salts (`""`, `1`, `astra-2026-12-25`), 200,540,928 shots each, mean 62,965.17147. The auditor's fresh default-salt run (packager stage 1) reproduced 62,965.141844933714 exactly: 200,540,928 shots, 4,400 s under load, 0.48 GiB peak. |

### invsqrt Q36, 73,194.58 (`invsqrt_astra_q36_cleanroom_sub58k`) — YELLOW

| | Result |
|---|---|
| L | GREEN. LICENSE, NOTICE and LICENSES/ are present. Seven vendored upstream files lack per-file headers and are covered by the package LICENSE and NOTICE. |
| G | GREEN. `build.py` and `narrow35.py q35b` from `invsqrt_source.zip` (175 KB, zero KMB/KMX) reproduced both KMX texts and both KMBs (Q36 `8eda6bda…`, Q35b `0131e216…`) byte for byte in 54 s. |
| X | GREEN. |
| O | YELLOW. Eight small `vendor/*.json` program and schedule tables are copied from the V155 lineage without their generator. The local tables (`oriented135.json`, `lift.json`, `signs.json`, `cover35.json`) have their scripts (`angles.py`, `tune.py`, `hsearch.py`, `early.py`, `covers.py`); those optional searches were not re-run. |
| V | GREEN. Three builder salts, 601,622,784 shots in total, mean 73,194.58476. It does not beat Q39. |

### DQI wave2, 311.579B (`dqi_neon_infotheory_adaptive/wave2`) — YELLOW

| | Result |
|---|---|
| L | YELLOW. `source.zip` has LICENSE and NOTICE, but it is not self-contained: the generator hard-codes `/mnt/d/.../dqi_neon_clean_q890` and reads its `clean_src_bundle.zip` (SHA-256 `72bc1bab…`) and `kernels/`, neither of which is in the archive or pinned by hash. |
| G | YELLOW. In a private user+mount namespace (own `/tmp`; the hard-coded wave2 and DQI5 paths bound to a fresh extraction of `source.zip` and a fresh copy of the DQI5 bundle and kernels), `build_qv2_neon_wave2_q889.py --build` reproduced the raw emission `c04086c9…` and the final circuit `8f4c8028…` byte for byte in 4,624 s. It is G-yellow because the archive alone cannot do this. |
| X | GREEN. No KMB/KMX input. The only binary in the bundle is a copy of the official kickmix runtime. |
| O | YELLOW. The build reads upstream m4 stored witnesses such as `minorcircuit_22187.json` and embeds small algebraic tables (for example the 11-AND GF(4) outer-product leaf). The generator checks each identity, but the searches that found them are not in the archive. The m4 witness chain starts from the CC BY 4.0 GF(8) table discussed below. |
| V | GREEN. Three builder salts (`""`, `dqi_draw_1`, `dqi_draw_2`), 0/0 errors each, 307,200 shots, mean 311,579,358,671.55. The auditor's own default-salt rerun was **OOM-killed at a 6 GiB cgroup cap** in the verifier's closing phase, after all shots had run (memory trace and kernel log in `receipts/dqi_wave2_fresh/oom_attempt_6gib/`). Rerunning with more memory would have put the shared WSL VM at risk; it had already filled its swap. So the three builder receipts stand unconfirmed by a fresh run. Every builder receipt this audit could re-run (310.896B default salt, invsqrt Q39 default, chem winner ×3) reproduced to all digits. The builder's separate 6-draw kickmix-engine run saw 1 value error in 614,400 shots, so a clean 3-salt draw is partly luck. |

Packaging defects found: absolute `/mnt/d` paths, and `FAST_TMP=/tmp/neon_q890_run` is reused
without any hash check if it exists. A stale copy exists on this machine. The audit rebuild therefore
ran in a private mount namespace with its own `/tmp`.

### DQI 310.896B (`dqi_neon_elliptic_sub300b`, `v1_certified_310.896b`) — RED

| | Result |
|---|---|
| L | YELLOW. Folder-level LICENSE and NOTICE exist, but **no source archive exists for this circuit**, and the NOTICE (written 22:31) predates the wave-3 kernels (23:30 onwards). |
| G | YELLOW. The current folder sources rebuild the certified circuit byte for byte (below), but only through a build order this audit reconstructed. No archive or single documented command exists, and two kernel files were edited after the build. |
| X | GREEN. No KMB/KMX input. The jet macro KMBs are regenerated by `jet_macros.py` and matched the champion's `jet/` byte for byte. |
| O | YELLOW. `gf64_layout.json` is an external 10-AND GF(64) Boolean certificate (Agniv Banerjee, pro_q2_897), verified on all 64 inputs by the adapter, without its search code. `CROSS_GF16_5` and the 11-AND GF(4) leaf are embedded constants whose search is not packaged. The m4 rank-62 witness is inherited as in wave2. |
| V | **RED.** The headline is one salt. See the critical check. |

### chem winner, 250.866M (`chem_astra_break_251m_fullxor/winner.zip`) — RED

| | Result |
|---|---|
| L | GREEN. LICENSE and a NOTICE crediting Flouro, D'Amico, Özer and the other upstream authors. |
| G | GREEN. `bash rebuild.sh solve` from `source.zip` (`0d643e47…`) reproduced all 16 files in 986 s, under NumPy 2.5.5 (the builder used 2.3.5). |
| X | **RED.** `spaces.json` holds, per 4\|7 loader, two canonical GF(2) row spaces and one 77-bit high projection. `spaces.py export()` computes them from Jake D'Amico's text plans of Aaron Flouro's team, which the NOTICE says are netlist-derived. Only the donor SHA-256s are in the archive. The builder labels this external netlist ancestry. |
| O | **RED.** The numerical table is external (see guarded.npz below). |
| V | GREEN. Three builder salts, 234,048 shots; Full-XOR PASS (76,800 random-target shots). The auditor's fresh runs on all three salts reproduced 250,866,395.29969615 (78,016 shots each, 0.88 GiB peak). |

### chem strict, 253.486M (`strict.zip`) — RED

| | Result |
|---|---|
| L | GREEN. |
| G | YELLOW. `bash rebuild.sh strict` **fails from `strict-source.zip`**: `native()` compiles `erase.cc`, which that archive omits. From the full `source.zip` the same mode reproduced all 16 files in 582 s (NumPy 2.5.5). |
| X | GREEN for netlists. The ten 4\|7 loaders come from saved Neon C-4 plan texts (`c4seed/*.plan`), i.e. stored search outputs; only `holes_super.py` of that search ships here. |
| O | **RED.** Same external numerical table; 1,347 dead words differ, every live word is the seed's. |
| V | GREEN. Three builder salts; Full-XOR PASS. |

### chem neon, 254.662M (`chem_neon_qromplan_sub243m/best.zip`) — RED

| | Result |
|---|---|
| L | **RED.** Neither `source.zip` nor the folder has a LICENSE or NOTICE, although the code derives from Apache-2.0 upstream work (D'Amico planner, Özer table) whose §4 notice duties apply on redistribution. 33 of 35 code files do carry SPDX headers. |
| G | YELLOW. `certify_final.sh` is hard-wired to the champion folder: it copies plans from `coded_best_mega/` and `uncoded_best_mega/` (not in the archive) and runs `rm -rf $WORK/best`. It was not executed. Running its emission step (`src/emit.py`) on a fresh extraction reproduced all 16 files in 50 s. The plan search itself was not replayed. |
| X | GREEN. |
| O | **RED.** Same external numerical table (1,342 dead words edited); the 15 plans are stored search outputs. |
| V | GREEN. Three builder salts; Full-XOR PASS. |

## Critical check: the 310.896B circuit

**(a) Mathematics of `xform3_polarized`.** The kernel replaces three independent 42-AND GF(2^12)
products per evaluation point with a shared scheme. GF(2^12) is treated as GF(16)^3 and multiplied
by evaluation at the five places 0, 1, 2, 3, ∞ of P^1(GF(16)), followed by a fixed reconstruction
matrix. Each GF(16) product uses a 5-AND "polarized" form `u·g = Qu(u) ⊕ Qg(g) ⊕ Σ w_t (a_t·u ⊕ b_t·g)(c_t·u ⊕ d_t·g)`.
The pure part `Qg(x_i)` is shared by the three polynomials at a point (20 ANDs). The pure part
`Qu(u0 ⊕ p·u1)` lies in one fixed 16-dimensional space of quadratic forms for every subfield point
p, so 80 ANDs per polynomial serve all m points. Cost: 240 + 95m against 126m.

[tools/check_xform3_polarized.py](tools/check_xform3_polarized.py) loaded the generator's own data
and checked it with independent field arithmetic ([result](evidence/xform3_polarized_check.json)):

- kickmix `GF2Field(12)` equals x^12+x^6+x^4+x+1 (0x1053), and φ: GF(16)→GF(2^12) is a ring
  homomorphism (256/256).
- The 5-AND GF(16) identity holds for all 256 pairs.
- For each of the 16 subfield points, the lifted formula equals `(u0 + φ(p)u1)·g` exactly. Both
  sides are quadratic polynomials over GF(2) in 36 bits, so agreement on the 667 inputs of Hamming
  weight at most 2 is a proof. A further 30,000 random triples agreed.
- AND counts are 80, 20 and 25, giving 240 + 95m. The emission census (m = 15, 13, 11, 9, two calls
  each) gives exactly the reported 1,056 saving.

Literature context, without hype: the construction combines standard tools. Products of mixed
linear forms with separately computed pure terms, amortized across many products, are Winograd's
1968 inner-product trick (quadratic rather than bilinear algorithms). Multiplication in GF(q^3) by
evaluation at 2·3−1 = 5 points of P^1(GF(q)) is classical Toom–Cook/Chudnovsky interpolation. The
observation that `Qu(u0 + p·u1)` spans a fixed space across all subfield points, so its cost is
paid once per polynomial, is a neat engineering step for this circuit. It is not a new
mathematical result, and nothing found here suggests prior publication of this exact composition.
"Polarized" is apt in the textbook sense. The 5-AND expression is a quadratic form in (u, g) whose
polar (bilinear) part is the GF(16) product. Its diagonal parts `Qu` and `Qg` are exactly what the
polarization identity B(u, g) = Q(u + g) − Q(u) − Q(g) subtracts.

**(b) Clean rebuild.** No source archive exists, and `polarized_gf16_kernels.py` and `inverse19.py`
were edited at 00:57, 51 minutes after the 00:06 build. [tools/rebuild_dqi310.sh](tools/rebuild_dqi310.sh)
copied the folder's 86 current top-level files into a fresh tree and replayed the order
reconstructed from `stack.ps1`, `wave3_config.py` and `local_lower.py`. No single documented command
in the folder does this.

| Stage | Champion SHA-256 | Rebuilt | Where |
|---|---|---|---|
| jet macros (18 KMB + interfaces.json) | `jet/` | identical | WSL ext4 |
| `stack/full.kmb` (raw emission, fusion census identical) | `539eeb30…` | identical | WSL ext4, 1,874 s |
| `stack/local/jet.kmb` | `8b478a8c…` | identical | Windows Python 3.13.7 |
| `stack/local/retained.kmb` | `62259967…` | identical | Windows |
| `stack/local/merged.kmb` | `5ca4b95c…` | identical | Windows |
| **`stack/local/first.kmb` = certified `dqi_wave3_v1_q889.kmb`** | **`2ce1b507…`** | **identical** | Windows |

The post-build edits to `polarized_gf16_kernels.py` and `inverse19.py` do not change this
configuration's output. The lowering step was first run in WSL under a 4 GiB cgroup and was
OOM-killed in measure-first (anon-rss 4.18 GB). It was then run with native Windows Python, which is
also how the builder's `stack.ps1` runs `local_lower.py`. The lowering imports the qhdl scripts from
the mutable `sota_repos/manwithacat-tools` checkout, which no hash pins.

**(c) Official salts.** Salts were fixed in [PREREGISTRATION.md](PREREGISTRATION.md) before any run:
the builder's own three (`""`, `fusion-proof-A`, `fusion-proof-B`) plus two fresh ones.

| Salt | Status | Value / phase errors | Mean T | Score | cgroup peak |
|---|---|---|---:|---:|---:|
| `""` | PASS | 0 / 0 | 330,220.968 | 310,895,830,024.78 | 4.60 GiB |
| `fusion-proof-A` | PASS | 0 / 0 | 330,221.194 | 310,896,042,602.09 | 4.60 GiB |
| `fusion-proof-B` | PASS | **2** / 0 | 330,221.054 | **313,539,016,798.26** | 4.60 GiB |
| **3 salts, 307,200 shots** | | **2** | | **311,776,963,141.71** | |

The two supplementary salts pre-registered for extra robustness (`vqcc-audit-v6-A`, `-B`) were **not run**. The shared machine's WSL memory repeatedly fell below 1.5 GB, and each run needs 4.6 GiB at its end. The pre-registered 3-salt certificate above is complete without them.

The verifier reports PASS when errors are present; they enter through the repetition factor
(1.19126 → 1.20139). All three official scores equal the builder's kickmix-engine prescreen to every
printed digit, so the builder already had the 2-error result when headlining the 1-salt figure.
The completed 3/3 certificate does not support 310.896B: the official 3-salt mean is 311.777B, which
is worse than wave2.

**Memory.** The brief asked for at most 3.5 GiB of WSL RAM. Under a 3,584 MiB cgroup cap the first
run was OOM-killed (kernel log in `receipts/dqi_310896/oom_attempt_3p5gib/`). The memory trace of
the next run shows why: the workers exit, then the verifier's closing `operation_statistics()` and
`reaction_depth()` calls on the 67M-operation circuit climb to a 4.60 GiB peak. That step runs in the
parent whatever the worker count, so 3.5 GiB cannot work for this circuit with the unmodified
verifier. All 310.896B runs here used `--max-workers 2` under a 6 GiB cap. The wave2 circuit needs
more still: the auditor's wave2 rerun was OOM-killed at 6 GiB in the same closing phase.

## Chemistry provenance questions

**`guarded.npz` (strict and winner, and neon via `factor.npz`).** Origin, from
[evidence/chem_npz_provenance.json](evidence/chem_npz_provenance.json):

- The seed is `public.npz`, SHA-256 `ac97465f…`: Ertuğrul Özer's "QCC | J5 Portfolio GM 33.824940"
  notebook, version 15, Apache-2.0, redistributed as `factorizations/ea0a2ed2273b.npz` in James
  Barlow's `manwithacat/vqcc-apache-public-picks`. That dataset's manifest records it as
  `source_kind: unclassified` with an empty `generator_ref`. Its structure card names the angle table
  `T00`, a table family shared by many public submissions.
- `guarded.npz` (`aac2070b…`) keeps `angle_words` (1,219 × 75) and `tree_edges` **byte-identical** to
  the seed. `W` and `H2_I` move by at most 2.5e-7 and 4.2e-7, `U` by float noise (3.3e-16). The move
  comes from `finish.py public.npz guarded.npz --guard`, which ships in
  `chem_astra_8_127_50/source.zip` but **not** in any champion archive; the champions carry
  `guarded.npz` as a frozen input.
- winner `submission.npz` = `guarded.npz` exactly. strict changes 1,347 and neon 1,342 zero-amplitude
  ("dead") words; every live word, and therefore every metric, is unchanged.
- The local attempts to fit an own factorization from the FCIDUMP (8×127×50, 8×127×51, 8×128×48,
  9×127×44) all missed the 20 mHa gate (`chem_astra_8_127_50/README.md`).

Answer: **guarded.npz is an external precomputed table with a local guard-band nudge.** Its generator
from the raw FeMoCo FCIDUMP is not included anywhere. Under the strict reading, and under rules §B7
("training code"), this is RED for every chemistry champion. Under the organizers' rule as reported,
an Apache-2.0 public table copied by the generator is arguably permitted input data, so the most
lenient reading is YELLOW.

**`spaces.json` (winner only).** RED, as in the ledger: it is a distillation of public
netlist-derived plans whose inputs are not shipped. The organizers' carve-out lets reused public
circuits count for the leaderboard and medals, not for cash prizes.

**CC BY 4.0 seeds.** The only CC BY 4.0 input found is in the DQI m4 lineage used by both DQI
champions: the seven-term GF(8) multiplication table from D. Bartoli, G. Zini and F. Zullo,
"Non-minimum tensor rank Gabidulin codes", arXiv:2201.08242v1, Table 1. The m4 kit's
`published_joint_gate.py` records it as CC BY 4.0, and its CREDITS call it "the start of the chain
that produced our stored witness `minorcircuit_22187.json`". The elliptic NOTICE carries the
attribution. A bilinear formula is a mathematical fact and CC BY permits reuse with attribution; the
rules' input-data carve-out also covers it. It is GREEN on licence. The later m4 search that turned
it into the stored witness is not in the archives, which makes it YELLOW under the strict reading.
No chemistry or invsqrt champion uses a CC BY input. The public-picks manifest has 6 CC0-1.0 rows,
none used here.

## Full-XOR

Google's verifier streams each chemistry family from z = 0, so it never feeds a loader an arbitrary
incoming word. [tools/fullxor_check.py](tools/fullxor_check.py) feeds every loader uniformly random
35-bit target words for all 1,219 addresses and checks `z ⊕ delta[k, a]`, the selection register,
clean workspace and phase on every shot. winner, strict and neon each passed 76,800 shots with zero
failures. The checker rejected both negative controls: swapped loaders (100% value errors on the
two loaders) and an appended target-to-target CX (exactly 50%).

## Packager and submission

[build_and_certify_vqcc_submission.py](build_and_certify_vqcc_submission.py) takes `--invsqrt`,
`--dqi` and `--dfthcsos` (a chemistry zip or folder), plus optional `--*-source` archives. In order, it:

1. Checks that `kickmix.so` and the three installed verifiers match pinned SHA-256 values and the
   members of `google-verifiable-quantum-circuit-compilation.zip` byte for byte.
2. Hashes every input. For chemistry it also computes the canonical submission digest with
   Google's own `scoreinfra.submission_sha256`.
3. Checks each source archive for an Apache-2.0 LICENSE text, a NOTICE and per-file headers.
4. Enforces the chemistry contract (contiguous `angle_k_*`, `submission.npz`, nothing else) and runs
   the random-target Full-XOR test.
5. Runs each unmodified verifier for every requested salt (`--threads` maps to `--max-workers`;
   `--memmax` sets a cgroup cap through `systemd-run`). An earlier receipt is reused only if its
   digest, salt, verifier hash and shot count all match, or if it is listed in a reviewed
   `--receipt-map`.
6. Computes per-task 3-salt means and the official geometric mean
   `GM = (∏ cost_ref / cost)^(1/3)`.
7. Packs the Kaggle layout (`invsqrt.kmb`, `dqi.kmb`, `dfthcsos/…`), reads the zip back, and checks
   every member hash.

Status is CERTIFIED only if every requested salt of every task passed. It never uploads.

Final run ([tools/package_best_overall.sh](tools/package_best_overall.sh), Best-Overall configuration):

| Task | Salt | Status | Score | Receipt origin |
|---|---|---|---:|---|
| invsqrt | `(default)` | PASS | 62,965.141845 | auditor-fresh (packager stage 1) |
| invsqrt | `1` | PASS | 62,965.167370 | builder receipt, reviewed |
| invsqrt | `astra-2026-12-25` | PASS | 62,965.205203 | builder receipt, reviewed |
| dqi | `(default)` | PASS | 311,579,309,087.645996 | builder receipt, reviewed |
| dqi | `dqi_draw_1` | PASS | 311,579,304,196.372742 | builder receipt, reviewed |
| dqi | `dqi_draw_2` | PASS | 311,579,462,730.630005 | builder receipt, reviewed |
| dfthcsos | `(default)` | PASS | 250,866,395.299696 | auditor-fresh (packager stage 1) |
| dfthcsos | `fe76-source-xor-a` | PASS | 250,866,395.299696 | auditor-fresh (packager stage 1) |
| dfthcsos | `fe76-source-xor-b` | PASS | 250,866,395.299696 | auditor-fresh (packager stage 1) |

Result: **CERTIFIED**. GM of the 3-salt means is **32.58715977**; the worst-salt GM is
32.58715033. `submission_vqcc_audited.zip` is 70,195,228
bytes with SHA-256 `2bae4a73ebf851de4d3b9b156e37485f7daecd1d7112f1d073c593c7d8fa6b66`. Its 18 member hashes were read back and match the
inputs. Full-XOR on the packed chemistry family passed (76,800 shots), and the source checks found an
Apache-2.0 LICENSE and NOTICE in all three supplied source archives.

No verifier ran in this final stage: every receipt already existed and matched. The three DQI
receipts are the builder's, reviewed and listed in
[receipts/reviewed_builder_receipts.json](receipts/reviewed_builder_receipts.json). The auditor's own
wave2 rerun was OOM-killed at the 6 GiB cap (see the wave2 ledger). The certificate records every
receipt's origin. Reproduce with `bash tools/package_best_overall.sh`. It runs any missing salt fresh,
so give it at least 8 GiB of headroom when a DQI salt must run.

This zip packs the best verified circuits, **not** a prize-eligible set: its chemistry member is
RED. Under the strict reading no prize-eligible chemistry file exists among the audited artifacts.

## Reproduce this audit

All commands run from `vqcc_audit_v6` in WSL (or Git Bash, which forwards to WSL):

```bash
bash tools/rebuild_invsqrt_q36.sh                 # 54 s
bash tools/rebuild_invsqrt_q35clean.sh            # ~50 min under load
bash tools/rebuild_chem_break.sh solve source.zip
bash tools/rebuild_chem_break.sh strict source.zip
bash tools/rebuild_chem_break.sh strict strict-source.zip   # reproduces the erase.cc failure
bash tools/rebuild_chem_neon.sh
bash tools/rebuild_dqi310_v2.sh prep && bash tools/rebuild_dqi310_v2.sh emit   # ~30 min emission under load
python tools/lower_dqi310_windows.py              # lowering (needs > 4 GiB; native Windows, as in stack.ps1)
bash tools/rebuild_dqi_wave2.sh                   # private /tmp namespace
bash tools/dqi310_salts.sh                        # pre-registered official salts (6 GiB cap)
python tools/check_xform3_polarized.py evidence/dqi310_kernel_snapshot out.json
python tools/fullxor_check.py <chem.zip> out.json
bash tools/package_best_overall.sh                # final packaging
python tools/collect_results.py                   # rewrites audit_results.json
```

## Limitations

- The 768065 wording is quoted from secondary digests, not the Kaggle page.
- Reference costs are the sample-submission costs as verified on Kaggle by acceleratorer-vqcc
  exp-001 (2,076,774.2337 / 24,439,463,583,672.93 / 3,355,599,588.3155); they were not recomputed here.
- The chemistry error_1 margin is 1.04e-11 Ha below the 20 mHa gate. A digest notes Kaggle runs
  NumPy 2.1.3; the official chemistry runs here used NumPy 2.5.5, so portability to Kaggle's stack
  is untested.
- The "search code present?" judgements for small inherited tables are from file inspection, not
  from re-running every upstream search.
- Rebuilds ran under heavy machine load (a sibling benchmark used 10-14 threads), so all timings are
  pessimistic.
