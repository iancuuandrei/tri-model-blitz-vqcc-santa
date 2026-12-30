# V9 TITAN 106 · FeMoCo76o113e · seven-bit lock

**15/95/29 passed the raw angle-word chemistry gates. 24/63/24 missed the two-body gate.**

No physical loader was compiled or counted. The public score target remains unverified. No WSL runs, salt certification or uploads took place.

## Raw replay

| Table | e₁ (mHa) | e₂ (mHa) | λ_eff | E_gap (Ha) | Λ | Strict gate |
|---|---:|---:|---:|---:|---:|---|
| [15_95_29_compressed.npz](exports/15_95_29_compressed.npz) | 19.941793994414 | 19.900879075121 | 46.946760070658 | 3.914912000000 | 283.445045137618 | PASS |
| [15_95_29_margin.npz](exports/15_95_29_margin.npz) | 19.879315478719 | 19.256475663848 | 46.957474302974 | 3.914912000000 | 283.573542506460 | PASS |
| [15_95_29_pair.npz](exports/15_95_29_pair.npz) | 19.874169631113 | 19.778792745488 | 46.938456594873 | 3.914912000000 | 283.345480495661 | PASS |
| [15_95_29_trio.npz](exports/15_95_29_trio.npz) | 19.937131819599 | 19.905263969973 | 46.943740824936 | 3.914912000000 | 283.408840173979 | PASS |
| [15_95_29_uncoded.npz](exports/15_95_29_uncoded.npz) | 19.880738307158 | 19.370855805045 | 46.925076189590 | 3.914912000000 | 283.185076876118 | PASS |
| [b2joint_3.npz](checks/b2joint_3.npz) | 19.908398416244 | 22.663114606409 | 46.958252797154 | 3.914912000000 | 283.582880244696 | FAIL |

The compressed selection reduces four M16 transitions. The trio and pair trade fewer reductions for deeper ones. All three are candidates for physical comparison. The uncoded selection minimizes normalization among the passing base trials and the margin table minimizes two-body error. The failed 24/63/24 table stays in checks.

Official replay covered 58 distinct files. A new raw FCIDUMP parse was used for every export. Extra internal controls used the final read-only parse. Each evaluation freshly read the fixed shifts and called the unmodified Google evaluate_dfthc_angle_words function. All digest pins and official fields are in [raw_replay.json](raw_replay.json).

## Loader handoff

The [machine-readable decomposition](loader_handoff.json) records the low and high corrections, basis columns, fanouts and parity constraints for both splits of every exported table. [handoff.py](handoff.py) reconstructs each legal address from these terms. [Rank chart](ranks.html).

B0 is measured relative to zero. For each later batch the input is the preceding batch. For split M, the mixed matrix at address a is Δ(a) XOR Δ(a mod M) XOR Δ(M floor(a/M)) XOR Δ(0). Its columns are the 35 physical output bits. Only legal addresses are used. Removing separate high and low functions is valid on the partial final bank.

Every export has bank-invariant bit6 XOR bit5 on 75 of 75 columns. All carriers are zero. The top bit in each lane duplicates bit 5, so five CX operations remove the duplicate outputs. The remaining 30 wires per batch can have further mixed dependencies. Width 128 is a model assumption for the loader.

| Table | Split | B0 | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 | B9 | B10 | B11 | B12 | B13 | B14 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 15_95_29_compressed | M16 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 24 | 30 | 22 | 30 | 22 | 30 | 20 |
| 15_95_29_compressed | M8 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 29 | 30 | 28 | 30 | 28 | 30 | 27 |
| 15_95_29_margin | M16 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| 15_95_29_margin | M8 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| 15_95_29_pair | M16 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 20 | 30 | 16 |
| 15_95_29_pair | M8 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 27 | 30 | 23 |
| 15_95_29_trio | M16 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 20 | 30 | 20 | 30 | 20 |
| 15_95_29_trio | M8 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 27 | 30 | 27 | 30 | 27 |
| 15_95_29_uncoded | M16 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |
| 15_95_29_uncoded | M8 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 | 30 |

For the selected compressed table the official cost model gives Q = 405, T_nl = 5751, A = 1501, H8 = 188 and H16 = 94. For p CCX per pass the projection is λ_eff × Q × (T_nl + 2p). Mixed rank alone does not determine p.

| Strict target | Largest admissible CCX/pass |
|---|---:|
| 244,000,000 | 3,541 |
| 243,995,920 | 3,540 |
| 238,000,000 | 3,383 |
| 230,000,000 | 3,172 |

The 244M and 243,995,920 rows are distinct numerical comparison points. Neither row claims a current leaderboard measurement. The normalization stretch of 46.92 and two-body stretch of 19.3 mHa were not achieved together.

The independent [row check](handoff_check.json) verified 225,150 batch/address/split combinations and 1,295,363 parity assertions. It also checked the rank by row elimination and verified the mixed-data digests.

## Search and reproducibility

The two #105 continuous checkpoints were checked by SHA-256. Training used the cached isometric packed target. The #104 local Schur diagonal removes the group weight directions from the Gauss–Newton model. Local tree exchanges and multiple prices produced candidate trees. This search does not prove a global tree optimum.

The final 15/95/29 trajectory used tree15_1, 240 stages, up to five substeps per stage and a new exact Schur evaluation every five stages. Projected matrix-free LM used normalized free angular tangent vectors. Signed L-BFGS supplied most of the updates. Single and pair proposals used a curvature shortlist with exact aggregate descent checks. Whitened PSD refits, a native one-body annealer and coupled coefficient/offset correction followed.

The M16 runs used weighted XOR trellises, legal rotation reordering and within-sector Hungarian assignment. The trio and four-follower layouts also refit the first four bank labels and rematched the one-body rows. The low table and shared high banks were held fixed during this step. The seven-follower target with four rank-20 and three rank-16 transitions failed chemistry. The twenty-relation shared-residue trial failed its one-body gate. These are measurements of particular constructions. The specialized terminal restrictions of the historical #100 circuit are not certified by these ranks.

Each exported NPZ stores all eight arrays. H2_I stores the native offset plus the sum of the weights. Native replay subtracts W.sum(1) from H2_I. U is regenerated from the two-body words. The numerical references and the official verifier remain external read-only dependencies. See [NOTICE](NOTICE), [selection.json](selection.json), [results.json](results.json) and [events.jsonl](events.jsonl).

The following Windows PowerShell commands repeat the export and control checks from this directory. They refresh the local replay ledger.

```powershell
. .\env.ps1
$env:CUDA_VISIBLE_DEVICES='-1'
& $py -B -u qualify.py '15_95_29_uncoded=base3.npz' '15_95_29_margin=a4joint_3.npz' '15_95_29_pair=duo2.npz' '15_95_29_trio=rem3_4.npz' '15_95_29_compressed=rem4_4.npz'
```

## Resources and hashes

The highest recorded Python working set was 740,306,944 bytes. PyTorch peaks were 1059.2 MiB allocated and 1458.0 MiB reserved. All numerical jobs ran sequentially with one BLAS thread. The GPU fraction was 0.42 with direct launches. The initial board reading was 246 MiB and the final reading was 246 MiB. No external process was interrupted.

The initial residue screen stopped on a loss-array shape mismatch. The corrected screen subtracts the summed baseline from the total loss and is recorded in extra.log. See [training commands](REPRODUCE.md) for the numerical lineage.

- 15_95_29_compressed.npz — `bf180f3ddc53742ac6b40cda2437a050b700cfc1803aafd9786e3ccaace7322b`
- 15_95_29_margin.npz — `7cc996d40002f09a73468bf49609409c58b189c94b40ec643f9059f5100278ae`
- 15_95_29_pair.npz — `59d0740cb2cf70780ccf12fb4012978b561165e95c3dff4c2f9204e1dbb0c142`
- 15_95_29_trio.npz — `38775d5efb39b3e6c3d828b5815c2826cd917e6850e82512917156b64070f280`
- 15_95_29_uncoded.npz — `2d88dc2a6b6c1376dcbdc2bbeebd2af3bba2c3e859713cfb05ee96d6eae76897`
