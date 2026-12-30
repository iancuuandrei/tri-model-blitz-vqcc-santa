<!-- SPDX-License-Identifier: Apache-2.0 -->
# V9-TITAN 122 · FeMoCo bank clustering and Givens order

**REVISE. Use the B10 compiler improvement. Keep trained follower pairs intact.** The best verified cost is **3,602 CCX/pass, 259,394,854.35029262**, down one CCX and 38,026.07261607 points from #100. The zero-loss trials do not support a 300–1,200 CCX saving. The strongest chemistry-budget result is a new rank-20 B14 on #106 margin at 4,385 CCX/pass, 38 below its baseline.

[Best ZIP](best.zip) · [Physically reordered ZIP](reordered_3602.zip) · [All receipts](results.json) · [Rebuild](reproduce.ps1)

## What actually won

The original #100 B10 cost **178**, while B12 and B14 were already 177. Four CX gates compute an internal address change before B10 and four undo it afterwards. Selection bit 0 is XORed with bits 4, 8, 9 and 10. This fixes the single-address tail and preserves the three missing low monomials. The #100 sparse 6+6 compiler then finds two 45-write blocks using shifts (1, 33), seeds (79, 100), codimensions (6, 6). Its 79 high products, 8 low products and 90 writes cost 177. The new B10 passes both directions on every legal address. See [the search](shear.py), [the compiler entry](champion.py) and [the B10 receipt](B10.json).

* **best.zip** retains the original numerical NPZ, original tree and 14 original KMBs byte for byte. All six chemistry differences are exactly zero. Its SHA-256 is `be57f2166d99144fcc1f7ebd9218dbc0478368fe0582fef3623c7036e49a31dd`.
* **reordered_3602.zip** physically moves 736 rows within legal groups using selection bit 5 XOR bit 4 XOR bit 6 XOR 1 in place of bit 5. Conjugating every loader with this permutation preserves the saving. The row permutation itself contributes zero CCX. Its SHA-256 is `79db780faff5d1516ea2e9ea1a7e4edd7efd0db0bee4e0616ebeca7997fc43f4`.
* The best family's two-pass simulator count is 7,204, with 6,439 other Toffolis and 405 total qubits. Its canonical submission digest is `7cf78aaa4c5b5071323f3379de110c5bcddd4a2e3a6340fb5add28bad657cafb`. Both ZIPs passed CRC and byte comparisons with the simulated payloads.

## Measured end-to-end comparisons

Changes are relative to the original input in the same section. Lower is better. The two rank columns sum all 15 legal-address mixed ranks. Scores below are local official scores rounded to two decimals. The JSON retains unrounded values, every loader cost and every score delta.

| Family and treatment | M16 | M8 | CCX/pass | Δ CCX | Score | Δ score |
|---|---:|---:|---:|---:|---:|---:|
| #100 original | 368 | 395 | 3,603 | — | 259,432,880.42 | — |
| #100 B10 only | 368 | 395 | 3,602 | −1 | 259,394,854.35 | −38,026.07 |
| #100 physical permutation + B10 | 368 | 395 | 3,602 | −1 | 259,394,854.35 | −38,026.07 |
| #100 kept followers + prefix reorder + signs | 368 | 395 | 3,643 | +40 | 260,953,923.33 | +1,521,042.90 |
| #100 fresh clustering + order | 489 | 488 | 5,891 | +2,288 | 346,436,534.57 | +87,003,654.15 |
| #106 margin original | 450 | 450 | 4,423 | — | 277,602,492.22 | — |
| Margin clustered, standard #112 | 449 | 449 | 4,442 | +19 | 278,325,167.75 | +722,675.53 |
| Same table, rank-29 paired planes enabled | 449 | 449 | 4,417 | −6 | 277,374,278.90 | −228,213.33 |
| Margin optimized for constant cells and ANF | 449 | 449 | 4,446 | +23 | 278,477,309.97 | +874,817.75 |
| **Margin discrete rank-20 repair** | **440** | **440** | **4,385** | **−38** | **276,169,703.69** | **−1,432,788.53** |
| #111 F03 original | 418 | 438 | 4,293 | — | 272,539,769.22 | — |
| F03 fresh clustering + order | 450 | 449 | 4,464 | +171 | 279,041,031.76 | +6,501,262.54 |
| #111 F07 original | 421 | 433 | 4,287 | — | 272,317,567.26 | — |
| F07 fresh clustering + order | 450 | 449 | 4,455 | +168 | 278,704,911.25 | +6,387,343.99 |
| #106 24/63/24 b2joint_3 original | 450 | 450 | 5,181 | — | Rejected | — |
| 24/63/24 fresh clustering + order | 450 | 449 | 5,184 | +3 | Rejected | Undefined |

**The 1,588-row checkpoint fails chemistry.** Its errors are 19.908398416 and 22.663114606 mHa. Both versions have infinite official scores. Their measured circuits use 390 total qubits. A later Colab output needs its own replay and compilation.

The #100 constrained variant preserved B4, B5, B7, B8 at rank 20 and B10, B12, B14 at rank 16 with L12. It exchanged edges 9 and 14, moved 736 rows and changed 640 root signs. B0, B1 and B3 became more expensive. The fresh variant lost all seven followers. Fresh F03 and F07 lost their three and two M16 followers at rank ≤20 respectively, including F07's rank-16 L12. No zero-loss run created an additional rank ≤20, rank ≤16 or L12 batch. These are bounded searches. They do not prove global optimality.

## Why the bank hypothesis mostly fails

The input tables already have bank-constant bit 6 XOR bit 5 on all 75 edges. The four non-champion inputs use a single parity frame. For each transition, the measured matrix is the bit expansion of D(a) XOR D(a mod M) XOR D(M floor(a/M)) XOR D(0), where D is the adjacent five-word XOR or the first batch. Zeroing the root sign removes a B0 bit but can raise B1 to rank 31. The selected margin frame minimizes root MSB population per 16-bank while retaining the parity relation. A permutation allowed by the tree validator can still change a vector when two rotations share a vertex. The ordering search preserves each vertex's incident sequence and checks all decoded vectors up to sign.

The [optimizer](optimizer.py) searches 35,000 swaps per full order with seed 122. The objective weights the popcount at masks 9, 11 and 13 by eight and adds transition popcount. [Packed parity search](exact16.py) checks count residues for each split bank and constructs group order and row bins. On the final margin order, trial 248,984 found parity mask 510489632 on B14. That linear combination of the 30 low-six-bit columns is constant within each 16-bank. The resulting mixed rank is 29 in both splits. Only 69 edge positions, 1,498 rows and 717 signs changed. The original-order diagnostic found a different mask at trial 202,857.

| Margin treatment | Constant raw bit cells, M16 / M8 | Constant delta cells, M16 / M8 | Nonzero ANF 9 / 11 / 13 | Total |
|---|---:|---:|---:|---:|
| Original | 10 / 1,054 | 4 / 820 | 24,605 / 24,778 / 24,319 | 73,702 |
| Clustered | 10 / 1,592 | 11 / 1,337 | 24,577 / 24,597 / 24,625 | 73,799 |
| Direct constant-cell optimization | 275 / 2,660 | 25 / 1,001 | 22,844 / 22,844 / 22,274 | 67,962 |
| Discrete rank-20 repair | 2 / 965 | 2 / 794 | 24,381 / 24,866 / 24,460 | 73,707 |

A cell is a bit at one edge in one bank, using only legal rows including the tail. The direct optimization averages 2.926 of 525 constant bits per 16-bank and 14.149 per 8-bank, up from 0.106 and 5.606. Excluding partial banks gives 267 and 2,601 constant cells. **Zero individual bit planes became constant in every bank.** All four rows have zero delta planes at binary entropy ≤0.5 or ≤0.9 bits. ANF counts include all 35 physical output bits and legal monomial indices. L12 requires all three masks to vanish. Reducing local ANF weights did not trigger that discrete condition.

#112 normally skips paired-plane generation for the seven-coordinate rank-29 case. [rank29.py](rank29.py) enables its existing search for that case only. The original 315-CCX B14 became 290, with 94 paired writes. The six-CCX net gain requires this compiler change. The matched baseline has no rank-29 loader. For #100's fresh ranks above the native plane kernel's supported width of 30, the experiment uses #112's streaming 4|7 path. Those large costs are for this implementation, not lower bounds.

## Budgeted repair and comparison with #118

[The repaired table](families/margin_rank20/submission.npz) has B14 rank 20 in both splits, no L12 and no rank-16 batch. Its measured B14 cost is 254, versus 297 in the original. Other loaders offset five of those 43 saved gates. The final raw errors are **19.802377911 and 19.499119125 mHa**, changes of −0.076937568 and +0.242643461 mHa. λ_eff increases by 0.002136120 to 46.959610423. This is a small error budget with many edits. Relative to the original after matching rows and edges, 4,437 words differ, including sign changes. All W entries are retained under the recorded row permutation.

The [single-angle search](repair.py) reached rank 26. [Multi-angle dynamic programming](multiedit.py) prices small chart-preserving corrections by the signal entering each Givens edge, solves an assignment within each group and parity bin, and enforces ten independent checks. [One-body polishing](polish.py), [syndrome-preserving moves](locked.py), [two-coordinate moves](pair_polish.py) and [one two-body adjustment](orbital.py) brought rank 20 inside both limits. The last move changed row 239, edge 57 to word 6. The immediately preceding table missed the one-body limit at 20.009179 mHa.

* The historical #118 M16 step 30→29 reported 21.480102 / 19.380654 mHa. Its M8 step reported 20.831835 / 19.346081. Both failed. The original #118 JSON and digest are identified in results.json.
* A fresh [fixed-order control](control.py) used the same edge order, check masks, target syndromes and edit alphabet. Before polishing, its errors were 44.871309 / 20.866135 mHa versus 25.033405 / 19.485404 with assignment. After the same first one-body polishing stage they were 30.290893 / 20.866135 versus 21.224478 / 19.485404. Additional polishing was applied to the clustered candidate. The fixed-order two-body error already excluded acceptance with one-body moves alone. The target checks were selected with the clustered layout, so this is a conditional comparison.
* On #100, equal changes to B13 and B14 held the seven follower deltas fixed and lowered B13 M16 to 29. After one-body polishing the errors were 19.869962 / 20.163502 mHa. This fails the absolute two-body limit even though its increase is below 0.5 mHa. No saving is credited.

## Verification and reproduction

All zero-loss variants passed the strict rooted-tree check and the unmodified official angle-word evaluator on the packaged FCIDUMP. Across these variants the maximum absolute changes are 3.46e−15 Ha for e1, below 4e−17 Ha for e2 and 7.11e−15 for λ_eff. Floating-point summation and trigonometry prevent a blanket bitwise identity claim. See [raw replay](chem122.py) and the per-family chemistry JSONs. FCIDUMP SHA-256 is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.

All 16 priced families, including both rejected numerical inputs, passed the unmodified Windows Kickmix whole-family recovery at 64 shots per address, forward and reverse, salt `122-native`. That covers 240 loader instances and 23,088,000 executions per direction. Maximum loader width was 128. There were zero forbidden rotations, phase, scratch, selection or word errors. The recorded instances rejected 2,345 of 2,345 mutation checks, including reused receipts for unchanged files. #100's carrier-controlled circuits are checked on reachable words. Strict XOR circuits also receive an arbitrary-input symbolic proof. An early attempt to apply the stronger test to #100's carrier path failed, so that path uses the correct bidirectional contract. A sign-dependent U consistency check also caught a stale intermediate export, which was regenerated before replay.

All numerical and compiler processes were Windows CPU processes. CUDA visibility was empty and OMP, OpenBLAS, MKL and NumExpr were each set to one. The largest configured hard working-set ceiling was 264,000,000 bytes. Peak recorded **per-process** RSS was 157,188,096 bytes. Some jobs overlapped. This is not an aggregate RAM or private-commit measurement. No WSL, upload or GPU runs were used.

For a fresh build, place the 22 Python files and [reproduce.ps1](reproduce.ps1) in a fresh sibling under the same sota_strike directory, keeping the pinned Apache compiler directories and official data in place. The script runs serially, redirects temporary files locally and uses CPython 3.13.7, NumPy 2.4.4, SciPy 1.18.1, psutil and the pinned Windows Kickmix binary. From that sibling run

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1
~~~

For a short recheck in the existing result directory run

~~~powershell
python -B compile122.py recover champ_best
python -B chem122.py champ champ_best
python -B summarize.py
~~~

The measurements were run in stages. The serial wrapper consolidates them and has not been rerun from an empty directory. [results.json](results.json) includes the direct input hashes, source hashes, permutations, repair chain, all gate receipts and official scores. Use the per-family plan's source field to trace the intermediate repairs. No remote certification is claimed.
