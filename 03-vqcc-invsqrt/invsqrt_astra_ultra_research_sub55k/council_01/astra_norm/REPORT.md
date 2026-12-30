# F-INV-11 · Astra NORM · Council 01, first round

**Keep frozen key12.** I emitted a common 28-switch core and a joint inverse that removes one physical CSWAP. Both complete oracles pass the unsalted local verifier on 3,133,452 inputs. Each costs 2.25 more expected products than key12 once the leads, scale and erasure signs are paid. No official salts were run.

The exact search rules out 14 switches for the 11-position supported lane and 13 for the 10-position lane. Consequently the separate-lane model needs **at least 29 forward and 30 inverse**. The unrestricted 15- and 16-switch questions at length 11 remain open. The 28-switch core below is a clean-room construction illustrating where the lead cost can go. I cannot identify how another implementation accounted for it.

## Emitted circuits

| Complete oracle | Forward NORM | Inverse NORM | Expected products | Expected score | Unsalted vqk |
|---|---:|---:|---:|---:|---:|
| Frozen key12 | 52 | 42.75 | 1,426 | 59,941.134997 | 59,941.216592 |
| 28 core with separate leads | 52 | 45 | 1,428.25 | 60,022.134997 | 60,022.018201 |
| 28 core with joint lead | 52 | 45 | 1,428.25 | 60,022.134997 | 60,022.048164 |

The baseline native number is from the frozen receipt. I rebuilt its KMB byte for byte with the support check in support.patch. The two candidate native numbers are fresh, one shot on each x. All three have Q36, 33 arbitrary rotations, one direct T and margin 37,825,881 at x = 183. The independently walked released streams have 84, 84 and 83 expected CSWAPs respectively. Both candidates preserve every non-NORM stage's ledger entry. The 81-point difference is between analytical scores.

| Artifact | SHA-256 |
|---|---|
| Frozen release source | ef568bc68086e8a7414d79669e55501b0e6c744f142db3d30cc4b9d3edd115c5 |
| Baseline KMB | a8394e92e2b78133aa2b82d186471c7ab2873d9180276655837221f8a0ea5bd4 |
| core28.patch | a2f40295e0803dd37e36bfa39e37f37c61a3e18d425eaa68d542ef39cd641df6 |
| Separate KMB | 4290d6a0d299bbb8e893ebf3be2922e5080cdf8104c3c1d98f2d5784ae6d73fd |
| joint.patch | 13d9258fffbde9255bd1ef427e5923c331342d58b88b93ef3004c6f20b37b699 |
| Joint KMB | b3868c39cc3f1d2c40452c6a54512a4320f5fba16c9c04629351c181e5f949cd |

The patches independently target vendor/norm_root.py in the frozen archive. Apply only one at a time. Neither candidate is recommended for release.

## What 28 switches achieve

Write Pj for the threshold [shift >= j]. The core applies the supported 10-slot butterfly on the even lane and the 9-slot butterfly on the odd lane, for 15 + 13 switches. It works with actual leading bits still present. A displaced bit goes into a low slot that should be empty at that shift. For the extension from n to n+1 slots, n = 9 or 10, put t = n−8.

* Exchange slots 0 and n on P1 XOR P(t+1) XOR P9.
* Exchange slots t and n on P(t+1).

Apply these two gates once on the even lane, once on the odd lane when its leader has already been extracted, and twice on the odd lane when both leading positions are needed. The extra P9 toggles an exchange of two empty slots. This lets all controls use P1 XOR P9 along with P2 through P8. The 40 lane, direction and class states in core28.json show the position of every token before these corrections. core28.py checks the full permutations and their reverses.

Forward pays 20 for the thermometer and small-input changes, 28 core and four leads. The separate inverse pays three to remove small constants, four to extend the scale, six leads, 28 core and four expected CCZ repairs. It constructs P6 using f1 f2, obtains P3, P5, P7 with three more products, and recovers the remaining parities by CNOT. After shifting, P1 = 1 XOR x20 XOR x21 is affine. Measure P9 through P2 in descending order. Each sign is P(j−1) times the two inverted raw bits at indices 22−2j and 23−2j, so the eight random signs cost four expected products.

**Joint lead move.** Restore the even top first. Now the correct raw odd top is r = 1 XOR X20 XOR P1 because the input bound forbids simultaneous top bits. XOR r into the normalized odd leader. This gives q = 0 on class 0 and the normalized odd leader on positive classes. XOR q into X1, which was zero on every positive class. Measure q and repair its sign with CZ(P1, X1), since q = P1 X1 at this cut. Rewrite r into the cleared top slot. CSWAP(P3, X1, X5) selects the displaced low location. The remaining two odd corrections complete the move. This takes **five lead products**, reducing the inverse routing count to 33. Keeping P9 = f3 f0 for access to actual P1 costs one extra product. Total inverse is 3 + 5 + 5 + 28 + 4 = 45.

**Fixed-interface lower bound.** rank.py represents a wire by its GF(2) truth column on legal inputs. Given a fixed entering space V including the constant and the final requested columns W, at least rank(V,W) − rank(V) scalar products are needed. CNOT and X stay in the span, every CCX or CSWAP adds at most one independent column, and erasure can only drop columns. The argument applies on each fixed measurement branch. Restriction to a subset of legal x suffices for a lower bound. The tested implementation attains the three bounds.

| Fixed cut | Input rank | With outputs | Minimum |
|---|---:|---:|---:|
| After forward core, including odd leader and any class flags | 32 | 36 | 4 |
| Before inverse core, allowing any class flags | 32 | 37 | 5 |
| Before inverse core, P1 XOR P9 and P2…P8 only | 31 | 37 | 6 |

The ranks use 2,294 forward and 2,297 inverse witnesses in rank.json. They apply when the entering data are precisely those in rank.py. Changing the core, interleaving its switches, or carrying a new nonlinear data record across the cut changes this argument.

## Exact support and sign interface

For x >= 4 the forward shift is k = floor((22−bit_length(x))/2) and N = x << (2k). Inputs 1, 2 and 3 use k = 8 and N = 4,194,301, 1,527,887 and 1,600,561. Before ROOT the scale wires are [22,23,25,29] with the same binary code and free stack. NORM applies one eighth turn on [16,63] union [4,7] union {2}, plus one half turn on {2,3}. The inverse removes the three constants and uses shift class 9 for them. The sign of the later fold_e_phase outcome is paid on P7, which is unchanged by that recoding. All high octant routing, the existing x4 convention, divider and endpoint code stay untouched.

release.py checks NORM on every x in blocks of at most 65,536. It uses exact bit sets for data and every independent phase coefficient. It also checks temporary AND erasures, designated eighth and half turns, the external [k >= 7] sign coefficient, clean scratch, full input restoration and the allocator order. Frozen key12 enumerates both data-controlling measurements with costs 41, 43, 43, 44. The two alternatives have no measurement-controlled data inside inverse NORM, leaving eight and nine explicitly symbolic HMRs respectively, plus the temporary AND checks. The complete candidate oracles had sample checks, released cost walks and full-domain unsalted vqk. The exhaustive symbolic proof here covers NORM and its external debt. I did not repeat the optional whole-oracle all-outcome proof.

## Why ordinary 14 + 14 fails

Assume a sequence of transpositions on L slots, each with a freely chosen Boolean mask on k = 0…9. For every k the token i must reach i+k for i < L−k. Holes may permute arbitrarily. This covers the 11+10 and 11+11 independent-lane splits in key12. Static relabelings can be pushed into the edge names and one final permutation.

1. For controls on classes 0, 1, 2, follow the majority at every gate as a moving coordinate frame. Conjugate the physical edge by the inverse frame at that time. In the new coordinates at most one of the three classes actuates each edge. If the final inverse frame is p, the required partial maps are i to p[i+k]. Every possible p is tested in median.cpp.
2. A partial injection consists of paths and cycles. Its closest full permutation closes each path separately. Merging paths reduces the available cycle count. Therefore its minimum transposition length is L minus the component count, and the sum of the three lengths cannot exceed the number of switches. Across all 39,916,800 frames at L=11 the minimum is 14, attained by 42 frames. At L=10 the minimum over 3,628,800 frames is 13, attained by 168. At equality there are no unused switches and each class uses a shortest factorization. The 42 frames also match the independent noncrossing matching enumeration in match.py.
3. For each cycle choose every possible last splitting transposition. Recurse on its two disjoint cycles. graphs.py keeps one word per edge set and asserts that every deduplicated pair has the same incidence order at each vertex. Thus only disjoint commutations are discarded. catalog.py explicitly multiplies every factorization back to its target.
4. forest.cpp searches all interleavings consistent with those incident orders. A skipped earlier available edge stays blocked until a touching edge breaks the commutation. Two identical edges with only commuting edges between them could be combined into one switch, contradicting the minimum above. A subset dynamic program unions the slots reachable by each token over every legal suffix. Missing even one required path across the prefix and suffix rejects a partial order. Surviving complete orders are tested for simultaneous shifts by splitting off the last six switches, tracking all 64 suffix masks in bit sets and intersecting the constraints of every live token for each prefix mask.

| L | Switches | Forest triples | Orders passing path filter | Also k=3 | Also k=4 | Complete |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 14 | 23,753 | 2,539,368 | 0 | 0 | 0 |
| 10 | 13 | 116,802 | 15,213,823 | 224 | 0 | 0 |
| 6, control | 7 | 160 | 5,096 | 858 | 716 | 716 |

The positive control converts the 716 solutions back to physical addresses, checks every shift by independent subword enumeration, and recovers exactly the known 554 six-position topologies modulo disjoint commutations. See checksix.py and positive.json. The negative results imply L11 >= 15 and L10 >= 14. They place no general bound on joint gates across lanes, other encodings or arbitrary linear target parities.

## Focused 16-switch search

I exhaustively re-solved two bounded neighborhoods. Positions count trials, including duplicated words.

* For each of two 16-edge near misses, remove any two edges, then insert two arbitrary edges anywhere. repair.cpp tested 43,560,000 placements per seed. The first seed left 64 trials solving k=1…3 and zero through k=4. The second left no trial with all necessary unordered-pair paths.
* Verify 74,038 locally derived topology rows plus the three key12 length-11 networks, discard masks and quotient by time reversal with reflected endpoints. For each of the 12,708 representatives remove any two edges and insert one arbitrary edge in any gap. sweep.cpp covers 1,520,893,440 placements, of which 3,953,540 pass the one-token test, 16,852 pass the two-token test and 1,464 solve k=1…3. None solve through k=4. The combined count is 1,608,013,440 placements. This is a local search bound.

For the first seed in witness.json, k=1 has no valid mask among 65,536, and tokens 6 and 7 cannot individually reach their destinations. The logged mask 0x558b sends even-only x=266,240 to 1,048,577 instead of 1,064,960. The second seed has no mask at k=3 or k=5. Its logged masks fail on x=16,448 and x=1,040.

## Adversarial review handoff

The most useful interface to attack is the **availability of P1 when the final odd leader is measured**. The joint patch pays one product for P9 to expose P1. The rank calculation shows exactly one missing affine dimension at that cut. Try a scale code supplying P1 or an equivalent class-0 indicator before the lead move, with a record that still pays the seven-or-higher debt. Require a concrete replacement for the existing key12 inverse records and cleanup. Even a free P1 alone leaves this implementation 1.25 products over key12 if every other price stays fixed. The scale member can test that interface independently of the preserved forward map. A separate open problem is a global 15- or 16-switch search at L11. Above the equality case, extra switches can be unused by the first three classes, or a longer factorization can join two open paths. The current forest enumeration does not exclude either.

## Reproduction

Run `python -B replay.py` from this folder on the Windows host. It compiles the small C++17 programs with g++, executes one child at a time, verifies the source hash, regenerates the catalogues and receipts, builds the three local emitters, runs the two one-thread WSL checks, and removes local temporary circuits and compiled search data. For circuit-only checks use `python -B joint.py --native` or `python -B core28.py --native`. The individual stages were run here. The combined replay driver was assembled afterward. RESULTS.json records the exact counts, source hashes and retained receipt hashes. Timing and temporary folder names vary. CUDA was disabled, numerical imports followed research/guard.py and all worker limits were one. Peak recorded experimental RSS was 68,259,840 bytes. WSL used the specified virtual-memory cap and only unsalted vqk. No shared source edits or external uploads.
