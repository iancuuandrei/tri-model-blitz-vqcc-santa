<!-- SPDX-License-Identifier: Apache-2.0 -->
# R39 · Exchanges through the quotient by the old product span

**VERIFIED, isolated binary tensors.** No shortening was found on the ten frozen windows. The first two 18-to-17 questions remain **UNKNOWN**. For either, any 17-product answer would need at least four independent directions outside the old paired-product span in **each** orientation. At most seven of the 18 old paired products can belong to the span of the answer in any orientation, even if their third masks are changed freely. This gives a concrete restriction for the next search.

**VERIFIED, isolated.** Zero-based row 8, parent 4, selection mask 1099595483282, has tensor rank exactly 15 by a separate projection argument below. All other unrestricted questions remain **UNKNOWN**. There is no 41-product parent witness, circuit result or score claim.

## What was searched

The input rows and indices are from `open18.jsonl`. The driver checks every selected triple, mask and parent formula digest against `widebank.txt`. It uses the original products even on rows with a smaller reported core. For nine symmetric windows the output choices 0 and 1 are equivalent by a swap. Row 7 has one asymmetric product and all three choices were searched. Each of the 21 orientation runs permits fully asymmetric replacements.

The new step enumerates the entire rank-one dictionary in each pair of input spans, groups products by their exact matrix remainder modulo the old products, then joins these classes by XOR. In particular three classes `a,b,a+b` can supply an old direction by adding **three** products, even if no two of them sum into the old span. The seven possible nonzero labels of a three-dimensional extension are handled together. No list of short relations, matrix-rank cutoff on the lifted directions, limit on shared products, random restart or trial cap is used within this family.

The table counts calls to the candidate-space evaluation after choosing a canonical basis and applying the stated structural filters. Counts add separate orientations. The last column counts pairs of a candidate space and a deleted set passed to exact subset search. Several candidate spaces can cover the same tensor decomposition. See `coverage.json` for per-orientation counts, projection certificates and hashes. The individual run files also record the inner search nodes and sampled child working set.

| Row | Parent | Old size | h=1 | h=2 | h=3, multi-class span 3 | h=3, span 1 or 2 | Subset tests |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 18 | 574 | 83,582 | 7,383,925 | 168,865 | 239,021 |
| 1 | 5 | 18 | 567 | 81,471 | 7,072,807 | 201,477 | 447,613 |
| 2 | 14 | 18 | 564 | 80,234 | 6,846,617 | 200,970 | 2,950,311 |
| 3 | 4 | 17 | 493 | 61,980 | 4,570,300 | 172,285 | 465,279 |
| 4 | 7 | 17 | 506 | 65,312 | 4,984,572 | 168,631 | 233,897 |
| 5 | 14 | 17 | 509 | 66,058 | 5,073,969 | 180,589 | 55,726 |
| 6 | 5 | 16 | 439 | 49,593 | 3,192,451 | 168,397 | 228,295 |
| 7 | 14 | 16 | 654 | 72,150 | 4,731,445 | 44,850 | 18,288 |
| 8 | 4 | 15 | 389 | 36,444 | 979,108 | 0 | 0 |
| 9 | 14 | 15 | 371 | 34,289 | 1,848,915 | 51,555 | 144,525 |
| **All** | | | **5,066** | **631,113** | **46,684,109** | **1,357,619** | **4,782,955** |

The first two rows account for 14,993,268 of the 48,677,907 space evaluations and 686,634 of the subset tests. On all ten, 10,536 initial dictionaries spanned the required projected slices before enforcing the product budget and absent old units. None yielded a strict witness.

## Why these cases cover h through three

Fix an output axis. Write \(P_i=x_i y_i^T\), \(E=\langle P_i\rangle\), \(Z=(z_i)\), and let \(S\) be the span of the output slices. Every \(P_i\) is independent of the other products in every run. Direct enumeration found no other rank-one matrix in \(E\). It suffices to work inside the original factor spans, since projecting each factor back preserves the target, fixes \(E\) and cannot increase the quotient dimension.

A strict answer gives a space \(D\) spanned by rank-one products containing \(S\), of dimension at most \(k-1\). Define \(h=\dim((D+E)/E)\). Extend \(D\) to dimension \(k-1\) by adding old products as necessary. This preserves \(h\) and all previously present old pairs. Put every old product in \(D\) into the basis first. Let \(B\) index those **absent** from \(D\), with \(b=|B|\). The remaining basis uses \(b-1\) new products. Modulo the retained units, the part of \(D\) in \(E\) has dimension \(b-1-h\) and contains the rows of \(Z_B\). Thus

\[
b-\operatorname{rank}(Z_B)\ge h+1.
\]

Every index in \(B\) must participate in a dependency of \(Z_B\), since a coloop would put the corresponding unit into the projected slice span and therefore into \(D\). The prototype checks every subset of the original indices. It removes subsets of the isolated blocks justified below. On the first two rows this leaves minimum sizes 8, 10 and 11 for \(h=2,3,4\). The minimum for \(h\ge4\) is at least 11 everywhere it exists, since the nullity condition only strengthens. Hence even for the unsearched quotient dimensions at least eleven old pairs have to disappear.

For \(h=0\) the nonzero \(z_i\) force every original unit. For \(h>0\), write each rank-one atom as a remainder \(q\) and an old coefficient mask. Remainders are exact binary matrices, with a hash used only for indexing. Two basis atoms with the same remainder and a common left or right factor would sum to a rank-one old unit, contradicting independence from the retained basis. The **capacity** of a class is the maximum size of a subset with all left factors distinct and all right factors distinct. This is computed within every class. A class is called multi here when its capacity is at least two, regardless of which products an answer would use.

* For \(h=1\) the sole class must be multi. For \(h=2\) there are three available labels. Two independent multi labels determine the plane outright. If only one label is multi, both other labels must occur in a minimal answer. A lone outside atom would have zero output, reducing the case to \(h=1\). The program joins every pair of capacity-one classes differing by that multi label when the capacity budget permits. Three capacity-one classes alone cannot suffice.
* For \(h=3\) the program first considers every space generated by three independent multi labels. It selects the first independent basis in the sorted list, and looks up all four remaining labels. For the other cases let \(T\) be the span of **all** multi labels in the space and \(r=\dim T\). With \(r=0\) at most seven products are available. Every remaining deleted set requires at least nine.
* For \(r=1,2\), let \(L\) span all dictionary columns over \(T\), projected onto \(B\) and retaining the quotient labels. Let \(c\) be the sum of capacities over nonzero labels of \(T\). The number of outside products is at least
\[
\max\{b-1-c,\;\dim(L+S_B)-\dim L+3-r\}.
\]
Here \(S_B\) denotes the projected target with zero quotient labels. The second term follows because the missing target dimensions have zero image modulo \(T\), while the outside atoms must also generate \(3-r\) independent images. Take the minimum over eligible \(B\). If it exceeds \(8-2^r\) there are too few outside labels. The minimum checked in each surviving line case was at least five and in each surviving plane case at least two. The executable asserts both conditions.
* Outside a plane the four possible labels form one coset. Among any three labels some pair differs by the first chosen plane generator. For a required count of two the search also tries the other two differences. Outside a line the six labels form three pairs differing by its generator. At least five occupied labels imply two complete pairs. These determine the full space. The same plane deficit bound is applied to each complete pair together with the line. All joins include labels with several possible atoms but capacity one. No one representative is imposed on the final subset search.

For a fixed quotient space the solver eliminates quotient labels and ORs the supports of the resulting old mask directions. This union must contain \(B\) because all output masks are nonzero. On each eligible \(B\), it asks whether the available projected columns span all target slices. If their rank is at most \(b-1\), Gaussian elimination recovers output masks and restores the retained coordinates. Otherwise an independent set larger than budget must lose a member. If a smaller combination produces a deleted unit it too must lose a member. Branching on the first omitted member while forcing the previous ones visits every admissible subset. A witness is checked in the original coordinates by the Python driver on the 144 window basis pairs and on the 144 parent basis pairs before being accepted.

## Projection certificates

For an isolated block \(J\), the exterior indices are partitioned into two sets. The left factors in the first set span a space disjoint from the block's left span. The analogous condition holds on the right for the second set. Linear projections can therefore preserve the block and kill every exterior old product. If \(B\subseteq J\), every exterior old product lies in the chosen basis of \(D\). After projection at most \(|J|-1\) products remain for the block, impossible by the next argument. Python independently rechecks the span intersections and all contractions in the 23 recorded certificates using the raw masks.

Each nine-term block has dimensions \(4,4,4\) and all 15 nonzero contractions in each mode have rank four. In an eight-product representation the evaluation words in each mode must have weight at least four. Fewer than eight terms cannot meet the total weight 60. With eight nonzero factor columns the weights over the 15 nonzero functionals sum to 64 and their squared sum is at least \(8\cdot8+8\cdot7\cdot4=288\) by counting coincident ones on ordered pairs of columns. Writing \(w=4+e\) gives \(\sum e=4\) and \(\sum e^2\ge16\). Hence the weights are one 8 and fourteen 4s in each mode. Choose all-ones evaluations in both input modes. The output is zero since every output evaluation has even weight, contradicting nonsingularity.

Row 2 also has an eight-term block whose contraction ranks in each mode are five 3s and ten 4s. The total is 55, forcing at least seven products. With seven products the weight budget is 56. The squared sum is at most \(5\cdot9+10\cdot16+9=214\), below the required \(7\cdot8+7\cdot6\cdot4=224\).

**Direct proof for row 8.** In orientation 2 the nine-term block has local index mask 8176 and the six exterior terms have mask 24591. Their output vectors are independent modulo the four-dimensional block output span, since the total output rank is 10. Consequently the six independent exterior old products themselves lie in \(S\). Any product basis for a space containing \(S\) can be exchanged to include all six. Projecting them away still leaves the rank-nine block, forcing at least \(6+9=15\) products. The original decomposition attains 15.

## Controls and replay

`fixtures.json` records two synthetic witnesses in the original masks, of quotient dimensions two and three. The two-pivot witness uses all three nonzero labels. The Python check verifies both reductions on all 144 basis pairs. These positive controls are separate from the competition windows.

Run the following from `tandem_39_40` in PowerShell 7. Each invocation is independent, releases the member lane on exit, and requires the guard. Use the same compiler for byte-for-byte binary hashes. Wall times and sampled working sets can vary. The largest sampled working set among the final search children was under 52 MB. The final compiler run sampled under 155 MB. The guard job sets a separate per-process commitment cap.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PWD 'exchange'
python -I -B guard.py exchange/driver.py build
python -I -B guard.py exchange/driver.py test
python -I -B guard.py exchange/driver.py one 0 1 2 3 4 5 6 7 8 9
python -I -B guard.py exchange/driver.py two 0 1 2 3 4 5 6 7 8 9
python -I -B guard.py exchange/driver.py three 0 1
python -I -B guard.py exchange/driver.py sparse 0
python -I -B guard.py exchange/driver.py sparse 1
python -I -B guard.py exchange/driver.py three 2 3
python -I -B guard.py exchange/driver.py sparse 2
python -I -B guard.py exchange/driver.py sparse 3
python -I -B guard.py exchange/driver.py three 4 5 6
python -I -B guard.py exchange/driver.py sparse 4
python -I -B guard.py exchange/driver.py sparse 5
python -I -B guard.py exchange/driver.py sparse 6
python -I -B guard.py exchange/driver.py three 7 8 9
python -I -B guard.py exchange/driver.py sparse 7
python -I -B guard.py exchange/driver.py sparse 8 9
python -I -B guard.py exchange/driver.py summary
python -I -B guard.py exchange/driver.py clean
~~~

The prototype is specialized to these inputs. It checks bounds and structural premises by assertions. A failed assertion, timeout or unsupported input yields no exclusion. All work used the shared CPU guard with GPU visibility disabled. No candidate binary circuit was opened or generated, and no competition verifier or upload was used.
