<!-- SPDX-License-Identifier: Apache-2.0 -->
# R39 · Joint compatibility of binary factors

**VERIFIED isolated. Both 9 × 9 × 10 targets have binary tensor rank 18. All ten windows have rank exactly their supplied length.** In file order the ranks are 18, 18, 18, 17, 17, 17, 16, 16, 15, 15. No witness of length 17 exists for either priority target.

| Line in `open18.jsonl` | Original mask | Core rank | Original rank | Parity p | Pool | Subsets after XOR | Profiles after ranks | B,C pairs replayed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1237235764881 | 18 | 18 | 257 | 24 | 780 | 15 | 9,263 |
| 2 | 94477460480 | 18 | 18 | 418 | 24 | 604 | 15 | 4,111 |
| 3 | 137980018084 | 17 | 18 | 0 | 15 | 435 | 15 | 3,375 |
| 4 | 8573423679 | 17 | 17 | 48 | 23 | 435 | 15 | 9,263 |
| 5 | 19377659927 | 16 | 17 | 174 | 22 | 435 | 15 | 7,055 |
| 6 | 139387518888 | 16 | 17 | 122 | 22 | 435 | 15 | 4,111 |
| 7 | 17213398544 | 16 | 16 | 38 | 22 | 435 | 15 | 6,319 |
| 8 | 206699483669 | 15 | 16 | 7 | 21 | 435 | 15 | 9,263 |
| 9 | 1099595483282 | 15 | 15 | 86 | 21 | 435 | 15 | 10,735 |
| 10 | 1374922213731 | 15 | 15 | 0 | 21 | 435 | 15 | 3,375 |

Parity and pool use the recorded compressed A basis. Subset counts include mandatory columns. On line 3 the columns from parity onward describe the high block after the split below.

## Proof

The reference products give the upper bounds. Projecting each mode onto its reference span preserves the tensor. On lines 3, 5, 6 and 8 one reference term is independent of the others on two axes. A functional on the first axis isolates this term, so a competing formula has some active factor there. Project along that factor onto the functional's kernel, killing one competing term. Project the second axis along the isolated reference factor, killing the original term and preserving the remainder injectively. Thus each peel costs exactly one product.

**First factors.** For a core of length $r+1$ test length $r$. Pad any shorter formula with nonzero A masks and zero BC matrices. The weight $w_x$ counts A masks active under $x$, so $w_x\ge\rho_x=\mathrm{rank}(M_x)$ for the contracted matrix $M_x$. For each possible total XOR $p$, round $\rho_x$ up to $L_x$ of parity $p\cdot x$. With $H=2^{\dim A-1}$, $s=rH-\sum L$, $q=\widehat L$ (unnormalized), the R38 inequalities give

$$
|Hm_u+q_u|\le s,\qquad
2H+q_u+q_v+q_{u+v}\le s\quad(u\ne v\text{ present}).
$$

The first follows from the Walsh coefficients of $w-L\ge0$. The second counts activations in the common kernel of the two factors. Remove a column when the sum of its capacity and all compatible capacities falls below $r$. In each direct test one parity survives and every remaining multiplicity is at most one. Exhaustive subsets satisfying the total XOR and every slice rank leave 15 profiles.

**Joint contradiction.** For each surviving profile the certificate gives a selected mask $a$ and tight active slices $x$, where $a\cdot x=1$ and $w_x=\rho_x$. Here both lists of active B and C factors must be independent. The same product $bc^\top$ must occur in every such slice. Thus $c$ belongs to each row space, and any $y$ with $y^\top M_x=c^\top$ satisfies $y^\top b=1$ by uniqueness of the coefficients in the active C basis. Enumerate all nonzero $c$ in the first row space. Each either leaves a later row space or yields inconsistent linear equations on $b$. This refutes the profile. Independent replay enumerates both factors in the first column and row spaces, checking $\mathrm{rank}(M_x+bc^\top)=\rho_x-1$ directly. None of the 66,870 pairs tested across 150 profiles survives.

**Line 3.** After one peel, the core splits into low and high four-bit blocks $U,V$ on all axes. Their nonzero slice ranks are five 3s and ten 4s for $U$, and fifteen 4s for $V$. Suppose a 16-product formula contains a mixed A mask $(u,v)$ with both parts nonzero. Its high projections span dimension four since every nonzero high slice is nonzero. Choose another mask $(u',v')$ with $v,v'$ independent. On their 64-point common kernel each low input has four high solutions, with at most eight points having high input zero since $u\ne0$. Slice ranks sum to at least $4(55)+4(64-8)=444$ and are odd on 20 points. A linear parity on this kernel is odd on zero or 32 points, forcing at least 12 extra activations. This requires at least **456**, exceeding the remaining 14 masks' capacity of **448**. The replay checks every one of the 50,400 ordered pairs.

Every A mask is therefore pure, so restrictions to $U,V$ use disjoint terms even for arbitrary B and C. On $U$ parity raises the required sum from 55 to at least $55+\min(5,8-5)=58>7\cdot8$. On $V$ the direct test excludes eight products. Thus the core needs at least $8+9=17$. No general direct-sum additivity is assumed.

## Replay and scope

From `tandem_39_40` in PowerShell, with the supplied guard unchanged, run each check separately.

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PWD 'profiles'
python -I -B guard.py profiles/proof.py
python -I -B guard.py profiles/replay.py
```

[proof.py](proof.py) regenerates [proof.json](proof.json) in memory and checks it byte for byte. Passing `--write` explicitly replaces that file. [replay.py](replay.py) rechecks the supplied masks, cuts, bases, all parity pools using direct counts, all size-$r$ subsets of each final pool, and the listed tight-slice contradictions without importing the first program. Both checks use only Python's standard library inside the guard.

- [R38 input](../../dimension_38/results/open18.jsonl) SHA-256 `d7618373af4a8790c3d2cc278523f9fa4d7c56627f95a8c6ae9735b63920034f`
- Certificate SHA-256 `d60daf53bf372719c533b66eeace7425ccaace7e11a932410864c7dcb2b8bce8`

**Scope.** Exact equality over $\mathbb F_2$ for the ten supplied tensors, permitting arbitrary factors, repetitions and nonsymmetric formulas. The only input dependency is the pinned file of original masks. Parent formula provenance, larger windows, whole multipliers and circuit costs are outside this result. No build, verifier or upload.

