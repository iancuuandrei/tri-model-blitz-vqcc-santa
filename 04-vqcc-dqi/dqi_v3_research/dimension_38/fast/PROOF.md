<!-- SPDX-License-Identifier: Apache-2.0 -->
# R38 exact reduction with at most two missing flattening dimensions

## Contract

`fast38(input, k, out)` works over the binary field. For a list of
$k$ pure tensors, let $D$ be the largest of the three **actual tensor
flattening ranks**. For 1 through 14 terms and $D \ge k-2$, the solver
returns the minimum number of terms when this is smaller than $k$, and
`PROVED` otherwise. This includes the requested range 10 through 14.
All three masks may use any bits of a 64-bit unsigned integer. The output
buffer must have room for the result and may coincide with the input.
Only a verified positive-length witness writes to this buffer.

A lower-dimensional instance can return `UNKNOWN`. Any actual reduction
or exclusion there remains valid. Null pointers and lengths outside
1 through 14 are unsupported. A zero factor contributes the zero tensor
and can be discarded. A witness of length zero is valid.

## Why the fast exits are exact

Write the active tensor as a sum of $n$ terms
$x_i \otimes y_i \otimes z_i$. A term is isolated on an axis if its factor is
outside the span of the other factors on that axis. In a basis of
original columns, these are exactly the pivot columns which occur in
no dependent column expansion.

**Peeling.** Suppose a term is isolated on two axes, say x and y.
Removing it gives a tensor R. The rank drops by exactly one. Indeed,
contracting x against the functional that selects this term gives
$y_i \otimes z_i$, with $z_i \ne 0$. Every decomposition must therefore use
some y factor outside the y span of R. Project x onto the remaining
x span while killing $x_i$, and y onto the remaining y span while
killing that decomposition's outside y factor. Together these maps
fix R and remove at least one summand from that decomposition. This
proves the lower bound. Adding the original term proves the upper
bound. Isolation persists under other deletions, so simultaneous
peeling is sound. A flattening rank falls by at most one per deletion.

**Product dependencies.** Pick z of largest factor rank $d$.
All flattening ranks are bounded above by the corresponding factor
ranks. If $d < n-2$, this instance is outside the required domain.
Choose actual column bases on x and y. Put $P_i=x_i y_i^T$, viewed
as columns of one matrix P. Each row of P is the bitwise intersection
of an x and a y row support. If every index is isolated on x or y,
each coordinate unit occurs among these intersections because all
other factors are nonzero. Otherwise the solver computes the row rank
by elimination.

If P has dependent columns, let $R_j$ be the reduced row with pivot j.
Then $P_i = \sum_j R_j[i] P_j$. Therefore the new factor on j is
$\sum_i R_j[i] z_i$, and zero weights can be omitted. This is an exact
reduction. When $d=n$, the rank of P is already the z flattening
rank, so this reduction is optimal. Otherwise the solver runs again on
the shorter expression. The true tensor is unchanged and the required
deficit bound persists. In the requested domain at most two terms can
be saved.

If P has independent columns, the map $t \mapsto P(t)=\sum_i t_i P_i$ is
injective. The z slice space S is its image of the row space of the
z factor matrix Z. Thus **the true maximum flattening rank is d**.
For $d=n$ this proves optimality. Neither a large raw factor rank
alone nor a single choice of a dependent product basis justifies an
exclusion.

## Enumerating the slices

In the pivot coordinates of x, each x pivot column is a unit.
Call the pivot positions B and the remaining positions E. Rebuild the
z basis processing E first. Each free coordinate corresponds to a
pivot of Z. Toggling it adds its full row of Z in these coordinates,
with a single 1 among z pivots. A z pivot in B cannot change any E
position, because every E column was expressed before that pivot.

For a fixed setting of the z pivots in E, the contribution of E to
row i of $P(t)$ is a known value $b_i$. Gray code updates these
values when moving to the next setting. For the common pivots in B
the two possible rows are $b_i$ and $b_i + y_i$. After these
choices the remaining B positions are forced by t. This generates
every feasible t once before pruning. Appending rows never reduces
matrix rank, so the search immediately rejects a branch when a partial
matrix exceeds rank one for $d=n-1$, or rank two for $d=n-2$.

The online factorization stores two independent row values u, v and
their coefficient columns a, b. The only possible further row values
of a rank-two matrix are 0, u, v and $u+v$. Slice directions t
themselves can be used for all independence tests by injectivity.

## Why one common outside matrix suffices

The tensor has rank at most r exactly when S lies in the span of at
most r rank-one matrices. In one direction take the matrix parts of
the decomposition. In the other, express each z slice in this span
and collect the coefficients as z factors. Projecting to the original
factor spans preserves the tensor, so compressed coordinates suffice
even if a hypothetical decomposition used larger ambient spaces.

Let A be the span of all rank-one matrices in S and $g=d-\dim A$.
If $g=0$ a rank-d basis has been found. If $g>0$, rank d is
impossible. This settles $d=n-1$.

For $d=n-2$ it remains to test rank $d+1$. Any successful span
must have dimension $d+1$, so over the binary field all its rank-one
matrices outside S belong to **one** nonzero class modulo S. Let p be
the smallest packed rank-one matrix in this class. Together, A and
all differences $p+q$ to other rank-one matrices in this class must
span S. Indeed, any expression for a slice uses an even number of
outside summands. Adding p to each of those summands leaves the slice
unchanged and puts each difference in S. Differences of rank one
already belong to A. All other nonzero differences have rank two.

Every rank-two matrix $a u^T + b v^T$ has exactly three unordered
binary two-product decompositions. The two left factors must form a
basis of its column space, which has just three nonzero vectors
$a,b,a+b$. Each unordered basis determines the right factors uniquely.

| First product | Second product |
| --- | --- |
| $a u^T$ | $b v^T$ |
| $(a+b) u^T$ | $b (u+v)^T$ |
| $(a+b) v^T$ | $a (u+v)^T$ |

For each split store only its smaller endpoint as anchor and group
equal anchors. The least p of a successful class retains **all** its
necessary differences, even if p was absent from the input. Conversely
a group spanning S together with A gives a decomposition using the
core basis, p and g partners. If p were inside S, every partner
would also be in S and the group would contribute nothing beyond A. For $g=1$ a single
independent difference suffices and sorting is skipped.

Three cheap rejection tests follow. Choose g partner differences
independent modulo A. Their pair sums and the differences themselves
give $g(g+1)/2$ distinct rank-two slices. Among the $g+1$ endpoints
no two can have a common left or right factor, or the corresponding
difference would be in A. Hence each axis must have at least $g+1$
nonzero vectors. Finally A together with all rank-two slices must
span S. Failure of any one condition precludes a solution.

## Witness and resource bounds

Let L contain as rows the d chosen directions, with the core first.
Row reduction gives $L'=C L$ with an identity on the pivot columns J.
Since L spans the row space of Z, $Z=Z[:,J]L'=Z[:,J]C L$.
Thus the z weights of the chosen matrices are the columns of
$Z[:,J]C$. In the extra-dimension case each noncore direction uses
the partner and the common p. The weight of p is the XOR of their
weights. The weights on the independent directions are independent,
so this XOR is nonzero. Compressed factors expand by XOR of original
pivot masks. Before publishing, the solver independently recomputes
the XOR difference on every input basis pair, including any bit used
only by the candidate, and checks all output factors are nonzero.

There are at most $2^d$ slice assignments in a search and no loop
over ambient factor pairs. In the rank-two branch $d \le 12$, so at
most 4,095 nonzero slices and 12,285 split records are possible.
The split buffer occupies 147,420 bytes on the tested compiler.
The recursion depth is at most 14. Grouping takes $O(m\log m)$
comparisons for m split records. The solver has no heap-backed
containers, mutable global state, search budgets or external solvers.

## Replay and evidence

Use the following from the round directory. Only the local test driver
builds an executable. It uses a temporary subdirectory of `fast` and
writes compiler flags, hashes and measurements to `fast/verified.json`.

~~~powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=$env:TMP=Join-Path $PWD 'fast'
python -I -B guard.py fast/check.py
~~~

* The independent breadth-first search visits all 262,144 binary
  2 by 3 by 3 tensors using 147 one-term moves. For each nonzero tensor
  the test takes the nonzero elementary input cells as the initial
  expression, computes the three flattening ranks directly and checks
  the exact verdict whenever the deficit is at most two. It checks every
  other returned exclusion or witness too. This covers one starting
  expression per nonzero tensor.
* Selected oracle cases receive extra independent diagonal terms,
  dense injective embeddings into 24, 24 and 60 bits, axis permutations
  and term shuffles. These transformations preserve the expected
  rank after adding the diagonal contribution.
* A length-$l$ simplex consists of $l-1$ diagonal units and their
  all-ones vector on each axis. Its nonzero slices are even subsets.
  Every proper subset of the l columns is independent. The full
  subset, when allowed, gives $I+J$ of rank at least $l-2$.
  For the lengths used, no slice has rank one. Splitting one term
  exercises a full-gap positive. Two disjoint simplices need different
  anchors, since rank-two slices and both their factors stay in just
  one block. The suite also includes misleading factor ranks, exact
  cancellations, both rank-one deficits, aliasing and output sentinels.
* The dense tests use one or two binary matrix pencils with all three
  nonzero slices invertible and fill remaining columns freely. A single
  pencil admits three products in place of four. Two pencils leave
  gap four but only three possible nonzero left factors. The rank-two
  slice counts are $4095 - 3(2^5-1)=4002$ and
  $4095 - 3(2^4-1)=4050$, respectively.
* Timings are local synthetic samples with distinct highest product
  cells in a 7 by 7 grid and known maximum flattening rank. The timer
  includes only the solver call and clock overhead. Every shorter
  witness is checked independently. The synthetic timing sample has
  no independent minimality oracle beyond the known flattening lower
  bound. No circuit score, savings or full-corpus coverage follows.
