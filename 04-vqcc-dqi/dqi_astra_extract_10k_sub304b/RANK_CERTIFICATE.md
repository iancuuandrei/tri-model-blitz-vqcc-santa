# Fixed-span lower bound for the aligned half-step

The 166-AND kernel is shortest within a particular 168-dimensional space of binary products of input linear forms. This certificate admits 203 different rank-one products per site. It allows arbitrary output recombination, including changes to the three subproducts used by the source. It leaves larger or different spans, nonlinear inputs to later gates, and a different recurrence open.

## One paired multiplication

Let F be GF(4096) in the benchmark basis. The target tensor maps two field elements x and y to the two outputs xy and xy². Identify an admissible product of two binary linear forms with its rank-one 12 by 12 coefficient matrix. The input of rank_window.py is the source file minor_constraints_22181.json. All matrix operations below are over the binary field.

The 77 matrices in the file span a space V of dimension 63. Independent completion enumerates all 4,095 possible nonzero left forms. For each it reduces the twelve products with the right basis vectors modulo V, then solves for the nullspace. Exactly 77 nonzero products survive. The script compares the entire set and verifies all 144 input basis pairs of the target.

The relation space has dimension 14. Let r_i be row i of its basis matrix and w_i the supplied 24-bit target column. The script verifies that this basis has full rank and annihilates the 77 input matrices. Every possible output assignment is therefore of the form w_i + r_i X for a 14 by 24 matrix X. For the set I of omitted products, simultaneous omission is feasible exactly when the selected rows of r and of [r | w] have the same rank.

Of these rows, 56 use only bit positions 0, 2, 5, 6, 7 and 11 of r. Call these the first group. At most six members of this group may be omitted. Otherwise some seven omitted members would have a nonempty XOR-zero subset in r and therefore in [r | w]. Splitting at three and four members enumerates every possible such dependency. The eight distinct dependencies each have r-rank three and higher augmented rank. None permits simultaneous omission.

The other 21 augmented rows have rank 17. Eliminate them from every sum of up to three first-group rows. Two equal remainders give a dependency with at most six first-group members. Adding every vector in the four-dimensional dependency space of the other 21 rows makes this enumeration complete. Include dependencies with zero first-group members. The 127 distinct nonempty dependencies reduce to just one whose support permits simultaneous omission. Its zero-based row indices are 7, 9, 11, 29, 35, 38, 45, 57, 62 and 68.

Sixteen omitted rows would imply at least two independent augmented dependencies on them because the dimension of r is 14. Only one consistent dependency exists, giving an upper bound of 15 omissions. The existing 62-term witness attains the bound and is verified independently on all 144 basis pairs. Thus the exact minimum within V is 77 − 15 = 62.

## Adding any one independent direction to V

The same minimum of 62 holds in every space V + span(h), for arbitrary binary 12 by 12 h. The result here strengthens the paired-product bound. It does not impose a corresponding one-direction condition on the complete half-step.

The C++ scan enumerates all 4,095² = 16,769,025 nonzero binary rank-one matrices and reduces each modulo the 63-dimensional V. A full 81-bit residual identifies each coset exactly. The zero class comprises the 77 old products. The scan found 16,200,576 singleton classes and 274,651 nonzero classes of size at least two. A class with no rank-one product cannot help. In a one-direction extension only one nonzero class is available. The XOR of the output columns assigned to its members must vanish, since the target lies in V. This immediately excludes a singleton.

For 274,596 of the other classes there is a matrix t such that adding t to every member produces only old rank-one products or zero. The change to the whole tensor is zero by the XOR condition. For size two, testing whether the difference is a sum of two old products is equivalent. This leaves 28 classes of size 12, 24 of size 14 and three of size 28.

For each remaining class the certificate partitions the matrix dictionary into one or two local groups and untouched first-group products. Each local group has a coordinate basis in matrix space. Denote the 21 second-group products by S. They span dimension 13.

* For class sizes 12 and 28 the new products enlarge S to dimension 14. The other 56 products remain separate.
* For class size 14 the new products enlarge a seven-product subset of the first group to dimension eight. S remains a second local group of dimension 13. There are 49 untouched products.

Within each enlarged group every pairwise difference of new products belongs to the old local span, which the script checks directly. Thus the complete new contribution can be reexpressed with old local products, leaving all coefficients outside the group unchanged. This establishes that a feasible solution is described by the original w + r X equations except that the resulting local tensor may also be synthesized in the enlarged local dictionary.

Only the six parameter rows from the first group contribute to these local tensors. The other eight parameters have no support on the untouched first-group products and their contributions vanish in each local tensor. In local coordinates write the group tensor as B + A X₆, where A has six columns and B has 24. A selected product span H of codimension q in this group imposes q equations. Every normal y to H contributes the augmented row (yA, yB). The following two checks bound the total number of independent savings.

1. The map y ↦ (yA, yB) loses at most one dimension on the normals of an achievable enlarged H. The script tests all 4,829 two-dimensional subspaces of the respective nullspaces across the 55 classes. For each such plane it forms the largest candidate span using every product annihilated by both normals. Even this span plus the six columns of A misses a column of B. For unenlarged S the analogous test rules out every single nonzero null normal. In the two-group case the two augmented equation spaces have zero intersection, checked by rank.
2. Any compatible subset of z omitted untouched products has independent r rows and z ≤ 6 by the first-group test. Its augmented span intersects the sum of the local equation spaces in dimension at most one. To verify this, project the untouched equations modulo that sum. Meet-in-the-middle enumeration of all subsets of size at most six with independent r rows finds no nonempty zero projection of weight below five. Two independent relations supported on the same six or fewer rows are impossible, since among two relations and their XOR one has weight at most four.

Let q be the sum of the local codimensions. The full consistent system of augmented equations has rank at most six, while the two checks give rank at least z + q − 2. Hence z + q ≤ 8. In either partition, the untouched count plus the local dimensions is 70. At least 70 − 8 = 62 products are necessary. The witness already gives 62.

## Cross multiplication

The cross term uses the explicit 42-product tower tensor from field_tensor.multiplication_tensor. In the aligned kernel these terms are supplied directly, separately from the top-level dispatch for a default multiplication. rank_half.py checks the tensor on all 144 basis pairs.

The 42 symmetric matrices are independent. Every binary rank-one matrix in their span has the form aaᵀ. Enumeration of the 4,095 nonzero a finds exactly 49 possibilities. The seven extra matrices have disjoint six-term expansions covering all 42 basis matrices. This gives seven independent dependencies of size seven. On each support the original six output columns and the extra zero are distinct. Adding a common vector to a whole support can set at most one column to zero. At least 42 products are therefore necessary within this cross span W.

## Combining the three blocks

In the local coordinates from aligned_wronskian.geometry, write the head square root as (x,y) and the other input as (u,v). The two diagonal blocks use the paired products (xu,x²u) and (yv,y²v). Transposition of the input factors preserves the preceding certificate. The third block computes (x+y)²(ku+v) for public nonzero k in F. The three changes of output coordinates are each injective on the corresponding subproduct. rank_half.py verifies nonzero coefficients, the input basis determinants and k at all 198 scheduled sites.

In the 24 by 24 coefficient matrix of any linear combination, each off-diagonal block is an invertible linear change of coordinates of the same element of W. No diagonal term has such a block. This proves that the three transported spaces have direct sum dimension 63 + 63 + 42.

Consider any rank-one matrix in this sum. If both off-diagonal blocks vanish, the matrix can occupy only one diagonal block. Otherwise each off-diagonal block has rank one. The underlying W element also has rank one, as both coordinate changes are invertible. This identifies the corresponding full cross product uniquely. Indeed the two nonzero off-diagonal binary outer products uniquely determine the two left and two right factor halves. Hence no new rank-one direction can mix a diagonal contribution into the cross term.

The full dictionary has 77 + 77 + 49 = 203 products. Output recombination cannot move required coefficients between the three independent matrix spaces. Since each output embedding is injective, a linear left inverse would convert any shorter block decomposition into a shorter decomposition for its own original tensor. The exact minimum within this sum is therefore 62 + 62 + 42 = 166.

## Reproduction and scope

The source archive includes rank_window.py and the numerical source witnesses. The evidence archive carries rank_half.py, test_schedule.py, the small JSON results and the profile logs. Copy these additional scripts to the driver directory after the build. Run Windows Python with -B for rank_window.py and rank_half.py. The optional hoist test uses the generated profile0 control source next to stack and runs under bash scope.sh. The certificate uses the paired tensor's published square contract throughout.

The bound applies only to the specified matrix space at a single aligned step. It does not bound the cost of a new joint recurrence across steps, an arbitrary multiplicative circuit, or the minimum for all possible bases and evaluation sets.

For the one-direction extension certificate, put cosets.cpp, extension_search.py, coset_local.py and rank_neighbors.py from the evidence archive in the same driver directory. Run the following in a fresh build directory after rank_window.py. The scan uses a single native thread. Its exact residual table needs about 269 MB.

~~~powershell
g++ -std=c++20 -O3 -march=native -static cosets.cpp -o tmp/cosets.exe
python -B extension_search.py
python -B rank_neighbors.py
~~~
