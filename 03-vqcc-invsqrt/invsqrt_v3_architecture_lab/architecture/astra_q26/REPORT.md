# q26 restore lane

## Result

No 6 to 10 product reversible restoration was found. The prior checkpoint contained a factual error: the 65 unreachable encodings do not invalidate the four-product lower bound. That bound uses 510 pairs of legal x values and all 17 non-target live wires at the cut, not only the eight proposed address bits. For each of 255 nonzero displacements in an 8-dimensional subspace, the witness gives two legal pairs with identical displacement on the other live wires and opposite required displacement on q26. Three products expose at most six independent affine operand forms. A nonzero common null direction remains, and the two pairs require incompatible q26 changes. This proves at least four products for a separately restored q26 from the original full live state. It does not prove a 6-product lower bound, or rule out integrating the computation with MAIN.

## Bounded extension search on eight inputs

At cut 11423, q26 is a partial truth function of q15..q21 and q34 on 191 of 256 address assignments. All 191 values were checked by bit-sliced simulation over every legal x. The remaining 65 addresses are don't-cares for a standalone 8-input function.

`search_extensions.py` runs exact Quine-McCluskey SOP and POS minimization on this partial function using SymPy. The best two-level SOP found has 26 cubes and 141 literals. Its POS has 28 clauses and 151 literals. Every legal table value is checked against the generated expressions. These are exact minimized two-level forms under this encoding. They are not minimum reversible circuits, and their size is far above a useful 6 to 10 Toffoli restoration. This bounded family therefore offers no candidate.

The earlier direct ANF with zero assigned at each don't-care has 189 monomials and degree 8. This was an arbitrary extension and should not be used as evidence about the minimum.

## Cost and scope

There are 3,239 operations where key13 does not touch q26. A 37th physical qubit lowers each of 12 central reverse MAIN rows from 10.25 to 9.5 expected products, a gross saving of 9 products. It increases the whole expected score from 59,869.13 to 61,115.92. A Q36 q26-based solution must account for its restoration and phase debt before claiming savings.

The four-product lower bound for isolated q26 restoration implies at most 7.25 products saved from the original 10.25-per-row plan if four products are spent recreating it. This is only an optimistic ceiling. A candidate also has to restore the full state and phases, fit Q36, and avoid additional costs. No full-circuit candidate was emitted.

## Reproduction

Run from the scratch workspace root:

```powershell
& 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -B .\architecture\astra_q26\analyze_support.py
& 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -B .\architecture\astra_q26\search_extensions.py
python -B .\check_witness.py
```

`analyze_support.py` verifies the frozen KMX SHA and the q26 address support over the full domain. `search_extensions.py` is limited to 8-variable, two-level SOP/POS extensions. `check_witness.py` verifies all 510 legal witness pairs with three fixed measurement histories.

## Evidence

- Baseline KMB SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`
- Baseline KMX SHA-256 `4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905`
- q26 cut 11423, address support 191/256, 1,537,196 ones over legal x
- Four-product lower bound from 510 legal pairs, 255 displacements and all other original live coordinates. Source data: `../public/compare/q26_witness.json`
- Best bounded two-level eight-input cover: 26 SOP cubes / 141 literals, or 28 POS clauses / 151 literals. Source data: `extension_search.json`
- No net full-circuit score: no candidate emitted.
