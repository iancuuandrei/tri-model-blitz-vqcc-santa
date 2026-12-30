# Build 63 changes

The input source is the Apache-2.0 #55 distribution with SHA-256 78150f52e86e1bb5cb3a18d8fab667d700d7fc1b48694cce0aff39761c69f387. The new build keeps the 12 unbiased HMR shift bits, the independent offset, the input distribution, the factor sets, and all test salts.

## Public coordinate choices

chart63.py optimizes the order of the 14 movable extraction factors. The exact dynamic program first maximizes the sum of available rank-one endpoint charts at the ten aligned nodes, then minimizes a linear cost estimate, then breaks ties by label. The first three labels stay fixed. This keeps the original early carry identities and public polynomial. In the converter the same eight irreducible quadratic factors are permuted so the cheaper native shifts occur deeper in the interpolation. The old hardcoded leaf label is replaced by the last selected label. These permutations change the zero sets of intermediate pivots. They do not prove a lower average failure rate or guarantee universal correctness. The diagnostic inputs are never used by the scheduler.

## Terminal transfers

For the C branch of the sequential endpoint, the standard regular even-weight trajectory has a zero second jet. Thus d0 starts at zero when the two controlled additions move Ui into d0. A controlled swap does the transfer and the inverse swap reverses it. Both maps agree on this trajectory. A deliberately singular input with an inconsistent jet is outside this argument.

For the padded branch with a collapsed second head at slot 18, the synthesis denominator at slot 17 vanishes and the returned first head x is zero. Let y be the next first head and k the two words after removing the public padding scale. The required correction sends (0,y,k) to (y+k,k,0). Exchange x,y. Then conjugate the y,k swap by an addition from y into x. These two exchanges preserve the inactive branch exactly. The new extension on x nonzero can differ if the regular return has already failed.

The zero flag for the first 12-bit pass stays live over the last head handoff. Its existing truth value and the 12 derivative bits are enough to repay the second flag. The 21-helper hybrid zero test makes room for that retained bit. The call inventory and raw stage assertions reflect the new schedule.

## Reproduction

The word model checks ordinary ratios and the returned heads independently of the simulator. The panel test computes block transfers from residues modulo the square of the public factor product. Its arithmetic comparison covers the explicit dense expansion only. The build runs the regular component suite and the independent terminal and block tests. The ten historical batches and sampled verification require the Verify switch.
