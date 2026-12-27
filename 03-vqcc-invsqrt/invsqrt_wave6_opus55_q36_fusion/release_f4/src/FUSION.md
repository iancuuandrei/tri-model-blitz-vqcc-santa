# Fusion revision (wave 6, Q = 36)

Base: release `source.zip` of invsqrt_astra_64960_to_sub57k (SHA-256 1f32317a1ddb...; KMB c66b94cb...,
vqk 64,330.43). Four program changes, each checked by an all-x vqk screen, then the whole circuit by
`check.sh all` (official kickmix KMB round trip, vqk on the KMB, qhdl_alloutcome) and `branches.py`:

| Step | Change | Expected Toffolis | vqk (1 shot per x, 2 threads) |
|---|---|---:|---:|
| base | sibling release | 1,549.50 | 64,330.43 |
| 1 | BM head: `w23` has 4 ANDs with 2 internal products, so it costs 4 instead of 6 with the two free temporaries, forward and undo | 1,545.49 | 64,186.09 |
| 2 | END recode: the same `w23` through `via` in place of `nested` (the clifford rewrite that saved 1 inside `nested` is lost) | 1,544.49 | 64,149.95 |
| 3 | END recode: v3 is measured before the next digit, which is the 2-AND program `w24b` of (v6, v5, v4, r23, z); v3's wire is its temporary | 1,542.50 | 64,078.47 |
| 4 | RECOVER: carry = f0 XOR x5 AND (f0 XOR f1); f0 (4 ANDs) goes straight into the zero target and the 4-AND difference `res_d` sits on a measured temporary (12 -> 9) | 1,539.51 | **63,970.63** |

Margin 53,630,208 units and the 33 rotation angles are unchanged (no arithmetic change). Environment
switches restore the parent forms: `END_W23=nested`, `END_W24=late`, `RES_MODE=cofactors`.
