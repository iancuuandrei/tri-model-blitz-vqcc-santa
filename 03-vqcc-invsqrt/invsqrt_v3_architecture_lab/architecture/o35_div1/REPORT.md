# Q35 `m=6, F1=5` DIV1 Drop-In Replacement (`architecture/o35_div1`)

## 1. Executive Summary

We deliver a self-contained, verified, drop-in reversible replacement [div1_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/div1_opt.py) for `council58/short_div1.build(c=None, retire=False)` at **Q = 35** (`m = 6, F1 = 5`), with zero monkeypatching of shared files and full preservation of all upstream licenses (`LICENSE`, `NOTICE`, `LICENSES/`).

| Metric | Baseline (`short_div1.py`) | Delivered (`div1_opt.py`, `S5b`) | Delta |
|---|---:|---:|---:|
| Qubits (`peak`) | `35` | **`35`** | `0` |
| `DIV1 (retire=True)` fwd + rev | `161.00 + 220.00 = 381.00` | **`161.00 + 192.75 = 353.75`** | **`-27.25` T (`-953.75` Q35 pts)** |
| `DIV1 (retire=False)` fwd + rev | `161.00 + 199.00 = 360.00` | **`161.00 + 176.75 = 337.75`** | **`-22.25` T (`-778.75` Q35 pts)** |
| Static product gates (`retire=True`) | `394` | **`375`** | **`-19`** |
| Clean wires after `DIV1 (retire=True)` | `6` | **`6`** | `0` (exact match) |
| Clean wires after `u5` front (`short_clean`) | `6` | **`6`** | `0` (exact wire list match) |
| Full Q35 `u5` frontend (`NORM..SCALE`) | `809.50` | **`782.25`** | **`-27.25` T (`-953.75` Q35 pts)** |
| Strict Q35 `< 58,000` budget for `P -> U` | `< 95.330817` T | **`< 122.580817` T** | **`+27.25` T headroom** |

**Target exceeded:** The target saving was `> 20` Toffolis; our champion `S5b` achieves **`-27.25` expected Toffolis** (separable from collaborators' `DIV2` and flag lanes), expanding the Q35 `< 58,000` middle-conversion budget from `95.33` T to **`122.58` T** (clearing the `114.75` T threshold noted in `council58/REPORT.md` from `DIV1` savings alone).

All outputs (`D`, `v`, `k`, retained `u & 3` when `retire=False`, 6 clean wires when `retire=True`, full `u5` frontend `P, v, min(k,7)` and phase) and adjoints are verified **exhaustively across all 3,133,452 legal inputs** with independent KMX cost auditing and **exhaustive 3,133,452-input symbolic HMR sign proof** (`residual_signs = 0`).

---

## 2. Strategy Ablation & Selection

We implemented and gate-level verified 7 progressive strategies (`S1`–`S5b`) against `S0_base` (`short_div1.py`) for both `retire=True` and `retire=False` on `Tape`/`Sim` + independent `audit_cost.count`:

### `retire=True` (6 clean wires on exit; includes low-residue restoration)

| Strategy | Description | Peak | Fwd | Rev | Total | Saved vs `S0` | Static | HMRs | KMX ops | CCX / CCZ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_base` | Baseline `council58/short_div1.py` | 35 | 161.00 | 220.00 | 381.00 | +0.00 | 394 | 301 | 6,500 | 381.00 / 0.00 |
| `S1` | Optimal `C=4` pebbling (`L=11, 12`) + `pay2` across DIV1 | 35 | 161.00 | 207.00 | 368.00 | **+13.00** | 395 | 319 | 6,894 | 353.75 / 14.25 |
| `S2` | `S1` + early in-place carries & wire freeing on `j=6, 7, 8` (`r[-5]` freed) | 35 | 161.00 | 198.25 | 359.25 | **+21.75** | 381 | 307 | 6,653 | 345.50 / 13.75 |
| `S3a` | `S2` + bundled `j=7,8` freeing both `r[-4], r[-5]` (`C=5`, `CANDC+CCZ`) | 35 | 161.00 | 197.75 | 358.75 | **+22.25** | 380 | 306 | 6,657 | 345.00 / 13.75 |
| `S3c` | `S2` + bundled `j=7,8` freeing `r[-4]` inside `j=8`, keeping `w1` on `r[-5]` (`C=4`) | 35 | 161.00 | 197.75 | 358.75 | **+22.25** | 380 | 306 | 6,659 | 345.00 / 13.75 |
| `S4` | `S3c` + bundled tail replay (`j=16..18 + retire`, 4 kept carries) | 35 | 161.00 | 193.75 | 354.75 | **+26.25** | 376 | 305 | 6,611 | 341.00 / 13.75 |
| `S5a` | `S4` + 2-AND direct `R^(9)` synthesis (4 kept carries) | 35 | 161.00 | 192.75 | 353.75 | **+27.25** | 375 | 304 | 6,585 | 340.00 / 13.75 |
| **`S5b`** | **`S3c` + 2-AND `R^(9)` + no-update `j=18` + 3 kept carries (selected)** | **35** | **161.00** | **192.75** | **353.75** | **+27.25** | **375** | **304** | **6,570** | **340.00 / 13.75** |

### `retire=False` (4 clean wires + 2 retained low bits `[r[-5], r[-4]] = u & 3`)

| Strategy | Peak | Fwd | Rev | Total | Saved vs `S0` | Static | HMRs | KMX ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_base` | 35 | 161.00 | 199.00 | 360.00 | +0.00 | 373 | 290 | 6,069 |
| `S1` | 35 | 161.00 | 186.00 | 347.00 | **+13.00** | 374 | 308 | 6,534 |
| `S2` | 35 | 161.00 | 177.25 | 338.25 | **+21.75** | 360 | 296 | 6,293 |
| **`S3c` / `S5b`** | **35** | **161.00** | **176.75** | **337.75** | **+22.25** | **359** | **295** | **6,299** |

**Winner (`S5b`):** Achieves the global minimum expected Toffolis (`353.75` for `retire=True`, `337.75` for `retire=False`), fewest static product gates (`375`), fewest HMR measurements among all bundled designs (`304`), and fewest KMX instructions (`6,570`, beating `S5a` by 15 gates with a self-inverse `0`-debt `j=18`).

---

## 3. Mathematical Breakdown of All Five Savings Mechanisms

### 3.1 Optimal `C=4` Pebbling for `L = 11, 12` with `pay2` + `CREDIT` (`-13.00` T in `S1`; `-4.25` T retained on `j=9`)
In `short_div1.py`, `NW.plan(L, 4)` returns `None` above $C(C+1)/2 = 10$, forcing rows `j=7 (L=11)`, `j=8 (L=12)`, and `j=9 (L=11)` to fall back to `NW.hybrid_add` (`20, 22, 20` T instead of narrow checkpointing). Using exact carry-pebbling DP (`analyze_div1.py`), we constructed explicit `C = 4` schedules exploiting `pay2` (saving both 1 repair wire `need - 1` and 1 HMR pair) and `CREDIT` (`BIT_STORE0` cascade):
- `(L=11, C=4)`: checkpoints `{4, 6, 8, 10}`, ghosting `6` before `9..11`, flushing `10` at `8` (`pay2`, `0.50` T), `{6, 8}` jointly at `4` (`1.50 + 0.25 = 1.75` T via `CREDIT(6, g6, g8)`), and `4` at `0` (`1.50` T) → **`15.75` T** (`+3.75` overhead, hitting the exact DP minimum; **`-4.25` T** on `j=9`).
- `(L=12, C=4)`: checkpoints `{4, 7, 9, 11}` → **`17.50` T** (`+4.50` overhead, exact DP minimum).

### 3.2 Early In-Place Carries & Wire Freeing on `j = 6` (`14.0 -> 11.0`, `-3.00` T)
Before `j=6`, `r[-2] = 1` and `r[-1] = 1 ^ s4 ^ s5`. Writing `cin_6 = s6 & ~s5` directly into clean `r[-2]` and `c1(j=6) = (s6 & ~s5) ^ (~s4 & (s6 ^ r[-2]))` directly into clean `r[-1]` eliminates `cin` allocation and forward debt `d6[1]`:
- Forward `j=6`: `r[-2] = s4 ^ (s6 & ~s5)` (1 AND), `r[-1] = s3 ^ s4 ^ s5 ^ c1(j=6)` (1 AND), `w2 = c2(j=6) = MAJ(~s3, s4^s5^s6, r[-1])` (1 AND), `NW.fwd` on `r[0..9]` (9 ANDs) = `12.0` T.
- Reverse `j=6`: `r[-1]` converts to `c1(j=6)` in-place (`0` T), `w2 = c2(j=6)` (`1.0` T), `game_add_opt` on `r[0..9]` (`L=8, C=6` → `10.0` T), then zero-Toffoli `and_erase` of `w2`, `r[-1]`, and `r[-2]` → **`11.0` T** (`-1.0` T *below* forward!).

### 3.3 Early In-Place Carries & Zero-Toffoli Clifford Erasure on `j = 7` (`21.0 -> 13.0`, `-8.00` T)
Before `j=7`, `r[-4] = s6`, `r[-3] = s5`, and `r[-2] = s4 ^ (s6 & ~s5)`.
- Forward `j=7`: `r[-4] = ~s6 & s7` (1 AND), `r[-3] = c1(j=7) = (1 ^ s6 ^ s7) ^ (~s5 & r[-4])` (1 AND), finalize `r[-4] = s5 ^ (s6 & s7)`, `w2 = c2(j=7)` (1 AND), finalize `r[-3] = (~s4) ^ s5 ^ c1(j=7)`, `NW.fwd` on `r[-2..8]` (10 ANDs) = `13.0` T.
- Reverse `j=7`: `r[-4]` is already freed (`free = 6`), `r[-3]` converts to `c1(j=7)` in-place (`0` T), `w2 = c2(j=7)` (`1.0` T, `free = 5`), `game_add_opt` on `r[-2..8]` (`L=9, C=5` → `12.0` T), `and_erase(w2)` (`0` T). Since `r[-2]` is now restored to `s4 ^ (s6 & ~s5)`, we use the exact Clifford identity:
  $$c_1(j=7) = 1 \oplus s_6 \oplus s_7(s_4 \oplus s_5 \oplus r[-2])$$
  to erase `r[-3]` via `HMR + NEG + Z + 3 CZ` in **`0.0` T**! Total `j=7` reverse = **`13.0` T** (`0.00` overhead vs forward).

### 3.4 Bundled `j = 7, 8` Reverse Freeing `r[-4]` Inside `j = 8` (`22.0 -> 15.0`, `-7.00` T)
Let $w_1 = (s_6 \oplus s_7) \land (s_7 \oplus s_8)$. At `j=8`, `r[-5]_after_8 = 1 ^ s5 ^ w1` and `c1(j=8) = 1 ^ s7 ^ w1`:
- Forward `j=8`: compute `w1` onto `r[-5]` (1 AND), `w_c2 = c2(j=8)` (1 AND), `w_c3 = c3(j=8)` (1 AND), `and_erase(w_c2)` using `r[-5]` (`0` T, eliminating both `d8[1]` and `d8[2]`), `NW.fwd` on `r[-3..7]` (10 ANDs) = `13.0` T.
- Reverse `j=7+8` (`Design 8-C`): convert `r[-5]` to `c1(j=8)` (`0` T), compute `w_c2` (`1.0` T), restore `r[-4]` to `s5 ^ (s6 & s7)`, compute `w_c3` (`1.0` T), `and_erase(w_c2)` (`0` T), and **`and_erase(s6, s7, r[-4])` (`0` T) directly inside `j=8`** (since `j=7` reverse immediately frees `r[-4]` anyway), raising `C` to `4` for `r[-3..7]` (`L=9, C=4` → `12.5` T). Then erase `w_c3 = c3(j=8)` using live `r[-5] = w1` via the exact single-`CCZ` identity (`0.5` T, disjoint pivots `(s4, s8, r[-5])`):
  $$c_3(j=8) = \big(s_4 \land (s_5 \oplus s_6 \oplus s_8) \land (1 \oplus s_5 \oplus s_6 \oplus w_1)\big) \oplus 1 \oplus s_5 \oplus s_7 \oplus w_1 \oplus s_4 s_7 \oplus s_4 w_1 \oplus s_5 s_7 \oplus s_5 s_8 \oplus s_6 s_7 \oplus s_6 w_1$$
  followed by `and_erase(w1)` on `r[-5]` (`0` T), entering `j=7` reverse with `free = 6`. Total `j=8` reverse = **`15.0` T** (`-7.0` T vs baseline `22.0` T).

### 3.5 Bundled Tail Replay (`j=16..18 + retire`, `-4.00` T) + 2-AND Direct `R^(9)` Synthesis (`-1.00` T)
1. **2-AND `R^(9)` synthesis (`-1.00` T):** Baseline `recover()` initializes `r[-4] = s5 ^ (s6 & s7)` (1 T) and runs `replay(8)` (2 T) = `3.0` T. We discovered an exact 2-AND direct synthesis of post-`j=8` residues `(r[-5]^(9), r[-4]^(9))` with 0 extra wires and 0 HMRs:
   $$w_1 = (s_6 \oplus s_7) \land (s_7 \oplus s_8), \qquad w_2 = (1 \oplus s_5 \oplus s_6 \oplus s_8) \land (s_5 \oplus s_6 \oplus w_1),$$
   $$r[-5]^{(9)} = 1 \oplus s_5 \oplus w_1, \qquad r[-4]^{(9)} = s_4 \oplus s_7 \oplus w_2.$$
2. **Bundled tail `j=16..18 + retire` with no-update `j=18` (`-4.00` T):** When `retire=True`, `j=18` computes `r[-3] ^= MAJ(1, r[-4], MAJ(v5, r[-5], v4))` in-place without modifying `r[-5], r[-4]` (2 T, 0 HMR debts, self-inverse), retiring `r[-5], r[-4]` at post-`j=17`. During reverse replay (`free = 4` after reclaiming `r[-5], r[-4]`), we run `R^(9)` (2 T) + `replay(9..15)` (14 T), then keep `{cb_16, c1_16, c1_17}` on 3 clean wires (3 T), pay `m0, m1`, run self-inverse `j=18` using the 4th wire (2 T), undo `j=17` consuming `c1_17` (`L=1, C=1` → 2 T, freeing 1 wire), and undo `j=16` consuming `cb_16, c1_16` (`L=2, C=2` → 3 T, freeing 2 wires). Total for `retire + j=16..18` reverse drops from **`31.0` T → `26.0` T (`-5.00` T)**.

---

## 4. Block-by-Block Cost Comparison (`retire=True`)

| Block | Baseline Fwd | Baseline Rev | Baseline Sum | `S5b` Fwd | `S5b` Rev | `S5b` Sum | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| `j=1..5` | 50.00 | 50.50 | 100.50 | 50.00 | 50.50 | 100.50 | 0.00 |
| `j=6` | 12.00 | 14.00 | 26.00 | 12.00 | 11.00 | 23.00 | **-3.00** |
| `j=7+8` | 26.00 | 43.00 | 69.00 | 26.00 | 28.00 | 54.00 | **-15.00** |
| `j=9` | 12.00 | 20.00 | 32.00 | 12.00 | 15.75 | 27.75 | **-4.25** |
| `j=10..15` | 51.00 | 61.50 | 112.50 | 51.00 | 61.50 | 112.50 | 0.00 |
| `j=16..18 + retire` | 10.00 | 31.00 | 41.00 | 10.00 | 26.00 | 36.00 | **-5.00** |
| **TOTAL `DIV1`** | **161.00** | **220.00** | **381.00** | **161.00** | **192.75** | **353.75** | **-27.25** |

---

## 5. Tightness & Obstruction Proofs

To ensure no substantial pure-`DIV1` saving was missed, we proved four structural tightness results:

1. **Zero remaining affine-rewritable `CCX` gates (`probe_s5b_further.py`):** Running `affine_erase` over all unconditioned `CCX` gates of `S5b` (both `retire=True` and `retire=False`) finds **0** remaining linear or affine-erasable products (down from 8 in `short_div1.py`).
2. **Exact single-row pebbling optimality (`analyze_div1.py`):** Every remaining reverse adder (`j=3` at `L=10, C=9`; `j=6` at `L=8, C=6`; `j=7` at `L=9, C=5`; `j=8` at `L=9, C=4`; `j=9..15` at `L=11..5, C=4`) hits the exact global single-row DP minimum (`exact_pebble_dp`).
3. **Minimized alternating rank of `r[-4]` replay (`probe_decoupled_rank.py`, `probe_z_basis.py`):** Representing `r[-4]^(16)` as a quadratic form in `(v, s[1..15], d_8..d_15)` and minimizing alternating rank over all 3 quadratic zero-forms per $d_j$ ($d_j L_{1,j} = d_j$, $d_j L_{2,j} = d_j$, $L_{1,j} L_{2,j} = d_j$; exhaustive for $m \le 4$, 125-start optimization for $m \le 9$) proves `j=8` saves 1 AND (`R^(9)` = 2 ANDs) and each step `j=9..15` adds +2 to rank (+1 AND plus 1 $d_j$-AND), establishing `16.0` T as tight in the `d_j` basis (telescoped `z_j` basis requires `19` ANDs).
4. **Full-domain wire-borrowing / `s[5]` restoration lower bound (`analyze_div1.py`, `prove_s5_bound.py`):** Among `s[1..7]`, `s[1..4], s[6..7]` each have `57,136`–`128,655` full-domain collisions; only `s[5]` (the $2^{-1}$ bit of $\sqrt{n}$) has `0` collisions and is untouched across `j=11..18` (maximum gross saving `3.5` T). On the `k=0, q=109` bucket (`56,064` distinct 20-bit states at `j=10` reverse), we found an explicit **8-dimensional GF(2) subspace** (`basis = [2048, 4096, 8192, 187627, 27701, 670997, 738646, 895271]`) whose **255 nonzero displacements all witness both $\Delta s_5 = 0$ and $\Delta s_5 = 1$**. Any fixed-order separate restoration with $t \le 3$ products ($\le 6$ linear inputs) has a $\ge 2$-dim kernel forcing constant $\Delta s_5$—contradiction. Hence $t \ge 4$ products (`>= 4.0` T > `3.5` T gross), proving separate `s[5]` borrowing is **BLOCKED** (net $\le -0.5$ T).

---

## 6. Exhaustive Verification Summary

All tests ran on Windows via `D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe -B` with single-threaded BLAS/OMP (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`), modest RAM, and read-only access to `council58/`.

| Verification Test | Scope | Result | Cost / Hash |
|---|---|---|---|
| Strategy ablation (`S0`–`S5b`, both `retire`) | 16 builds × 8,243 inputs × 2 seeds + `audit_cost` | **PASS (16/16)** | `S5b`: `353.75` / `337.75` |
| Standalone `div1_opt(S5b, retire=True, m6_0)` | **All 3,133,452** inputs + 8-seed × 16,361 + `audit_cost` | **PASS** | `353.75` T (`eee1b1fa...7859db4`) |
| Symbolic HMR proof (`div1_opt_retire_m6_0.kmx`) | `branches.proof_batch` on 32,663 legal inputs | **PASS** | `304` HMRs, `11` intervals, `residual_signs=0` |
| Standalone `div1_opt(S5b, retire=False, m6_0)` | **All 3,133,452** inputs + 8-seed × 16,354 + `audit_cost` | **PASS** | `337.75` T (`73f27371...337179`), exact `u&3` |
| Symbolic HMR proof (`div1_opt_keep_m6_0.kmx`) | `branches.proof_batch` on 32,670 legal inputs | **PASS** | `295` HMRs, `11` intervals, `residual_signs=0` |
| Standalone `div1_opt(S5b, retire=True, m6_1)` | **All 3,133,452** inputs + 8-seed × 16,361 + `audit_cost` | **PASS** | `353.75` T (`eee1b1fa...7859db4`) |
| Full Q35 `u5` frontend (`NORM..SCALE`) | **All 3,133,452** inputs vs `p0.npy` + `audit_cost` | **PASS** | **`782.25` T** (`9c276728...ac0795`), 6 clean wires |
| Full Q35 `u5` frontend symbolic HMR proof | **Exhaustive 3,133,452** inputs via `branches.proof_batch` | **PASS** | `625` HMRs, `29` intervals, `residual_signs=0` |

Full machine-readable metrics and hashes are recorded in [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/results.json).

---

## 7. Integration Recipe & Reproducibility

### Drop-in Integration (Zero Monkeypatching)
`architecture/o35_div1/div1_opt.py` exposes `build(c=None, retire=False, strategy="S5b")` with the exact wire contract of `council58/short_div1.build`:
- **Inputs on `c`:** `r[0..15]` = 16-bit signed `delta`, `16..21` = 6-bit `v = q - 64`, `22..25` = 4-bit `k`, plus `9` clean wires in `c.free`.
- **Outputs:** `(c, D_wires, left_wires)` where `D_wires` is the 19-bit signed dividend `D` (`[r[-3]..r[15]]`), `16..25` (`v, k`) are preserved unchanged, `left_wires = []` with `6` clean zero wires when `retire=True`, and `left_wires = [r[-5], r[-4]]` (`u & 3`) with `4` clean zero wires when `retire=False`.

To integrate into a combined Q35 builder (equivalent to `short_pair.py` / `short_front.py` / `short_clean.py`), simply replace the `short_div1.build` import:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("architecture/o35_div1").resolve()))
from div1_opt import build as div1_build

# Inside pair(c=None, retire=False):
c, d, r1 = div1_build(c, retire=retire)
```

No modifications to `core.py`, `invsqrt_fc_narrow.py`, `stream.py`, or any other shared file are required. When composed directly with `short_clean.py --u5`'s unmodified `NORM(u5)`, `ROOT`, `CENTRE`, `DIV2`, `D2_LOW`, and `SCALE` stages, total frontend cost drops cleanly from `809.50` T to **`782.25` T**, keeping the exact same physical output registers `P`, `v`, `k`, and 6 clean wires `[32, 34, 31, 33, 25, 30]`.

### Reproducing All Results (PowerShell, Single-Threaded)

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'
& 'D:/tri-model-blitz/00-alphaevolve-arena/sota_infra/win_gpu_venv/Scripts/python.exe' -B architecture/o35_div1/verify_all.py
```

### Deliverable Inventory (`architecture/o35_div1/`)
- **Drop-in module:** [div1_opt.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/div1_opt.py)
- **Verification & reporting:** [verify_all.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/verify_all.py), [results.json](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/results.json), [REPORT.md](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/REPORT.md)
- **Verified KMX artifacts:** [div1_opt_retire_m6_0.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/div1_opt_retire_m6_0.kmx), [div1_opt_keep_m6_0.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/div1_opt_keep_m6_0.kmx), [u5_front_o35_div1.kmx](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/u5_front_o35_div1.kmx)
- **Analysis & lower-bound proofs:** [audit_baseline.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/audit_baseline.py), [analyze_div1.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/analyze_div1.py), [probe_identities.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/probe_identities.py), [probe_decoupled_rank.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/probe_decoupled_rank.py), [probe_z_basis.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/probe_z_basis.py), [probe_s5b_further.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/probe_s5b_further.py), [prove_s5_bound.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/prove_s5_bound.py), [benchmark_strategies.py](file:///C:/Users/Andrei/.t3/scratch/2026-12-28-aveam-noi-o-implementare-de-e2da9e8f/architecture/o35_div1/benchmark_strategies.py)
- **Preserved licenses:** `LICENSE`, `NOTICE`, `LICENSES/` (copied from `council58/engine/`).
