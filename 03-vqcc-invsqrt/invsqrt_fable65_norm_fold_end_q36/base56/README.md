# Grand-Fusion #56 continued-root inverse square root (Q = 36)

This 100% standalone Apache-2.0 source builds a 36-qubit Kickmix phase oracle for n_p = 10 (`x in [1, 3,133,452]`). It cleanly fuses four disjoint verified clean-room optimizations directly in Python generator source (zero binary patching, zero external tables):
1. **Lane 1 (`END + FOLD_K`, `-4.50` T):** `r = 0` 5 `l`-CSWAP barrel + fused `(g=6,8)`, factored `POST_Q1(rank=1) & POST_Q2(rank=3)`, `r = 1` fused `(g=6,7)`, and asymmetric `PRE_FI` + 6-T dual rank-1 stump in `FOLD_K`.
2. **Lane 2 (`HO`: `RECOVER` + `LIFT`, `-1.25` T):** Shared base + difference `carry_pair` in `residue.py` (`-0.50` T) and early release of `high[0]` in `folded.py` (`-0.75` T).
3. **Astra Council #6 `partial7` + Astra #57 `settle_seven` (`-1.50` T):** Cubic `CCZ` `pay2` schedule (`_roll5_two_clean`) on the 4 `C = 2` `MAIN` partial banks in `core.py` (`-0.50` T), plus deferred `k = 7` cofactor `CCZ` settlement across `scale.py` + `router.py` (`-1.00` T).
4. **Neon Grand-Fusion #56 Zero-Direct-T `special_x4` (`-0.25` T-eq):** Retargeting `x = 4` (`k = 9`) from `y = 3*2^24 + 1` to `y = 3*2^24 - 2` (`q = 170, D = -43692`, slack `+411.8B`) with refreshed `PRE_STUMP_H0`, `POST_Q1`, `POST_Q2_L` so `NORM` (`+1/8`) + `FOLD_K` (`+1/4`) + `w33` (`1/8 - 2 ULPs`) hit `1/2` turn with **zero** `T` gate in `special_x4` (cutting direct `T` gates from `2` to `1`).

The emitted 36-qubit circuit uses **1,469.00 expected Toffolis** (`1,559` static = `1,393 @ 1`, `140 @ 1/2`, `22 @ 1/4`, `4 @ 1/8`; `CCX = 1,377.0`, `CSWAP = 88.0`, `CCZ = 4.0`), **33 arbitrary rotations** (`234.491391` T-eq, `min_margin = 71,998,893`), and **1 direct `T` gate** (`0.25` T-eq), for an analytical score of **`61,334.690072`** (`-107.90` pts vs Lane 1's `61,442.59`, `-72.00` pts vs Astra #57's `61,406.69`, `-1,179.00` pts vs Wave 11 `#44`). See `METHOD.md` for full stage deltas, lower-bound closures, and verification receipts.

## Offline build

Extract into an empty directory with CPython 3.13 and NumPy 2.x (compatible with Windows and Linux). Run in that directory:

    python -B rebuild.py manifest
    python -B verify_logic.py
    python -B build.py --folder output
    python -B ledger.py output
    python -B edges.py
    python -B rebuild.py

The final command verifies `MANIFEST.sha256` and exact byte-identical digests for `output/invsqrt.kmb`, `output/invsqrt.kmx`, `output/parent.kmx`, and `output/stages.json`. No reference circuit, binary patch, network connection, or precomputed angle table is used.

## Repeating the checks & 3-salt official certification

- Local full-domain checks (Windows + WSL): run `reproduce.ps1 -Verify` (or `bash check.sh output all` in WSL followed by `proof_rewrites.py`, `branches.py`, `domain.py`, `audit_cost.py`).
- Official 3-salt certification in WSL: unpack a second isolated copy and build it, point `VQCC_REBUILD` to that second `output/` directory, set `VQCC_BASE` to the benchmark root and `VQCC_CPUS` to two available CPUs, and run `bash official.sh` (executes unmodified `verify_submission_invsqrt.py` with `--n-p 10 --shots-per-x 64 --max-workers 2 --batch-size 5376` across salts `""`, `"fusion56-A"`, `"fusion56-B"`, `601,622,784` total shots, `<= 960 MiB` `RLIMIT_AS`). No upload step is included.
