# Chair 3 (Fable) diagnostics, Rounds 1 and 2

Standalone scripts behind [ROUND1_FABLE.md](../ROUND1_FABLE.md) and [ROUND2_CONSENSUS_FABLE.md](../ROUND2_CONSENSUS_FABLE.md). All are CPU only and single thread, and use no circuit file, WSL or GPU. Each prints its peak working set and exits with code 3 above 200 MB. Python 3.13 with NumPy is enough; only `s1_objective.py` imports NumPy.

## Round 1

| Script | Question | What it checks | Wall time |
|---|---|---|---:|
| `s1_objective.py` | Q4 | Exact weight law, R(eps+) per failure, failure price, Q/T exchange rates, targets | 1 s |
| `s2_ledger47.py` | Q1, Q2 | Decomposition of the #47 ledger from `evidence.zip` text members | under 1 s |
| `s3_pivot_field.py` | Q1 | Word-level Thiele chain on GF(2^24) places and on split GF(2^12) places; pivot failure rates | 5 min |
| `s4_converter.py` | Q2 | Converter identities, route costs, deferred-payment toy, scaled swap | 3 s |
| `s5_scan.py` | Q3 | Mask gauge, independence of zero tests, parity-lane economics | 8 s |
| `s6_width_pebbling.py` | Q1, Q3 | Dirty borrowing, blocked pebbling, iso-score frontier | under 1 s |

## Round 2

| Script | Question | What it checks | Wall time |
|---|---|---|---:|
| `s7_service_ledger.py` | Q1 | Per-level, per-event ledger of the converter; closings; extraction families; what width buys | under 1 s |
| `s8_depth_audit.py` | Q2 | The depth-2 rank witness, the rank law, restriction-game floors at any depth, the six-bit reciprocal template | 2 min |
| `s9_split_ring_audit.py` | Q3 | Independent split-ring decoder with all pivot cases; case state and multiplexing price | 1 min |
| `s10_head_to_head.py` | Q4 | Score arithmetic for Q = 889 against Q = 900 and 901 | under 1 s |
| `s11_leaf_check.py` | Q1 | Phase-exact word-level check of the #53 converter leaf | 9 s |

Run them from this folder:

~~~powershell
python -I -B s1_objective.py
python -I -B s2_ledger47.py
python -I -B s3_pivot_field.py 2500 6000 20261227
python -I -B s4_converter.py 60 7
python -I -B s5_scan.py
python -I -B s6_width_pebbling.py
python -I -B s7_service_ledger.py
python -I -B s8_depth_audit.py
python -I -B s9_split_ring_audit.py 4000 400 20261228
python -I -B s10_head_to_head.py
python -I -B s11_leaf_check.py
~~~

`s1_objective.py` should run first because `s3_pivot_field.py` reads its receipt for the failure price (it falls back to built-in constants if the receipt is missing). `s2_ledger47.py` and `s7_service_ledger.py` take the path of `evidence.zip` as an optional argument.

JSON receipts are written to `receipts/`. The `receipts_s3_stdout.txt`, `receipts_s8_stdout.txt` and `receipts_s9_stdout.txt` files are the console output of the long runs. `fable_common.py` holds the GF(2^12) arithmetic (modulus 0x1053, primitive element 2) and the memory check.
