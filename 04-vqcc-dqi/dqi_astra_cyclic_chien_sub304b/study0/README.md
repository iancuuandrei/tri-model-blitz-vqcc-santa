# Reversible DQI decoder at 889 qubits

This Apache-2.0 generator emits the 329,927-static-Toffoli circuit identified in `expected.json`. Start with `REBUILD.md`. The shipped archive contains source and data for generation. It contains no KMB or KMX files, including inside the embedded v12 ZIP.

The retained-norm implementation in `return_pass.py` reduces each of 32 quotient phases from 239 to 220 charged gates. `stack/code/endnode.py` keeps the terminal selection flag through its last use. The terminal rewrite saves 48 raw gates and 30 after the existing compiler passes. The net static reduction against V2 is 638. The synthesis stage is unchanged. See `METHOD.md` for arithmetic, evidence and limits.

A complete validation run creates separate official and engine receipts in a directory under `receipts` named by the first 16 hexadecimal digits of the circuit hash. `sites.py` generates the 33-slot synthesis and 32-call phase tables. The optional fixed-weight test uses a separate random stream. It has no competition score.
