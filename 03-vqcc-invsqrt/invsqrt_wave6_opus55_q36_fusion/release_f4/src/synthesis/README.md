# Synthesis scripts for the fusion revision

These scripts found the four product programs added in `formulae.py` (`w23`, `w24b`, `res_f0`/`res_d`).
The generator does not run them: the programs are written out as Boolean equations, and
`verify_logic.py` checks them against independent arithmetic models.

- `probe2.py` builds the circuit and records every small XOR-AND program call: its inputs, the
  Toffolis it emits and the clean temporaries it has. It simulates all 3,133,452 inputs and writes the
  reachable input patterns of each call to `progs2.pkl`.
- `synth2.py <label> <k,...> <T>` is exact min-AND synthesis (pysat, CaDiCaL) on one recorded care set,
  restricted to programs with at most T internal products. Internal products come first, the rest are
  XORed straight into the target, so a program costs exactly k Toffolis with T clean temporaries.
  `synth3.py` does the same on any care-set pickle.
- `t1enum.py <care.pkl>` is an exhaustive search over programs with one internal product
  g0 = A AND B. For each g0, the consistent quadratic forms over (inputs, g0) form an affine space,
  and the cost is 1 + its minimum symplectic rank / 2. It proves when no such program exists.
- `minand_struct.py` is the CEGAR encoding (adapted from the Apache-2.0 ThemBones-lineage
  `invsqrt_fk_minand_sb.py`), with a structural restriction on which earlier gates a gate may read.

Run them from this folder with the same Python environment as the generator, plus `python-sat`.
