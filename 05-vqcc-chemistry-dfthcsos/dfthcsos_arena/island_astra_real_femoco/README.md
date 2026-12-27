# Benchmark III · FeMoCo76o113e

[Submission directory](submission_astra_femoco/) · [Machine-readable comparison](results_astra_real_femoco.json) · [Methods and controls](METHOD.md) · [Regression tests](tests/test_astra_femoco.py)

## Local verification

The official sample was run first. The comparison uses the unmodified competition verifier and the packaged 76-orbital, 113-electron Hamiltonian, with the supplied fixed shifts. Both commands use the default 64 shots at each of 3,976 addresses, including the complete reverse traversal. Only a local result is reported. No submission was sent to Kaggle.

The original reports are [the sample](runs/baseline.json) and [the selected candidate](runs/verified.json). The exact local sample result differs from the worked example in the last few floating-point digits.

**S_ref_dfthcsos = 3355599588.3155375**  
**S_sub_dfthcsos = 2148007776.136316**  
**S_ref / S_sub = 1.5621915458571347**, a 35.99% lower score.

| Metric | Official sample | Four-address submission |
|---|---:|---:|
| R, B, C | 65, 60, 60 | 65, 60, 31 |
| Rotation bits, J, circuit count | 12, 8, 10 | 10, 3, 25 |
| λ_eff | 49.30136925057439 | 47.920819033801905 |
| Λ | 308.45593973309445 | 295.2217712066844 |
| E_gap in Ha | 3.965477244291833 | 3.9152499999981956 |
| ε₁ in Ha | 0.0031851950317977845 | 0.013683271487123429 |
| ε₂ in Ha | 0.018639570630974028 | 0.01987433309087236 |
| ANGLE Toffolis across both passes | 79,480 | 58,650 |
| Maximum ANGLE qubits | 119 | 128 |
| T_tot | 93,237 | 67,608 |
| Q_tot | 730 | 663 |
| T_tot × Q_tot | 68,063,010 | 44,824,104 |
| Simulator instructions | 2,060,743 | 2,439,059 |
| Reaction depth | 110 | 425 |
| Verified shots | 254,464 | 254,464 |

The two-body residual has 0.00012566690912764 Ha of headroom under 0.020 Ha. The SOS gap clears its strict lower limit by approximately 0.000352 Ha. No Z_POW instructions are present. The compiler trades additional Clifford and classical instructions for fewer scored Toffolis.

The 128-qubit cap applies to individual angle circuits. Q_tot includes state preparation, persistent registers and shared workspace. The score ratio compares the official resource estimates. It does not measure how fast the verifier runs.

The final submission contains the NPZ and 25 KMB circuits. Its canonical SHA-256 is `d2a311343a2c8b5da7995035c2e365f9eac5dfc2414060aa8d28bd7180894ef7`. The unmodified verifier script ran with its normal CLI arguments via Python's `runpy.run_path` on the staged `submission_astra_femoco` directory. The same directory was promoted intact after comparing both passing scores. [check_integrity.py](check_integrity.py) checks the digest directly from the ordered KMB files and NPY entries.

## Reproduce

Open Ubuntu WSL at this directory. The environment file selects the supplied virtual environment, loads kickmix and the verifier package, disables bytecode writes and confines scratch and cache locations to this island on D:.

```bash
cd /mnt/d/tri-model-blitz/04-google-quantum-vqcc/dfthcsos_arena/island_astra_real_femoco
source ./env.sh
python "$VERIFY" "$SAMPLE"
python "$VERIFY" submission_astra_femoco
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p no:cacheprovider -q tests/test_astra_femoco.py
```

To reconstruct every circuit from the certified NPZ and verify the resulting family, run

```bash
python replay.py --compile
python "$VERIFY" runs/replay
```

To repeat the numerical search as well, run `python replay.py --search --compile`. The search starts from the sample and uses the fixed-shift FCIDUMP target cached under the official FCIDUMP digest. The final CLI always checks and parses the packaged data. The numerical search originally ran in native Windows Python with NumPy 2.4.4 and four BLAS threads. Different BLAS implementations may change a discrete choice or the last digits of an eigenvector. The exported NPZ freezes the accepted factors and words. The CLI derives the actual angles from the binary circuits.

The [11-bit candidate](runs/check11.json) passed with 2395383140.9256186. The [six-word candidate](runs/check10.json) passed with 2306639584.17572. The selected three-word version reduces the angle Toffolis from 60,500 to 58,650 and the persistent word register from 60 to 30 qubits, using exactly the same 10-bit factorization. [METHOD.md](METHOD.md) gives the rejected controls, precision search and reversible lookup construction. See [LICENSE](LICENSE) for the Apache-2.0 terms on the original code.
