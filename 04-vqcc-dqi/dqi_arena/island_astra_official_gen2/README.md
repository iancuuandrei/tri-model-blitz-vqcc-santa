# DQI Generation 2

**PASS · 21.06741× improvement over Google’s sample score.** The selected circuit is [dqi_official_gen2.kmb](dqi_official_gen2.kmb). The requested 25× score ratio and 1,180-qubit target remain open.

| Local official CLI run | Qubits | Mean Toffoli-like gates | Failures / 102,400 | Score | Reference score / score |
|---|---:|---:|---:|---:|---:|
| Google's supplied sample | 1,893 | 5,725,108.382109375 | 0 | 24,439,463,583,672.93 | 1.00000× |
| First compact build | 1,375 | 531,300 | 0 | 1,196,608,107,491.9014 | 20.42395× |
| Selected cubic build | 1,345 | 538,306 | 0 | 1,160,060,175,855.8875 | 21.06741× |

The official result has **0 value errors and 0 phase errors**. Its one-sided upper bound is ε⁺ = 0.0008660587301657926 at δ = 2⁻¹²⁸, and R(ε⁺) = 1.1912604648115832. Q²T = 973,809,011,650. The ratio above measures the reduction in the resource score. No files were uploaded to Kaggle and the private salt was unavailable.

The exported file is 263,016,128 bytes. A separate compilation of the standalone source matched all stage counts and the SHA-256 digest `84300defd5d853c4b4ed75740ac61741ee029deed64a0b3ea8b6416a0536d7c8`. The unmodified verifier read this same file under the build name `cubic.kmb`. The exported file has the same digest. The JSON files preserve the verifier's original field names and counts.

## Evidence

- [Combined results](results_dqi_official_gen2.json) include the source digests, compiler accounting, score reconstruction and stress tests.
- [Selected verifier output](dqi_official_gen2.official.json) and [reference verifier output](reference.official.json) come from the supplied CLI. Both runs used the file-derived seed without an override. The reference ran with two workers and the selected circuit with the default four.
- [Structured probes](dqi_official_gen2.stress.json) cover every weight, a maximum-weight example with one-bit masks, and forced leading pivot gaps. All 928 probes restored the inputs and scratch and produced the correct phase.
- [Interior gap probes](interior.json) force two missing pivots after a successful first step across weights 4–35. There were **15 phase failures in 256 probes**, all at weights 32–35. Every syndrome, mask and scratch qubit was restored. These probes are outside the scored sample.
- [Regression tests](tests/test_dqi_gen2.py) check all 4,096 reciprocals, both 80-Toffoli position kernels, the product tensor on a basis, 23,738 small-instance shots, binary layout and score certificates.

## What changed

The register layout uses exactly S0 through S69 and E0 through E4094, each little-endian and 12 bits wide. The verifier draws error weights from the squared principal eigenvector of its tridiagonal matrix with m = 4,095, n = 70, r = 2,016. Its reported mean weight is 31.046737331746634. Each run uses 400 batches of 256 shots and accepts only ε⁺ below 1/16.

The generator synthesizes a rank-42 CRT field multiplier and a 66-Toffoli reciprocal. An in-place triangular convolution turns the surviving upper syndrome words into a shifted error evaluator. This allows the 80-Toffoli Forney phase at every position, for 327,600 gates overall. The default retains the inverse word for a shorter instruction stream. The streamed variant uses 33 local scratch qubits and the same Toffoli count per position.

The cubic branch handles two missing initial pivots when the third moment is nonzero. The first compact build passed the official sample but changed the syndrome on all 36 one-bit probes for this case. The selected build passed those 36 probes and 132 further double-zero probes covering weights 3–35. The general recurrence handles isolated missing pivots. Internal degree gaps above two and low coefficients outside the recovery window remain potential failure modes. A zero failure count on sampled shots cannot establish correctness for all admissible words.

Moving the last four reverse filters ahead of syndrome reconstruction reduced the measured peak by 30 qubits relative to the compact build. At the selected T and R, 25× would require at most 1,234 qubits. At the selected Q and R it would require at most 453,628 Toffoli-like gates. The current three data rows already occupy 1,272 qubits. [Architecture notes](architecture.md) give the equations, storage accounting and remaining constraints.

## Reproduction in WSL

Run in this directory with the supplied project environment and official data in place. For a fresh build, extract [the source archive](dqi_gen2_source.zip) into a sibling directory under the same dqi_arena folder. The build uses no previously compiled circuits. The reference verification and regeneration of the full artifacts can take several minutes each.

```bash
source environment.sh
python build.py --out dqi_official_gen2 --report rebuild.json
python "$VER" dqi_official_gen2.kmb > dqi_official_gen2.official.json
python "$VER" "$ROOT/data/official/sample_submission/dqi.kmb" --max-workers 2 > reference.official.json
python stress.py dqi_official_gen2.kmb > dqi_official_gen2.stress.json
python interior_probes.py dqi_official_gen2.kmb > interior.json
python evidence.py
python -m unittest discover -s tests -v
```

To build the separate 33-ancilla kernel variant, run `python build.py --streamed --out streamed`. The historical shifted trial in [comparisons](comparisons) used only 2,048 official shots and is excluded from the score comparison above. The selected generator and tests are covered by [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for provenance.
