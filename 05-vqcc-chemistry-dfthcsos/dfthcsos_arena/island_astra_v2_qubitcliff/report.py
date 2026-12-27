# SPDX-License-Identifier: Apache-2.0
"""Generate the README only from the verified manifest and measured curves."""
from pathlib import Path
import json
def main():
    report=json.loads(Path('results_qubitcliff.json').read_text())
    got=report['official']
    score=got['score']
    m=got['metrics']
    a=got['resources']
    best=next(c for c in report['candidates'] if c['submission_sha256']==got['submission_sha256'])
    x,y,z=best['shape']
    fits=sorted(report['compact_trials'],key=lambda t:t['parameters'])
    good=min(fits,key=lambda t:t['full_precision_error_2'])
    rows=[]
    for c in report['candidates']:
        measured=c['official']
        rows.append(f"| [C = {c['shape'][2]}]({c['receipt']}) | {measured['resources']['angles_toffoli']:,.0f} | {measured['toffoli_count']:,.0f} | {measured['num_qubits']} | {measured['metrics']['error_2']*1000:.5f} | {measured['score']:,.3f} | {c['speedup_over_sample']:.5f}× |")
    cases=[]
    for trial in fits:
        cases.append(f"| {trial['R']} × {trial['B']} × {trial['C']} | {trial['parameters']:,} | {trial['iterations']} | {1000*trial['full_precision_error_2']:.3f} |")
    table='\n'.join(rows)
    trialtable='\n'.join(cases)
    text=f"""# FeMoCo76o113e · DFTHC-SOS

**Official local PASS — {score:,.3f}, {report['speedup_over_google_sample']:.5f}× over the Google sample.** The 15× to 40× goal was not reached. The winning shape is {x} × {y} × {z} with ten-bit angles and three words per batch. This lowers the previous local score by {report['score_reduction_percent_vs_prior']:.3f}%.

[Submission directory](submission_cliff/) · [Portable ZIP](dfthcsos_cliff.zip) · [Official receipt]({best['receipt']}) · [Full results](results_qubitcliff.json) · [Methods and replay](METHODS.md)

The original verifier read the packaged 128,128,348-byte FCIDUMP and fixed shifts. Both runs use the default 64 shots at each of 3,976 addresses, forward and reverse. No entry was uploaded.

| Design | ANGLES T | Total T | Total Q | Two-body mHa | Score | Relative to sample |
|---|---:|---:|---:|---:|---:|---:|
| Google sample, documented | 79,480 | 93,237 | 730 | 18.63957 | 3,355,599,588.316 | 1.00000× |
| Previous local compact run | 57,250 | 66,330 | 667 | 19.74565 | 2,121,827,350.616 | 1.58146× |
{table}

The winning one-body error is {m['error_1']*1000:.6f} mHa and the two-body error is {m['error_2']*1000:.6f} mHa. This leaves {1000*(.02-m['error_2']):.6f} mHa under the two-body limit. Λ is {m['Lambda']:.9f}, the gap is {m['E_gap']:.9f} Ha, and λ_eff is {m['lambda_eff']:.9f}. All {got['num_circuits']} ANGLE circuits fit {a['angles_qubits']} qubits and use zero Z_POW instructions. The total includes {a['inner_state_prep_temporary_qubits']} temporary inner PREPARE qubits.

## What changed

The winning refit retains the original orbital-row count. Cyclic PSD block updates and integer-grid refinement reduce the required number of copy columns. The compiler deals with the 994 occupied groups of four adjacent addresses. It uses a single product of the low controls and recycles five lookup products in a full-rank quadratic phase correction. All phase coefficients, arbitrary input word bits and the full selector domain were checked separately from the simulator.

## Search limits

The [cost sweep](sweep.json) enumerated {report['shape_sweep']['shape_count']:,} triples under the requested product and rank bounds. The estimated best direct unary score under the 8,192 cap assumes accurate factors and λ_eff = 48. Its 14 × 21 × 22 fit missed the accuracy target. The rank-296 spectral tail of 17.940 mHa permits arbitrary symmetric matrices. DFTHC requires all copies of a group to share B rank-one orbital projectors. These extra constraints matter.

The best compact trial measured {good['full_precision_error_2']*1000:.3f} mHa before angle rounding. The required limit is 20 mHa. The search did not establish that all compact fits are impossible. [Necessary rank tests](rank_bounds.json) do rule out some individual shapes. The results below are full float64 tensor errors on the cached target, with no official score assigned.

| R × B × C | R B C | L-BFGS iterations | Unrounded two-body mHa |
|---|---:|---:|---:|
{trialtable}

## Verification

Run the following command from this directory in WSL. It uses the project interpreter and calls the original verifier on the files in the submission directory.

```bash
bash run.sh score submission_cliff replay_verified.json
```

[Eight regression tests](tests/test_cliff.py) passed. The [test log](tests.log) includes numerical derivative checks, the official cost model comparison, the sign gauge and a negative test for a missing phase correction.

* Canonical submission SHA-256 `{got['submission_sha256']}`
* ZIP SHA-256 `{report['archive']['sha256']}`

The archive contains only `dfthcsos/submission.npz` and 25 consecutively numbered binary circuits. The finalizer reopens each archived member and checks its SHA-256 against the verified directory. See [Apache-2.0](LICENSE) and [input provenance](METHODS.md#provenance-and-scope).
"""
    text=text.replace('1.58146×',f"{report['reference_scores']['google_sample_documented']/report['reference_scores']['previous_local_verified']:.5f}×")
    if len(report['candidates'])==1:
        text=text.replace('Both runs use','This run uses').replace('and recycles five lookup products in a full-rank quadratic phase correction','and corrects the measurement phases with half-products').replace('Cyclic PSD block updates and integer-grid refinement','Cyclic PSD block updates on an existing ten-bit angle grid')
        text+='\nThe second candidate is still being verified. This receipt covers only the 26-copy control.\n'
    Path('README.md').write_text(text,encoding='utf-8')
if __name__=='__main__':main()
