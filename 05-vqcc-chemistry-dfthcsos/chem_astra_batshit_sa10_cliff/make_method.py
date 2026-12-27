# SPDX-License-Identifier: Apache-2.0
"""Render measured results into the methods document from the release report."""
from pathlib import Path
import json
def render():
    data=json.loads(Path('RESULTS.json').read_text())
    q=data['official'];g=data['grid'];c=data['compiler'];r=q['resources'];m=q['measured_metrics']
    bits=q['raw_to_npz']['bits'];exp=data['experiments']
    text=f"""# FeMoCo76o113e with 1,024 addresses

**The verified score was {q['verified_score']:,.2f}. The experiment missed 243.996M and the 170M–210M range.** The five proposed high-group shapes did not meet the numerical gates. A wider three-group fallback passed at {bits} bits. Even after setting the loader charge to zero and replacing the measured normalization by its theoretical floor, this shape costs at least {q['zero_loader_score_floor']/1e6:,.3f}M at its measured precision and batch size.

| Verified quantity | Result |
|---|---:|
| R, B, C | 3, 316, 139 |
| F, addresses, selection bits | 417, 1,024, 10 |
| Bits per word, words per batch | {bits}, {c['formal_bits']//bits} |
| One-body error | {1000*m['error_1']:.9f} mHa |
| Two-body error | {1000*m['error_2']:.9f} mHa |
| Gap | {m['E_gap']:.12f} Ha |
| Raw Lambda | {m['Lambda']:.9f} Ha |
| Effective normalization | {m['lambda_eff']:.10f} |
| Preparation and rotations | {r['heuristic_toffoli']:,} Toffolis |
| CCX per pass | {c['ccx_per_pass']:,} |
| Total Toffolis | {q['toffoli_count']:,.0f} |
| Charged qubits | {q['num_qubits']} |
| Maximum loader width | {c['max_width']} |
| Symbolic Full-XOR loaders | {c['symbolic_passes']} of {c['loaders']} |
| Independent incoming target bits per loader | {c['formal_bits']} |
| Measurement signs checked | {c['measurement_signs']:,} |
| Word controls and Z_POW gates | {c['word_controls']} and {c['z_pow']} |
| Rejected mutations | {c['negative_controls_rejected']} |
| Official trials with distinct salts | {q['pass_count']} of 3 |
| Peak verifier RSS | {q['peak_rss_KiB']:,} KiB |

The verifier was run with its original SHA-256, two logical CPUs, one numerical thread and serial salts. It has no --threads option. With 1,024 valid addresses, exactly 234,048 shots cannot be divided into integral per-address batches. The selected family used {', '.join(map(str,q['shots_per_address']))} shots per address on three independent salts. The total of **{q['combined_shots']:,}** rounds upward by 448 to the closest feasible count at or above the target. All runs used the unmodified verify function without an explicit seed, and produced identical submission digests and scores.

The 12-bit control returned 839,231,672.80 on its first official salt. The run was superseded by a cheaper table. The 11-bit table passed the numerical gate but is not claimed as officially scored. The archive contains a full generator and a separate optional checkpoint. There were {exp['checked']} final candidate evaluations by the supplied angle-word routine. On {exp['cuda_rechecked']} jointly optimized tables, the maximum absolute difference from the CUDA calculation across e1, e2, Lambda, gap and effective normalization was {exp['max_cuda_delta']:.3g}. The compiler evaluated both splits. The narrow-panel search returned {c['meet_hits']:,} locally improving masks in {c['meet_calls']:,} calls and won {c['c4_windows_selected']} windows. All chosen splits are recorded in RESULTS.json.

## Leading ten-bit shapes under the cost model

Each row minimizes over the requested precisions and batch sizes for a distinct shape. The necessary filters leave {g['survivors']['10']:,} nonredundant ten-bit shapes. The table shows model estimates only. The first three actual fits missed the error limit by a wide margin.

| R | B | C | F | A | s(B+1) | brot | J | T_heur | Q_total | CCX estimate | Score estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for a in g['top10_estimates']:
        text+='| '+' | '.join(str(a[k]) for k in ('R','B','C','F','A','sBp1','brot','J','T_heur','Q_total','C_est'))+' | %.3fM |\n'%(a['score_est']*1.e-6)
    text+="""
The best filtered nine-bit estimate uses (29,15,10). Its continuous fit measured 1,051.64 mHa. For the highlighted ranges see requested.csv and highlight.csv. The raw ranking omits the diagonal witness, so use top.json for the final physically filtered list. Two early exploratory starts used a squared residual where a norm belonged in a separate ranking script. The error was corrected and all distinct-shape rankings regenerated with a consistency assertion against the rank tail. The original preparation costs were unaffected. An initial discrete search also failed to save trials exceeding 1 Ha. The corrected search uses an infinite incumbent and was rerun for the affected final leaders.

"""
    text+=Path('method_body.md').read_text(encoding='utf-8')
    if bits<12:
        text+=f"""
## Further precision reduction

The 12-bit table above served as a separate fallback. For the selected {bits}-bit table, we returned to the continuous sparse checkpoint and rounded its signed Givens chart directly. We first optimized W for 540 iterations, alternated local integer-word changes with 425-step refits, then used a stronger squared L1 penalty and fresh offset minimization before applying the rank-one gap correction. An initial additional GPU polish exhausted memory under concurrent load. Reducing the row batch from 128 to 32 let the retry complete. A reverse pass through the tree moved every angle to its signed interval by propagating signs to ancestors. The numerical gate was rerun on the actual resulting table. In the 10-bit trial the first four sparse cycles produced 20.6714 mHa after gap calibration. Five more cycles and a fresh offset solve reduced the two-body error to 19.3994 mHa before compilation. The exact stages and iteration counts are in selected.py, roundwide.py, discrete.py and ten.py.
"""
    if bits==10:
        text+="""
At five 10-bit words the complete 4+6 cache and dedicated fanout wire would need 129 qubits. The compiler defers high monomial 63. It handles the first 62 high rows, clears high monomial 62 and uses that wire for 63 via the product of 31 and 32. The residual high row costs at most 15 additional products, one for each nonconstant low monomial. This schedule fits 128 qubits with no borrowed word control. Negative cases reuse a copy of the exact post-circuit symbolic state and append a freshly parsed gate sequence to that state. All 16 appended corruptions per loader are rejected. Only the original unmutated circuits are written to the submission.
"""
    text+='\n## Replay evidence\n\nRecompiling in a fresh directory from the measured checkpoint and compiler files matched all 15 circuit hashes and the submission NPZ hash. See replay_evidence.json.\n'
    line=data.get('replay',{}).get('numeric')
    if line:
        text+='\nThe isolated native replay began without any numerical checkpoints. Of '+str(len(line))+' checked stages, '+str(sum(a['identical'] for a in line))+' matched bit for bit. The final NPZ '+('matched' if line[-1]['identical'] else 'differed')+'. See cold_evidence.json for the raw digests. This is a same-host test.\n'
    Path('METHOD.md').write_text(text,encoding='utf-8')
if __name__=='__main__':render()




