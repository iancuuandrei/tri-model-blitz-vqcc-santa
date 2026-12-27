# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained summary from the independently checked receipts."""
from pathlib import Path
import json
from audit import get,sha
def summarize():
    record=get('RESULTS.json')
    x=get('crosscheck.json')
    families=record['families']
    best=record['best_verified']
    b=families[best]
    a=families['h69']
    h=record['h69']
    spec=record['spectral_check']
    out=['# Real FeMoCo, 76 orbitals and 113 electrons','',
      f"The requested 8 × 127 × 54 family was rejected on all three salts. The best accepted control scored **{b['salts'][0]['score']:,}** at 9 × 127 × 45. Neither benchmark was beaten. No upload was made.",'',
      '## Official verification in WSL2','',
      '| Family | Salt | Official result | Verified shots |','|---|---|---|---|']
    for name in ['h69',best,'control']:
        f=families[name]
        for r in f['salts']:
            v='FAIL' if r['score'] is None else str(r['score'])
            out.append(f"| {name} | {r['salt'] or 'default (empty)'} | {v} | {f.get('shots_per_salt','rejected')} |")
    out+=['',f"Google reported “{a['salts'][0]['error']}” for the requested family. It has no finite score. The full-precision values below were recomputed separately from the official FCIDUMP and stored words using Google's numerical evaluator.",'',
      '| Family | Error 1, mHa | Error 2, mHa | Effective normalization | Loader CCX/pass | Loader width | Total Toffolis | Total qubits |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ['h69',best,'control']:
        f=families[name];m=x[name]
        out.append(f"| {name} | {1000*m['error_1']:.10f} | {1000*m['error_2']:.10f} | {m['lambda_eff']:.10f} | {f['ccx_per_pass']} | {f['max_qubits']} | {f.get('T',h['static_toffoli'])} | {f.get('Q',h['qubits'])} |")
    out+=['', 'The resource counts for h69 are static circuit counts plus the unchanged state-preparation formula. The two control families use the same numerical factorization with different encodings of the signed words. Both used all 15 loaders. All circuits were synthesized locally from source.','',
      '## Main findings','',
      f"- The spectral floor drops from {spec['C50_mHa']:.6f} to {spec['C54_mHa']:.6f} mHa. This changes its squared contribution by {spec['squared_floor_reduction_mHa2']:.4f} mHa². The floor alone does not establish available rounding slack.",
      f"- The 120 masks were all recovered. The first six batches account for {sum(h['sensitivity_fractions'][:6])*100:.4f}% of the measured two-body sensitivity.",
      f"- For these coded words even unrestricted weights have a numerical lower bound of {h['fixed_word_bound']['projection_mHa']:.6f} mHa on error 2. A constrained refit cannot satisfy the 20 mHa limit. The diagnostic refit raised error 2, so the lower-error weights were retained.",
      f"- Assuming an effective normalization of 46.865 gives a hypothetical cost of {h['conditional_cost_at_46_865']:,.2f} at the actual loader count. The 233 million target would require at most {h['pass_limits_at_46_865']['233000000']:,} CCX per pass at that normalization.",
      '- The deserialized loaders preserve every input word by XORing the intended delta. The proof covers all 35 independent target bits, every measurement outcome and all 2,048 selection inputs. Only the valid addresses specify the XOR value. There were no word controls or Z_POW gates. Using a dedicated scratch for multi-target fan-out cost one extra qubit.',
      '', '## Neighboring shapes','',
      'The short screen used the same 17-stage uncoded schedule on all shapes. Each lower bound is specific to the rounded rows of that run. The primary 120-relation run used a separate 33-stage schedule. No global optimum is claimed.','',
      '| Shape | Spectral floor, mHa | Cone fit, mHa | Rounded, mHa | Fixed-word bound, mHa |','|---|---:|---:|---:|---:|']
    for row in sorted(record['shapes'],key=lambda r:r['shape']):
        shape=' × '.join(map(str,row['shape']))
        out.append(f"| {shape} | {row['psd_floor_mHa']:.6f} | {row['cone_mHa']:.6f} | {row['rounded_mHa']:.6f} | {row['lower']['projection_mHa']:.6f} |")
    out+=['','## Files and SHA-256','']
    for name in ['h69',best,'control']:
        f=families[name]
        out += [f"- [{name}](./{name}/) has canonical SHA-256 `{f['canonical_sha256']}`. See the [proof](./{name}.proof.json) and [receipt](./{name}.receipt.json) for each loader."]
        if f['zip_sha256']:out+=[f"- [{name}.zip](./{name}.zip) has SHA-256 `{f['zip_sha256']}`."]
    out+=['',f"Verifier SHA-256 `{record['official_verifier']}`", '',f"FCIDUMP SHA-256 `{record['fcidump']}`",'',
      'The [combined evidence](./RESULTS.json) includes file hashes and salt seeds. See [methods](./METHOD.md), [replay](./replay.sh) and [source credits](./NOTICE).']
    Path('RESULTS.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
    print('summary',sha('RESULTS.md'))
if __name__=='__main__':summarize()
