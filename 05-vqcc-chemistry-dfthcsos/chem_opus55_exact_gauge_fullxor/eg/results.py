# SPDX-License-Identifier: Apache-2.0
"""Write RESULTS.json for a certified family from its proof, salt reports and choices."""
import json, sys, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]
name = sys.argv[1]
sub = root / 'subs'
proof = json.loads((sub / f'{name}.proof.json').read_text())
receipt = json.loads((sub / f'{name}.receipt.json').read_text())
choices = json.loads((sub / f'{name}_plans' / 'choices.json').read_text())
salts = {s: json.loads((sub / f'{name}.{s or "default"}.json').read_text()) for s in receipt['salts']}
base = [260,256,227,224,229,258,229,257,227,224,228,257,227,224,224]
r0 = salts['']
lam, Q = r0['lambda_eff'], r0['num_qubits']
loaders = []
for L in proof['loaders']:
    k = L['k']
    loaders.append(dict(k=k, ccx=L['ccx'], baseline_ccx=base[k], saved=base[k]-L['ccx'],
                        engine='3|8 (engine38 budget search + window)' if str(k) in choices else
                        ('3|8 baseline plan' if k in (0,1,5,7,11) else '4|7 C-4 baseline plan'),
                        plan=choices.get(str(k), f'plans_baseline/angle_k_{k}.plan'),
                        qubits=L['qubits'], measurements=L['measurements'], z_pow=L['z_pow'],
                        word_controls=L['word_controls'], sha256=L['sha256']))
ccx = proof['ccx_per_pass']
out = dict(status='PASS' if all(v['status'] == 'PASS' for v in salts.values()) else 'FAIL',
           ccx_per_pass=ccx, baseline_ccx_per_pass=3551, saved_ccx_per_pass=3551-ccx,
           score=r0['score'], baseline_score=256674014.98207676,
           score_gain=256674014.98207676 - r0['score'],
           per_ccx=2*lam*Q, metrics=r0['metrics'], qubits=Q, toffoli_count=r0['toffoli_count'],
           salts=[dict(salt=s, status=v['status'], score=v['score'], shots=v['verified_shots'],
                       submission_sha256=v['submission_sha256']) for s, v in salts.items()],
           total_shots=receipt['total_shots'], zip_sha256=receipt['zip_sha256'],
           canonical_sha256=receipt['canonical_sha256'],
           official_verifier_sha256=receipt['official_verifier_sha256'],
           max_loader_qubits=max(l['qubits'] for l in loaders), word_controls=0, z_pow=0,
           targets=[dict(name='full-XOR SOTA 251.51M', max_ccx=3414, met=ccx <= 3414, still_needed=max(0, ccx-3414)),
                    dict(name='public SOTA 243.996M', max_ccx=3216, met=ccx <= 3216, still_needed=max(0, ccx-3216))],
           loaders=loaders)
(root / 'RESULTS.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps({k: out[k] for k in ('status','ccx_per_pass','score','saved_ccx_per_pass','score_gain','total_shots')}, indent=1))
