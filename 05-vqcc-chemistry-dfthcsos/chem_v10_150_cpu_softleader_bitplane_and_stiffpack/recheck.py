# SPDX-License-Identifier: Apache-2.0
"""Re-run the recorded native/symbolic checks on saved circuits in the current directory."""
from common150 import *
from verify143 import verify_single_kmb
def js(path):return json.loads(Path(path).read_text(encoding="utf-8"))
tab=js('price_table_softleader_v150.json')
keys=sys.argv[1:] or list(tab['all_trials'])
if keys==['winners']:
 keys=sorted({v['id'] for s in ('entries','strict_zero_to_absolute','split') for group in tab[s].values() for v in group.values()})
for k in keys:
 entry=tab['all_trials'][k];proof=js(entry['proof'])['verify']
 with np.load(entry['fixture']) as pair:
  raw=Path(entry['kmb']).read_bytes()
  actual=verify_single_kmb(raw,pair['prev'],pair['nxt'],mode=entry['mode'],salt='150-'+k,repeats=16)
 for field in ('verified','sha256','delta_sha256','mode','ccx','ccz_if','qubits','z_pow','mutations_rejected','shots_per_addr_per_dir','word_errors','phase_errors','selection_errors','scratch_errors','observed_mean_one_way'):
  assert actual[field]==proof[field],(k,field)
 print(k,actual['ccx'],actual['qubits'],actual['mutations_rejected'],g.peak_rss_bytes(),flush=True)

