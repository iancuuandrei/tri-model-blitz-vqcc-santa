# SPDX-License-Identifier: Apache-2.0
"""Independent raw-FCIDUMP numerical replay for every selected arm, including chemistry misses."""
from receipt92 import *
from portfolio144 import runs
checkenv()
assert not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules
assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
output=HERE/'receipts/arm_replay.json'
records=json.loads(output.read_text()) if output.exists() else {}
for s,n in sorted([(s,n) for s,v in runs.items() for n in v],key=lambda t:t[1]=='H1_m18'):
 path=HERE/'work'/s/n/'done.json'
 if not path.exists():continue
 item=json.loads(path.read_text())
 ident=s+'_'+n
 if ident in records and records[ident]['sha256']==item['sha256']:continue
 rec=table(HERE/item['path'],inputs)
 assert rec['sha256']==item['sha256']
 diff={k:float(rec['official'][k]-v) for k,v in item['official'].items() if k!='gap_in_domain'}
 assert max(map(abs,diff.values()))<1e-8,diff
 assert rec['passes']==item['passes']
 rec.update(reference_reparsed=True,search_difference=diff,raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP))
 records[ident]=rec
 savejson(output,records)
 print(len(records),ident,rec['passes'],max(map(abs,diff.values())),peak_rss(),flush=True)
print('COMPLETE',len(records),peak_rss(),flush=True)
