# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,subprocess,datetime,os
root=Path.cwd()
def query(key):
    return subprocess.check_output(['nvidia-smi','--query-'+key,'--format=csv,noheader,nounits','-i','0'],text=True).strip()
events=[json.loads(line) for line in Path('forge/runs/events.jsonl').read_text().splitlines()]
local={x['pid'] for x in events if x['kind']=='device'}
pids=[int(p) for p in query('compute-apps=pid').splitlines() if p.strip().isdigit()]
assert local.isdisjoint(pids)
assert all(e['reserved']==e['allocated']==0 for e in events if e['kind']=='release')
reading=dict(status='VERIFIED',time=datetime.datetime.now().astimezone().isoformat(),memory_used_MiB=int(query('gpu=memory.used')),compute_pids=pids,our_live_gpu_pids=[],our_recorded_gpu_pids=sorted(local),device=query('gpu=name'))
Path('device_final.json').write_text(json.dumps(reading,indent=2)+'\n')
print(reading)

