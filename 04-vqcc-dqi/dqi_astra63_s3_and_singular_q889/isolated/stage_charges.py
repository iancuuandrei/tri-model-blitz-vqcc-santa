# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Replay classical controls on Windows. The Chien charge is the simulator's residual.
This does not simulate quantum data or serve as verification.
"""
import json,subprocess,hashlib,sys,csv
from pathlib import Path
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
def read(n):return Path(n).read_text(encoding='utf-8')
def replay(folder,resource,record):
    r=json.loads(read(resource));ref=json.loads(read(record))
    model=json.loads(read(folder/'model.json'));sha=ref['circuit_sha256']
    assert sha==model['digest']==r['sha256']
    keys=['CCX','CCZ','CSWAP']
    shots=ref['verified_shots'];assert shots==102400
    salt=ref['salt']
    seed=int(hashlib.sha256((sha+salt).encode()).hexdigest() if salt else sha,16)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*(shots//256),dtype=np.uint64).reshape(-1,2,4)
    seedfile=root/'tmp/sim_seeds.bin'
    seedfile.write_bytes(seeds[:,1,:].tobytes())
    args=[str(root/'tmp/guard_replay.exe'),str(seedfile)]+[str(folder/(s['stage']+'.kmx')) for s in r['stages']]
    values=subprocess.check_output(args,text=True).splitlines()
    charges={}
    for s,line in zip(r['stages'],values,strict=True):
        stage=s['stage']
        n=Counter({k:t*shots for k,t in model['model'][stage]['fixed'].items()})
        n.update(dict(zip(keys,map(int,line.split()),strict=True)))
        charges[stage]=n
    rest=Counter({k:ref['shot_operation_counts'][k] for k in keys})
    for n in charges.values():rest.subtract(n)
    trace=json.loads((root/'stack/trace_scan.json').read_text())
    extra=rest['CCX']-10*rest['CCZ']+trace['checks']*shots
    assert 0<rest['CCZ']<=shots*4026 and rest['CSWAP']==0
    if trace.get('mode')=='exact shortening':
        # The deficit in usable rows equals the rank of the erased columns.
        assert 0<=extra<=min(trace['checks']*shots,shots*4026-rest['CCZ'])
    else:
        assert 0<=extra<=5*(shots*4026-rest['CCZ']) and extra%5==0
        assert 0<=shots*4026-rest['CCZ']-extra//5<=(4026-trace['touched'])*shots
    charges['chien']=rest
    table={}
    for s in r['stages']:
        stage=s['stage']
        t=sum(charges[stage].values())/shots
        assert s['unconditional_T']<=t<=s['static_T'],(stage,t)
        table[stage]=t
    total=sum(sum(z.values()) for z in charges.values())/shots
    assert total==ref['toffoli_count']
    print(record,total,rest,flush=True)
    table['total']=total
    return table
if __name__=='__main__':
    folder,resource,dest,*reports=map(Path,sys.argv[1:])
    vals=[replay(folder,resource,ref) for ref in reports]
    with dest.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['stage',*(p.stem for p in reports),'mean'])
        for k in vals[0]:
            arr=[v[k] for v in vals]
            out.writerow([k,*arr,sum(arr)/len(arr)])
