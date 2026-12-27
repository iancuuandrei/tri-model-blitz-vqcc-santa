# SPDX-License-Identifier: Apache-2.0
"""Portable count audit for an existing report. Never a replacement for verification."""
import json,subprocess
from pathlib import Path
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
def read(n):return json.loads((root/n).read_text())
def replay(out,resource,record):
    r=read(resource)
    ref=read(record)
    assert ref.get('salt','')==''
    model=read(out+'/model.json')
    sha=ref['circuit_sha256']
    assert sha==model['digest']==r['sha256']
    keys=['CCX','CCZ','CSWAP']
    shots=ref['verified_shots']
    assert shots==102400
    seeds=np.random.SeedSequence(int(sha,16),pool_size=8).generate_state(8*(shots//256),dtype=np.uint64).reshape(-1,2,4)
    seedfile=root/'tmp/sim_seeds.bin'
    seedfile.write_bytes(seeds[:,1,:].tobytes())
    args=[str(root/'tmp/guard_replay.exe'),str(seedfile)]+[str(root/out/(s['stage']+'.kmx')) for s in r['stages']]
    values=subprocess.check_output(args,text=True).splitlines()
    charges={}
    for s,line in zip(r['stages'],values,strict=True):
        stage=s['stage']
        totals={k:t*shots for k,t in model['model'][stage]['fixed'].items()}
        n=Counter(totals)
        n.update(dict(zip(keys,map(int,line.split()),strict=True)))
        charges[stage]=n
    rest=Counter({k:ref['shot_operation_counts'][k] for k in keys})
    for n in charges.values():rest.subtract(n)
    assert rest['CSWAP']==0 and rest['CCX']==10*rest['CCZ'] and 0<rest['CCZ']<=shots*4026,rest
    charges['chien']=rest
    table=[]
    for s in r['stages']:
        stage=s['stage']
        t=sum(charges[stage].values())/shots
        assert s['unconditional_T']<=t<=s['static_T']
        table.append(dict(stage=stage,static=s['static_T'],gate_shots=dict(charges[stage]),charged=t))
    total=sum(sum(z['gate_shots'].values())for z in table)/shots
    assert total==ref['toffoli_count']
    data=dict(digest=sha,shots=shots,salt='',table=table,total=total)
    print(out,total,rest)
    return data
if __name__=='__main__':
    a=replay('receipts/combined_counts','stack/local/first.resources.json','receipts/combined/official-0.json')
    assert a==read('receipts/combined_counts/charged.json')
    result=replay('receipts/width_counts','stack/ablation/q900.resources.json','receipts/combined900/engine-0.json')
    (root/'receipts/width_counts/charged.json').write_text(json.dumps(result,indent=2))
    (root/'receipts/width_counts/portable_check.json').write_text(json.dumps(dict(authority='Rust counter replay only',local_Q889_all_stages_agree_with_native=True,local_Q900_total_and_CCX_CCZ_ratio_verified=True),indent=2))

