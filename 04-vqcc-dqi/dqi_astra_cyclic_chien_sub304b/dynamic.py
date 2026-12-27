# SPDX-License-Identifier: Apache-2.0
"""Optional diagnostic. Run from a fresh build tree with its verification receipts.
Extend the unmodified generator's charge projection to include HMR as well.
"""
import json,csv,subprocess,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
root=Path.cwd()
sys.path.insert(0,str(root))
folder=root/'receipts/dynamic'
log=root/'receipts'
manifest=json.loads((root/'dqi.resources.json').read_text())
key=manifest['sha256']
def extend():
    folder.mkdir(exist_ok=True,parents=True)
    s=(root/'account.py').read_text()
    s=s[:s.index('def account(')]
    s=s.replace("if not deps and (not row['conditional_T'] or stage=='chien'):","if not deps and not row['hmr'] and not row['conditional_T']:")
    s=s.replace('elif bit in deps:',"elif bit in deps or (base==80 and stage!='chien'):")
    ns={'__file__':str(root/'account.py'),'__name__':'project_hmr'}
    exec(compile(s,'<HMR counts>','exec'),ns)
    ns['compile_counts']('dqi.kmb',folder)
    s=(root/'guard_replay.rs').read_text()
    s=s.replace('0u64;3','0u64;4').replace('2=>{let r=rng.next();','2=>{cost[stage][3]+=lane.iter().map(|w|w.count_ones() as u64).sum::<u64>();let r=rng.next();')
    s=s.replace('for [x,y,z] in cost{println!("{} {} {}",x,y,z);}', 'for [x,y,z,h] in cost{println!("{} {} {} {}",x,y,z,h);}')
    s=s.replace('path="vendor/rng.rs"', 'path="../vendor/rng.rs"')
    (root/'tmp/extra_counts.rs').write_text(s,encoding='utf-8')
    subprocess.run(['rustc.exe','--edition=2021','-O','-C','codegen-units=1','-C','target-cpu=native','-o','tmp/extra_counts.exe','tmp/extra_counts.rs'],check=True)
def replay(proof):
    f=json.loads(proof.read_text())
    assert f['circuit_sha256']==key
    model=json.loads((folder/'model.json').read_text())
    assert model['digest']==key
    seed=int(hashlib.sha256((key+f['salt']).encode()).hexdigest() if f['salt'] else key,16)
    n=f['verified_shots']
    assert n==102400
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*(n//256),dtype=np.uint64).reshape(-1,2,4)
    seedfile=root/'tmp/extra_seeds.bin'
    seedfile.write_bytes(seeds[:,1,:].tobytes())
    args=[str(root/'tmp/extra_counts.exe'),str(seedfile)]+[str(folder/(s['stage']+'.kmx')) for s in manifest['stages']]
    values=subprocess.check_output(args,text=True).splitlines()
    names=['CCX','CCZ','CSWAP','HMR']
    rest=Counter({k:f['shot_operation_counts'][k] for k in names})
    non_scan={}
    for info,line in zip(manifest['stages'],values,strict=True):
        stage=info['stage']
        hits=Counter({k:t*n for k,t in model['model'][stage]['fixed'].items()})
        hits.update(dict(zip(names,map(int,line.split()),strict=True)))
        assert stage!='chien' or sum(hits.values())==0
        if stage!='chien':non_scan[stage]=dict(hits)
        rest.subtract(hits)
    assert rest['CSWAP']==0
    z=n*4026-rest['CCZ']
    a=rest['CCX']-rest['HMR']+241*n
    u=(40260*n-rest['HMR'])//5-z-a
    assert 0<=u<=2*n and 0<=a<=z-u,(z,a,u)
    assert rest['HMR']==40260*n-5*(z+a+u)
    scan=rest['CCZ']+rest['CCX']
    assert scan==44045*n-6*z-4*a-5*u
    baseline=11*rest['CCZ']
    assert baseline-scan==241*n-5*z+4*a+5*u
    assert scan+sum(sum(d[k] for k in names[:3]) for d in non_scan.values())==round(n*f['toffoli_count'])
    return dict(sha256=key,salt=f['salt'],shots=n,active_checks=241*n-a,zero_masks=z,admitted=a,unselected_touched_zeros=z-a-u,untouched_zeros=u,
        scan_counts=dict(rest),scan_total=scan,mean_scan=scan/n,same_mask_parent=baseline/n,mean_saved=(baseline-scan)/n,other_stages=non_scan)
if __name__=='__main__':
    if 'init' in sys.argv:extend()
    for j in range(5):
        src=log/key[:16]/f'engine-{j}.json'
        if not src.exists():continue
        dst=folder/f'scan-{j}.json'
        if dst.exists():
            row=json.loads(dst.read_text())
        else:
            row=replay(src)
            dst.write_text(json.dumps(row,indent=2))
        print(j,{k:v for k,v in row.items() if k!='other_stages'},flush=True)
        other=log/key[:16]/f'official-{j}.json'
        if other.exists():
            e,g=map(lambda p:json.loads(p.read_text()),[src,other])
            for k in ('CCX','CCZ','CSWAP','HMR'):
                assert e['shot_operation_counts'][k]==g['shot_operation_counts'][k]

