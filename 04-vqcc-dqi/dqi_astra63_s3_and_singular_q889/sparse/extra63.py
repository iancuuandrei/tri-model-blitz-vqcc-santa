# SPDX-License-Identifier: Apache-2.0
"""Independent lane-level diagnostics. Compare to the original five sampled digests."""
import hashlib,sys,json,types,subprocess
import numpy as np
from diagnose63 import M,v,src
import diagnose63 as d
import isolation63 as checker
from chart63 import places,schedule
def sample(case,j):
    salt=case['salt'];h=case['origin']
    seed=int(hashlib.sha256((h+salt).encode()).hexdigest() if salt else h,16)
    rng,sim=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)[case['batch']]
    d=int(subprocess.check_output([str(src/'../src/tmp/lane63.exe'),*map(str,sim.view(np.uint32))]).split()[j])
    k=np.arange(36);e=np.sqrt(k[1:]*(4096-k[1:]))
    probs=np.linalg.eigh(np.diag(k*64/np.sqrt(2016*2080))+np.diag(e,1)+np.diag(e,-1))[1][:,-1]**2
    r=np.random.default_rng(int.from_bytes(rng,'little'))
    ws=r.choice(36,size=256,p=probs)
    mb=r.integers(0,4096,size=(256,4095),dtype=np.int64)
    for k in range(j+1):
        p=r.choice(4095,size=ws[k],replace=False)
        y=r.integers(1,4096,size=ws[k],dtype=np.int64)
    pos=dict(zip([M.EXP[a]for a in p],map(int,y)))
    S=M.syndromes(pos)[1:]
    phase=sum(int(m&x).bit_count() for m,x in zip(mb[j,p],y))%2
    shifted=[M.mul(s,M.EXP[(d*i)%4095]) for i,s in enumerate(S,1)]
    H=lambda z:hashlib.sha256(np.array(z,dtype='<u2').tobytes()).hexdigest()
    return dict(origin=h,salt=salt,batch=case["batch"],weight=int(ws[j]),lane=j,syndrome_sha256=H(S),masks_sha256=H(mb[j]),phase=phase,d=d,shifted=shifted)
def run():
    sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
    from extract_factor_order import _options
    old=d.order;new=schedule(_options())
    cs=json.loads((src/'tmp/controls.json').read_text())
    for r in cs:assert sample(r,r['lane'])==r
    print('Archived controls matched 5/5')
    tasks=[(x['case'],x['case']['lane'])for x in json.loads((src/'../src/receipts/extra63.json').read_text())]
    for e in json.loads((src/'receipts/replay-89dbda7945def49e.json').read_text())['cases']:
        for j in e['failed_value_lanes']+e['failed_phase_lanes']:tasks.append((e,j))
    path=src/'receipts/89dbda7945def49e'
    for f in sorted(path.glob('engine-?.json')):
        r=json.loads(f.read_text())
        for b in r.get('failed_batches',[]):
            for j in b['value']+b['phase']:
                tasks.append((dict(origin=r['circuit_sha256'],salt=r['salt'],batch=b['index']),j))
    out=[]
    for case,j in tasks:
        r=sample(case,j);print(r['salt'],r['batch'],j,"weight",r['weight'],"d",r['d'])
        data=dict(case=r)
        for label,seq,p in [('55',old,list(range(2048,2056))),('sparse',new,places())]:
            d.order=seq
            z=d.trace(r,p)
            if 'failed' in z:
                data[label]=dict(**z,regular=False)
                print(label,z)
                continue
            z=checker.checked(r,p);data[label]=z
            print(label,z['ratio_exact'],z['squarefree'],z['rt'],z['zero_head'],z['bad'],z['flags'],z['place'][:2],z['A'],z['B'],z['P33'])
        out.append(data)
    (src/'receipts/extra63.json').write_text(json.dumps(out,indent=2))
if __name__=="__main__":run()
