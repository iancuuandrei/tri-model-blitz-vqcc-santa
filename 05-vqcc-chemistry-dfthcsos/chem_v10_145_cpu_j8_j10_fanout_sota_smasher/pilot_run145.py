# SPDX-License-Identifier: Apache-2.0
"""Serial #145 sweep. Each full family uses official verify() as its native check."""
from pilot145 import *
from verify136 import decode_kmb,prove_symbolic
import traceback
def audit(raw,x,y):
    nq,ops=decode_kmb(raw)
    assert nq<=128 and raw==serialize_ops(ops,j=x.shape[1])
    assert not any(z[0] in ('CCZ','Z_POW') for z in ops)
    def proof(z,ref=y):prove_symbolic(z,nq,x,ref,mode='trajectory')
    proof(ops)
    rejects=[]
    def reject(k,z,ref=y):
        try:proof(z,ref)
        except (ValueError,AssertionError,IndexError):
            rejects.append(k)
            return True
        return False
    for op in [('X',0),('X',11),('CX',11,12),('Z_POW',0,.5),('HMR',11,0),('X',nq-1),('Z',0,0)]:
        assert reject(str(op),ops+[op])
    bad=y.copy()
    bad[-1,-1]^=1
    assert reject('last_row',ops,bad)
    for tag in ('CCX','HMR','CZ'):
        hits=[i for i,t in enumerate(ops) if t[0]==tag]
        assert any(reject('del_'+tag+'@'+str(i),ops[:i]+ops[i+1:]) for i in hits[:10])
    return dict(symbolic=True,mode='trajectory',qubits=nq,instructions=len(ops),
                ccx=sum(t[0]=='CCX' for t in ops),ccz_if=0,z_pow=0,mutations_rejected=len(rejects),
                mutations=rejects,sha256=guard.sha256_bytes(raw),delta_sha256=guard.sha256_bytes((x^y).tobytes()))

def synth(folder,k,x,y,b=3,seed=145,slack=8,stages=None):
    raw,meta=compile145(x,y,b,seed,stages,slack)
    proof=audit(raw,x,y)
    assert sum(meta['components'].values())==proof['ccx']
    p=folder/f'angle_k_{k}.kmb'
    p.write_bytes(raw)
    dump(p.with_suffix('.json'),dict(k=k,compiler=meta,proof=proof,peak_bytes=peak()))
    print('symbolic',folder.name,k,round(meta['seconds'],2),'s',peak(),flush=True)
    return raw,meta

def family(key,J,kind='random'):
    folder=W/f'{key}_J{J}_{kind}'
    if (folder/'official.json').exists():return
    y0=init(folder,key,J,kind)
    n=0
    records=[]
    for k,x,y in batches(y0,J):
        p=folder/f'angle_k_{k}.kmb'
        rec=p.with_suffix('.json')
        if not (p.exists() and rec.exists()):synth(folder,k,x,y,seed=1450+k,slack=10 if J<=6 else 7)
        obj=json.loads(rec.read_text())
        v=obj['proof']
        assert v['sha256']==sha(p) and v['delta_sha256']==guard.sha256_bytes((x^y).tobytes())
        records.append(obj)
        n+=v['ccx']
    gc.collect()
    tic=time.time()
    print('official.start',folder.name,flush=True)
    r=official.verify(folder,format='kmb',shots_per_address=64)
    assert r['status']=='PASS' and r['batch_size']==J and r['num_circuits']==math.ceil(75/J)
    assert r['verified_shots']==len(y0)*64 and r['resources']['angles_toffoli_per_pass']==n
    assert r['resources']['angles_qubits']==max(rec['proof']['qubits'] for rec in records)<=128
    for obj in records:
        obj['verify']=dict(**obj['proof'],verified=True,method='official.verify family + decoded endpoint proof',
                 shots_per_addr_per_dir=64,word_errors=0,phase_errors=0,selection_errors=0,scratch_errors=0,
                 submission_sha256=r['submission_sha256'])
        dump(folder/('angle_k_%d.json'%obj['k']),obj)
    dump(folder/'timing.json',dict(peak_bytes=peak(),seconds=time.time()-tic))
    dump(folder/'official.json',r)
    print(folder.name,'PASS',n,r['score'],r['num_qubits'],peak(),time.time()-tic,flush=True)

def bench(J,b=3,kind='random',k=1,key=main):
    data,meta=regauge(key,J,kind)
    _,x,y=list(batches(data['angle_words'],J))[k]
    folder=W/f'bench_{key}_J{J}_{kind}_{b}'
    folder.mkdir(exist_ok=True)
    dump(folder/'gauge.json',meta)
    raw,cm=compile145(x,y,b,1450+k,slack=10 if J<=6 else 7)
    print('synth',J,b,cm['stages'],cm['seconds'],flush=True)
    save(folder,k,x,y,raw,cm)

if __name__=='__main__':
    for job in sys.argv[1:]:
        try:
            if job.startswith('f'):
                parts=job[1:].split(',')
                family(parts[1] if len(parts)>1 else main,int(parts[0]),parts[2] if len(parts)>2 else 'random')
            else:
                args=job.split(',')
                bench(*[int(z) if z.isdigit() else z for z in args])
        except Exception:
            print('FAIL',job,flush=True)
            traceback.print_exc()



