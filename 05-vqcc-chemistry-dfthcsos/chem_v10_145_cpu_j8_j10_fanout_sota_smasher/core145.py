# SPDX-License-Identifier: Apache-2.0
"""Clean-room variable-J gauge and guarded serial verification for FeMoCo76o113e."""
import guard140 as guard
guard.setup_apache_paths()
import os,sys,json,itertools,math,time,gc
from pathlib import Path
import numpy as np
from dfthcsos import verify as official
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from verify136 import serialize_ops,verify_single_kmb
from native import Emit,Lin,broadcast,dot,each,pack
from guard140 import WORK_DIR as W, safe_dump_json as dump,peak_rss_bytes as peak,sha256_file as sha
assert __debug__ and Path.cwd().resolve()==W
assert 'torch' not in sys.modules
sources={key:guard.SOTA_DIR/'chem_v10_a100_overnight'/sub for key,sub in [
('12_111_35','job04d_winners/12_111_35/base_car5.npz'),
('11_127_35','job04c_winners/11_127_35/candidate.npz'),
('11_127_37','job04c_winners/11_127_37/candidate.npz')]}
main='12_111_35'

def make_carJ_rows(A,J,kind='random'):
    h=np.arange((A+15)//16)
    X=((h[:,None]>>np.arange(7))&1).astype('u1')
    sp=Lin()
    for b in [np.ones(len(h),'u1'),*X.T]: assert sp.add(pack(b))
    rng=np.random.default_rng(A+J*113+145)
    rows=[]
    if kind=='quad':
        candidates=(X[:,a]&X[:,b] for a,b in itertools.combinations(range(7),2))
    else:
        candidates=(rng.integers(0,2,len(h),'u1') for _ in range(100))
    for c in candidates:
        if sp.add(pack(c)):rows.append(c)
        if len(rows)==J:break
    assert len(sp)==8+J
    return np.stack(rows,1)[np.arange(A)>>4]

def regauge(key,J,kind):
    src=sources[key]
    with np.load(guard.ensure_clean_path(src),allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    t=data['tree_edges']
    x=data['angle_words']
    side_matches=bool(np.array_equal(t,np.load(src.with_name('tree.npy'),allow_pickle=False)))
    car=make_carJ_rows(len(x),J,kind)
    before=reconstruct_u_vectors(x/64.,t)
    work=before.copy()
    y=np.zeros_like(x)
    for k in reversed(range(75)):
        a,b=t[k]
        u,v=work[:,a],work[:,b]
        sign=np.where((u<0)|((u==0)&(v>0)),-1.,1.)
        angle=np.rint(np.arctan2(v*sign,abs(u))*(64/np.pi)).astype('i4')
        tie=angle==32
        sign[tie]*=-1
        angle[tie]=-32
        c=car[:,k%J]
        y[:,k]=(angle+64*c)%128
        work[:,a]=np.hypot(u,v)*sign*np.where(c,-1.,1.)
    assert np.array_equal(((y>>6)^(y>>5))&1,car[:,np.arange(75)%J])
    after=reconstruct_u_vectors(y/64.,t)
    err=float(np.max(abs(1-abs(np.sum(before*after,axis=1)))))
    assert err<1e-12
    data['angle_words']=y
    return data,dict(base=key,external_tree_matches=side_matches,source=str(src),source_sha256=sha(src),kind=kind,J=J,
                     max_projective_error=err,carrier_rank=J,carrier_sha256=guard.sha256_bytes(car.tobytes()))

def batches(y,J):
    padded=np.pad(y,[(0,0),(0,(-75)%J)])
    x=np.zeros((len(y),J),'u1')
    for k,z in enumerate(np.split(padded,padded.shape[1]//J,axis=1)):
        yield k,x,z
        x=z

def init(folder,key,J,kind):
    folder.mkdir(exist_ok=True,parents=True)
    data,meta=regauge(key,J,kind)
    np.savez(folder/'submission.npz',**data)
    np.save(folder/'tree_edges.npy',data['tree_edges'])
    dump(folder/'gauge.json',meta)
    return data['angle_words']

def save(folder,k,x,y,raw,meta):
    path=folder/f'angle_k_{k}.kmb'
    v=verify_single_kmb(raw,x,y,mode='trajectory',salt=f'145-{folder.name}-{k}',repeats=8)
    assert sum(meta['components'].values())==v['ccx']
    assert v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=10
    path.write_bytes(raw)
    assert v['sha256']==sha(path)
    dump(path.with_suffix('.json'),dict(k=k,compiler=meta,verify=v,peak_bytes=peak()))
    print(folder.name,k,'VERIFIED',v['ccx'],meta['components'],v['qubits'],'peak',peak(),flush=True)

def finish(folder):
    gc.collect()
    with np.load(folder/'submission.npz') as z:
        words=z['angle_words']
    J=json.loads((folder/'gauge.json').read_text())['J']
    n=0
    for k,x,y in batches(words,J):
        p=folder/f'angle_k_{k}.kmb'
        rec=json.loads(p.with_suffix('.json').read_text())['verify']
        assert sha(p)==rec['sha256'] and rec['delta_sha256']==guard.sha256_bytes((x^y).tobytes())
        assert rec['ccz_if']==0
        n+=rec['ccx']
    tic=time.time()
    r=official.verify(folder,format='kmb',shots_per_address=64)
    assert r['status']=='PASS' and r['batch_size']==J and r['num_circuits']==math.ceil(75/J)
    assert r['resources']['angles_toffoli_per_pass']==n
    assert r['verified_shots']==len(words)*64
    dump(folder/'official.json',r)
    dump(folder/'timing.json',dict(peak_bytes=peak(),seconds=time.time()-tic))
    print(folder.name,'PASS',r['score'],r['num_qubits'],peak(),time.time()-tic,flush=True)

def smoke(J):
    folder=W/f'smoke{J}'
    table=init(folder,main,J,'quad')
    for k,x,y in batches(table,J):
        e=Emit()
        e.free=set(range(11+7*J,128))
        delta=x^y
        def walk(mask,i,a):
            if a>=len(delta):return
            if i<0:
                e.lin(mask,sum(int(z)<<(7*j) for j,z in enumerate(delta[a])))
            elif a+(1<<i)>=len(delta):
                walk(mask,i-1,a)
            else:
                t=e.scratch(mask,1<<i,'qrom')
                walk(1<<t,i-1,a+(1<<i))
                walk(mask^(1<<t),i-1,a)
                e.undo(t,mask,1<<i)
        walk(1<<128,10,0)
        raw=serialize_ops(e.ops,j=J)
        save(folder,k,x,y,raw,dict(components=e.stats))
        del e
    finish(folder)

if __name__=='__main__':
    for j in (8,10):smoke(j)

