# SPDX-License-Identifier: Apache-2.0
"""Release receipts for canonical files. Rank both physical and payload words."""
import sys, subprocess, os, json
from pathlib import Path
from readback import np, digest, HERE, PINS, dm
from scoreboard import batches, physical_mixed, cost
from verify_tables import ranks, rank
from schedule import plant_sign_gauge
from orientation import frame, controls, planted_shift, SEED
from physics import savejson, decode
from codes import parity

def readback(path):
    out=subprocess.check_output([sys.executable,'-B','-u',str(HERE/'readback.py'),str(path)],
        text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    r=json.loads(out)
    assert r['archive_sha256']==digest(path) and r['canonical']
    assert r['process']['pid']!=os.getpid() and not r['process']['torch_imported']
    assert r['input_sha256']==PINS and r['expanded_rows_match']
    assert r['process']['peak_host_bytes']<500000000
    return r

def exact_fan(q,m,maps):
    # Reconstruct each low-six-bit transition in both directions. The redundant
    # seventh output bit is identical to bit 5, except the planted initial gauge.
    x=((q.reshape(len(q),15,5)&63).astype('i8'))@(1<<(6*np.arange(5)))
    prev=np.zeros(len(q),'i8')
    a=np.arange(len(q))
    for k,v in enumerate(maps):
        d=x[:,k]^prev
        z=((d[:,None]>>np.array(v['kept'],int))&1)@(1<<np.arange(v['m']))
        pred=np.asarray(v['G'])[a//m]^np.asarray(v['L'])[a%m]
        for j,t in enumerate(v['fan']):
            pred^=(np.bitwise_count(z&t).astype('i8')&1)<<j
        assert np.array_equal(pred^prev,x[:,k]) and np.array_equal(pred^x[:,k],prev)
        prev=x[:,k]

def ledger(path,r,meta):
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];tree=z['tree_edges'];shape=z['W'].shape
        assert np.array_equal(z['U'],decode(q[76:],tree).reshape(*shape[:2],76))
    n=len(q);idx=np.arange(n)
    assert n==76+shape[0]*shape[1]<=1473
    assert np.array_equal(q>>6,(q>>5)&1)
    seed=meta.get('gauge_seed',SEED)
    g=controls(n,seed);off=planted_shift(n,seed)
    assert meta.get('gauge',g)==g
    post,u=plant_sign_gauge(q,tree,5,g)
    post=post.astype('u1')
    alt,_,sign=frame(q,tree,off)
    assert np.array_equal(post,alt)
    err=np.max(abs(u-sign[:,None]*dm.reconstruct_u_vectors(q.astype('f8')/64,tree)))
    assert err<1.e-13
    out=cost(shape,r['official']['lambda_eff'])
    out.update(sha256=digest(path),strict=r['gate'],passes_chemistry=r['passes_chemistry'],
        gauge=g,gauge_seed=seed,maximum_sign_equivalence_error=err,transition_decodes_per_layout=30*n,
        score_certified=False,post_sign_sha256=__import__('hashlib').sha256(post.tobytes()).hexdigest())
    fans={}
    for bank in (8,16):
        for label,words,offset in [('input',q,0),('post_sign',post,off)]:
            widths=ranks(words,bank)
            assert widths==physical_mixed(words,bank)
            col=f'{label}_m{bank}'
            out[col]=widths
            low=(words^offset).astype('u1')
            maps=batches(low,bank)
            assert [v['m'] for v in maps[1:]]==widths[1:]
            exact_fan(low,bank,maps)
            fans[col]=maps
    active=[j for j in range(1,15) if out['post_sign_m16'][j]<=24]
    order=np.array(meta['order'])
    b=shape[1]
    assert np.array_equal(np.sort(order),idx) and np.all(order[:76]<76)
    assert np.array_equal((order[76:]-76)//b,(idx[76:]-76)//b)
    assert meta['bank_size']==16 and meta['sha256']==out['sha256']
    assert meta['frame']=='post_sign' and sorted(p['batch'] for p in meta['plans'])==active
    for p in meta['plans']:
        k=p['batch'];P=np.array(p['P'],'u2')
        assert p['idx']==list(range(5*k-5,5*k+5))
        assert np.array_equal(P[:5],P[5:]) and rank(P[:5].flat)==p['k']==30-out['post_sign_m16'][k]
        lab=np.array(p['G'])[idx//16]^np.array(p['L'])[idx%16]
        assert np.array_equal(lab,p['labels']) and np.array_equal(parity(post[:,p['idx']],P),lab)
    out['followers']=active
    out['checks_replayed']=sum(p['k'] for p in meta['plans'])*n
    return out,fans

def verify_release(path,check_base=False,repeat=False,rec=None):
    path=Path(path).resolve()
    assert path.is_relative_to(HERE)
    original=json.loads(path.with_suffix('.json').read_text())
    r=readback(path) if rec is None else rec
    assert r['archive_sha256']==original['archive_sha256']==digest(path)
    assert original['official']==r['official'] and r['passes_chemistry'] and r['canonical']
    assert not r['process']['torch_imported'] and r['process']['pid']!=os.getpid()
    assert r['official']['lambda_eff']<=46.935
    assert max(r['official']['error_1'],r['official']['error_2'])<=.019985
    fn=path.with_suffix('.constraints.json')
    if check_base:
        assert r['gate']
        n=r['words'][0]
        meta=dict(sha256=digest(path),order=list(range(n)),edge_order=list(range(75)),
                  plans=[],gauge_seed=SEED,gauge=controls(n),bank_size=16,frame='post_sign')
        savejson(fn,meta)
    meta=json.loads(fn.read_text())
    out,fans=ledger(path,r,meta)
    if repeat:
        assert json.loads(path.with_suffix('.official.json').read_text())['official']==r['official']
        assert json.loads(path.with_suffix('.widths.json').read_text())==out
        assert json.loads(path.with_suffix('.fans.json').read_text())==fans
    else:
        savejson(path.with_suffix('.official.json'),r)
        savejson(path.with_suffix('.widths.json'),out)
        savejson(path.with_suffix('.fans.json'),fans)
    print(path.name,'CPU',r['process']['pid'],'m16',out['post_sign_m16'],r['official'],flush=True)
    return r,out
if __name__=='__main__':
    files=sorted(HERE.glob('submission_*.npz'))
    assert files and 'torch' not in sys.modules
    proc=subprocess.Popen([sys.executable,'-B','-u','readback.py','--stream'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    report=[]
    for f in files:
        print(json.dumps(str(f)),file=proc.stdin,flush=True)
        rec=json.loads(proc.stdout.readline())
        r,out=verify_release(f,repeat=True,rec=rec)
        report.append(r)
    proc.stdin.close()
    assert proc.wait()==0 and 'torch' not in sys.modules
    savejson(HERE/'final_readbacks.json',report)
