# SPDX-License-Identifier: Apache-2.0
"""Nonuniform transitions, linked by a strict B0, official trajectory recovery."""
from common150 import *
from engine47_v10 import compile_47_v10
from verify136 import verify_family_64shot,prove_symbolic,decode_kmb,serialize_ops
import gc
g.assert_cap()
profiles={20:[0,0,0,5,5],16:[0,0,2,6,6],14:[0,0,4,6,6],12:[0,0,6,6,6]}
omit={15:[],14:[15],13:[14,15],12:[9,11,13]}
def fixture(A,p):
    m=30-sum(p);mask=((1<<np.array(p))-1).astype('u1')
    rng=np.random.default_rng(A*10000+m)
    h=np.arange(A)//16
    car=rng.integers(2,size=(h[-1]+1,5),dtype='u1')[h]
    def high():return rng.integers(64,size=(h[-1]+1,5),dtype='u1')[h]&mask
    def endpoint(H):
        a=(rng.integers(64,size=(A,5),dtype='u1')&~mask)|H
        return a|(((a>>5)^car)<<6)
    H=high(); x=endpoint(H)
    yield 'prep',np.zeros_like(x),x,{}
    for shared in (True,False):
        for L in (15,14,13,12):
            if not shared:H=high()
            y=endpoint(H)
            d=x^y
            for i in omit[L]:
                ix=np.array([j for j in range(i) if i&j==j])
                rows=np.arange(i,A,16)
                d[rows]=np.bitwise_xor.reduce(d[rows[:,None]-i+ix],axis=1)
            y=x^d
            assert np.array_equal(y&mask,H) and np.array_equal(((y>>5)^(y>>6))&1,car)
            yield ('S' if shared else 'I')+str(L),x,y,dict(shared=shared,A=A,L=L,p=p,m=m)
            x=y
def compile_one(key,x,y,extra):
    raw,meta,mode=compile_47_v10(x,y,mode='planted' if np.any(x) else 'strict',n_gl11=0,max_ccz=0)
    if extra:
        assert meta['L']==extra['L'] and meta['rank']==extra['m'],meta
        assert meta['n_planted_high']==(35-extra['m'] if extra['shared'] else 5),meta
    nq,ops=decode_kmb(raw)
    assert nq<=128 and raw==serialize_ops(ops) and not any(op[0]=='Z_POW' for op in ops)
    prove_symbolic(ops,nq,x,y,mode=mode)
    rejected=[]
    def reject(k,bad,t=y):
        try:prove_symbolic(bad,nq,x,t,mode=mode)
        except (IndexError,AssertionError,ValueError):rejected.append(k);return True
        return False
    for op in [('X',0),('X',11),('X',45),('X',nq-1),('CX',11,12),('Z_POW',0,0.5),('HMR',11,0),('Z',0,0)]:
        assert reject(str(op),ops+[op])
    for tag in ['CCX','HMR','CZ']:
        assert any(reject('remove '+tag+' '+str(i),ops[:i]+ops[i+1:]) for i,p in enumerate(ops) if p[0]==tag)
    bad=y.copy();bad[-1,-1]^=1
    assert reject('last word',ops,bad)
    assert len(rejected)>=11
    Path(f'kmb/{key}.kmb').write_bytes(raw)
    np.savez(f'fixtures/{key}.npz',prev=x,nxt=y)
    info=dict(key=key,extra=extra,meta=meta,mutations=rejected,sha256=g.sha256_bytes(raw),fixture=g.sha256_file(f'fixtures/{key}.npz'),qubits=nq)
    print(key,meta['expected_one_way'],nq,g.peak_rss_bytes(),flush=True)
    return raw,info
def group(A,m):
    tag=f'A{A}_m{m}'
    if Path(f'proofs/{tag}.json').exists():return
    parts=[]; words=[];details=[]
    for suffix,x,y,extra in fixture(A,profiles[m]):
        key=tag+'_'+suffix
        raw,rec=compile_one(key,x,y,extra)
        parts.append(raw);words.append(y);details.append(rec);gc.collect()
    table=np.hstack(words)
    fam=verify_family_64shot(parts,table,salt_prefix='158-'+tag,repeats=16)
    assert fam['verified'] and fam['shots_per_addr_per_dir']==64 and fam['max_qubits']<=128
    assert not any(fam[k] for k in ['word_errors','phase_errors','scratch_errors','selection_errors','z_pow','total_ccz_if'])
    assert fam['expected_one_way_pass']==fam['observed_mean_one_way_pass']
    for r,v in zip(details,fam['records'],strict=True):
        assert r['sha256']==v['sha256'] and v['ccx']==r['meta']['expected_one_way']
    print('OFFICIAL',tag,fam['seconds'],g.peak_rss_bytes(),flush=True)
    g.safe_dump_json(f'proofs/{tag}.json',dict(official=fam,details=details,peak=g.peak_rss_bytes()))
if __name__=='__main__':
    for A in map(int,sys.argv[1:]):
        for m in [16,20,14,12]:group(A,m)


