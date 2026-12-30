# SPDX-License-Identifier: Apache-2.0
"""Compile exact post-sign words and replay every emitted operation independently."""
from static82 import *
from trace80 import verify_trace
import gzip

REF={'ref_low24_02':(2,24,12),'ref_low16_02':(2,16,12),
     'ref_j24_12':(1,24,12),'ref_j22_12':(1,22,12),'ref_end18':(1,18,12),
     'ref_limit16':(1,16,12),'ref_j30_6':(1,30,6),'ref_j22_6':(1,22,6)}
def spec(name):
    if name in REF:return REF[name]
    meta=json.loads(Path('results/'+name+'.json').read_text())
    return meta['n'],meta['m'],meta['L']
def evidence(q,r):
    assert sha(r['trace'])==r['trace_sha256']
    tr=json.loads(gzip.decompress(Path(r['trace']).read_bytes()))
    k=r['k']; p=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5]); t=q[:,5*k:5*k+5]
    assert np.array_equal(tr['prev'],p) and np.array_equal(tr['post'],t)
    a=verify_trace(tr['ops'],p,t)
    assert a['killed']==a['mutations']==6 and a['checked']==2946 and 0<a['nq']<=128 and a['hmr']>0
    assert all(r[key]==v for key,v in a.items())
    assert r['post']==hasharr(t) and r['prev']==hasharr(p)
    return a
def make(name,policy='full'):
    n,m,L=spec(name)
    path='tables/'+name+'.npz'
    q=np.load(path)['angle_words']
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    key='results/'+name+'_'+policy+'.json'
    if Path(key).exists():
        old=json.loads(Path(key).read_text())
        assert old['archive_sha256']==sha(path)
        for r in old['rows']:evidence(q,r)
        return old
    if policy not in ('full','suffix','beam','strong'):raise ValueError(policy)
    rows=[]
    for k in range(0 if policy in ('full','strong') else 15-n,15):
        if k>=15-n:
            assert modes(q[:,5*k-5:5*k],q[:,5*k:5*k+5])==(m,L)
        if k>=15-n and L==6:
            r=emit_static(q,k)
        else:
            r=emit(q,k,beam=8 if policy in ('beam','strong') else 0,fast=policy not in ('beam','strong'))
        evidence(q,r)
        rows.append(r)
    rec=dict(name=name,policy=policy,archive_sha256=sha(path),rows=rows,peak=check(),n=n,m=m,L=L,
             ccx=sum(v['ccx'] for v in rows),max_q=max(v['nq'] for v in rows),
             HMR=sum(v['hmr'] for v in rows),killed=sum(v['killed'] for v in rows),
             checked=sum(v['checked'] for v in rows),FWD=True,REV=True,clean_scratch=True,
             phases_cancel=True,addresses=1473,full_pass=len(rows)==15)
    print(name,policy,rec['ccx'],rec['max_q'],rec['killed'],flush=True)
    save(key,rec)
    return rec
if __name__=='__main__':
    for cli in sys.argv[1:]:
        policy,group=cli.split(':')
        if group=='curve':
            group=['ref_j24_12','A_42_2_24_12','A_37_2_24_12']+[f'A_42_{n}_24_12' for n in (4,6,8,11)]
        elif group=='rest':
            group=list(REF)+[p.stem for p in Path('tables').glob('*.npz') if len(p.stem.split('_'))==5 and p.stem[0].isupper()]
            group=[name for name in group if not Path('results/'+name+'_full.json').exists()]
        else:group=[group]
        for name in group:make(name,policy)
    check()
