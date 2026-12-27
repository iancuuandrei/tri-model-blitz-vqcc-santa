# SPDX-License-Identifier: Apache-2.0
"""Verify every staged numerical checkpoint and produce the CPU research ledger."""
from audit import *
from refine import check
import csv
sys.path.insert(0,str(HERE/'ref71'))
from tables import addr
def read(f):return json.loads(Path(f).read_text())
def projected(q):
    z=batch_array(q)
    p=np.zeros_like(z[0]);av=affine(230)
    sols=[];hi,lo=addr(len(q),9);ix=np.argsort(10*hi+lo)
    for x in z:
        d=x^p;p=x
        v=mixed(d).reshape(229,-1)
        V=vectors(np.vstack((np.zeros((1,v.shape[1]),'u1'),v)))
        r=len(span(V))
        k=len(span(av+V))-len(av)
        v10=mixed(d[ix],10)
        m10=rank(v10.reshape(-1,30));r10=rank(v10.reshape(183,-1))
        m8=rank(v.reshape(-1,30))
        sols.append(dict(m8=m8,r8=r,m10=m10,r10=r10,hi_min=k,write_min=(r+1)//2,lo_min=4))
    return sols
def write(name,items):
    with open(name,'w',newline='',encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)
def receipts(p):
    r=read(p.with_suffix('.official.json'))
    assert sha(p)==r['sha256'] and r['pins']==pins
    m=r['metrics'];lam=m['lambda_eff']
    assert bool(r['passed'])==bool(m['gap_in_domain'] and 0<lam<=46.935 and max(m['error_1'],m['error_2'])<.020 and m['Lambda']>49 and m['E_gap']>3.914898)
    return dict(name=p.stem,passed=r['passed'],e1_mHa=m['error_1']*1e3,e2_mHa=m['error_2']*1e3,gap=m['E_gap'],
        in_domain=m['gap_in_domain'],Lambda=m['Lambda'],lambda_eff=lam,peak_RSS_bytes=r['system']['peak_RSS_bytes'],sha256=r['sha256'])
def cert(q,book):
    check(q,book['plans'],0)
    if 'global_H' in book:
        z=np.column_stack((bits(q),np.ones(len(q),'u1'),np.arange(len(q))[:,None]>>np.arange(11)&1)).astype('u1')
        assert not (z@np.array(book['global_H'],'u1').T&1).any()
    order=np.array(book['order2'])
    assert np.array_equal(np.sort(order),np.arange(1764)) and np.array_equal(order//63,np.arange(1764)//63)
def main():
    release=[];curves=[];extra={}
    for p in sorted(Path('.').glob('submission*.npz')):
        r=receipts(p)
        d=load(p)
        q=d['angle_words'];audit0=read(p.with_suffix('.audit.json'))
        a=audit0['summary'];assert a['sha256']==r['sha256']
        if p.with_suffix('.constraints.json').exists():
            book=read(p.with_suffix('.constraints.json'))
            assert book['sha256']==sha(p) and book['source_sha256']==sha(book['source'])
            cert(q,book)
        detail=projected(q);extra[p.stem]=detail
        assert [v['r8'] for v in detail]==a['delta_mixed']
        assert all(v['r8']==7*v['m8'] for v in detail)
        assert r['passed']
        path=p.with_suffix('.schedule71.json')
        sched=read(path) if path.exists() else {}
        if sched:
            assert sched['archive']==sha(p) and len(sched['rows'])==15
            assert sched['CCX']==sum(v['CCX'] for v in sched['rows'].values())
            assert [v['m10'] for v in detail]==[sched['rows'][str(i)]['output_rank'] for i in range(15)]
        low=sum(v['hi_min']+v['write_min']+v['lo_min'] for v in detail)
        release.append(dict(**r,raw_rank=a['rank'],active=a['rank_mod_affine'],local=sum(a['local']),conditional=sum(a['conditional']),delta=sum(a['delta']),
                        m8=sum(v['m8'] for v in detail),m8_hi=sum(a['delta_mixed']),min_m8=min(a['delta_mixed']),m10=sum(v['m10'] for v in detail),m10_hi=sum(v['r10'] for v in detail),
                        restricted_floor=low,CCX8_span=a['CCX8'],CCX8_anf=a['CCX8_anf'],CCX32=a['CCX32'],
                        sched71_core=sched.get('core'),sched71=sched.get('CCX'),score71_M=sched.get('score_M')))
    write('releases.csv',release);dump('mixed_details.json',extra)
    for p in sorted(Path('screen').glob('*.npz')):
        r=receipts(p)
        z=load(p);q=np.vstack((z['one'],z['q']));book=read(p.with_suffix('.json'))
        cert(q,book)
        a,_=audit(q,False)
        lam=r['lambda_eff'];score=lam*390*(5885+2*a['CCX8'])/1e6
        curves.append(dict(**r,rank=a['rank'],active=a['rank_mod_affine'],delta=sum(a['delta']),mixed_sum=sum(a['delta_mixed']),mixed_min=min(a['delta_mixed']),
                      proxy8=a['CCX8'],delta_ccx=a['CCX8']-5175,delta_e2_mHa=r['e2_mHa']-19.020458869225005,
                      score8_M_conditional=score,delta_score8_M_conditional=score-297.1442710489313))
    write('real_curve.csv',curves)
    summary=dict(physical_proposals=len(curves),gate_passes=sum(r['passed'] for r in curves),release_tables=len(release),
       max_official_RSS_bytes=max(r['peak_RSS_bytes'] for r in curves+release),system=stats(),pins=pins)
    dump('checks.json',summary)
    print(encode(summary),flush=True)
if __name__=="__main__":main()