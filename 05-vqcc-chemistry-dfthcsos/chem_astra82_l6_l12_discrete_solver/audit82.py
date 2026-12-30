# SPDX-License-Identifier: Apache-2.0
"""Create exact receipt CSVs and replay every trace linked by the report."""
from score82 import *
from trace80 import verify_trace
from cost80 import csvwrite,costs,budget
from pilot82 import BASELINE
from v7_tools80 import modes
import bank_solver82 as bank
import gzip
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def read(name):return load('results/'+name+'.json')
def receipt(name):return load('receipts/'+name+'.json')
base=receipt(Path(BASE).stem)['official']
resources=costs((11,127,42))
Q=resources['Q'];T=resources['T_nl']
assert (Q,T)==(407,6935)
checked={};archives={};files={};linked={}
def point(name,m,L,n,policy):
    rec=receipt(name);v=rec['official']
    path=Path(rec['archive'])
    assert rec['sha256']==sha(path)
    q=np.load(path)['angle_words'];assert rec['angle_sha256']==hasharr(q)
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    e=np.load(path)['tree_edges']
    assert np.array_equal(plant(plant(q,e,GA*0),e,GA),q)
    assert rec['passed']==passed(v) and v['gap_in_domain']
    d=1000*(v['error_2']-base['error_2'])
    row=dict(id=name,protocol=policy,m=m,L=L,followers=n,e1_mHa=v['error_1']*1000,e2_mHa=v['error_2']*1000,
        delta_e2_mHa=d,mean_delta_per_follower=d/n if n else '',Lambda=v['Lambda'],E_gap=v['E_gap'],E_SOS=v['E_SOS'],
        lambda_eff=v['lambda_eff'],gap_in_domain=v['gap_in_domain'],chemistry_pass=rec['passed'],
        archive=path.as_posix(),sha256=rec['sha256'],receipt='receipts/'+name+'.json')
    archives[name]=dict(archive=path.as_posix(),sha256=rec['sha256'],receipt_sha256=sha(row['receipt']),metrics=v,
                     post_sign_sha256=hasharr(q),pure_M16=True,roundtrip=True,peak=rec['peak'])
    if n:
        meta=read(name)
        if 'P' not in meta:meta=read(meta['source'])
        P=np.array(meta['P'],'u1')
        for k in range(15-n,15):
            a,b=q[:,5*k-5:5*k],q[:,5*k:5*k+5]
            assert modes(a,b)==(m,L) and modes(a,b,physical=True)==(m,L)
            bank.materialize(bank.pack5(a^b),P,L)
    return row,q
def verify_one(trace,prev,post):
    p=trace['trace'];assert sha(p)==trace['trace_sha256']
    assert trace['prev']==hasharr(prev) and trace['post']==hasharr(post)
    if p not in checked:
        obj=json.loads(gzip.decompress(Path(p).read_bytes()))
        assert np.array_equal(obj['prev'],prev) and np.array_equal(obj['post'],post)
        r=verify_trace(obj['ops'],prev,post)
        assert all(r[k]==trace[k]==obj['stats'][k] for k in r)
        assert r['nq']<=128 and r['mutations']==r['killed']==6 and r['checked']==2946
        checked[p]=dict(**r,sha256=trace['trace_sha256'])
    return checked[p]['ccx']
def evidence(name,key):
    p='results/'+name+'_'+key+'.json'
    files[p]=sha(p)
    return load(p)
def single(name,m,L,policy):
    row,q=point(name,m,L,1,policy)
    a=evidence(name,'angle');assert row['sha256']==a['archive_sha256']
    standard=a['rows'][0];p=q[:,65:70];z=q[:,70:]
    r=standard;orig=verify_one(r,p,z)
    if L in (6,8):
        other=evidence(name,'static')
        if verify_one(other,p,z)<=orig:r=other
    alt=a['alternative_no_gauge']
    no_g=verify_one(alt,p,z) if alt else ''
    saved=base_cc-r['ccx']
    weight=read(f'k_{m}_{L}') if policy in ('matched','extra') else read(name)
    if policy=='pair_polish':weight=read(weight['source'])
    if policy=='extended':weight=read(f'pair_{m}_{L}')
    row.update(angle14_ccx=r['ccx'],solver=r['solver'],ccx_80_or_eight=orig,narrow_no_gauge_ccx=no_g,
       saved_vs_unlocked=saved,saved_ccx_per_mHa=saved/row['delta_e2_mHa'],width=r['nq'],hmr=r['hmr'],
       mutations_killed=r['killed'],before_permutation_H=weight['before'],after_permutation_H=weight['after'],
       H_reduction_pct=100*(1-weight['after']/weight['before']),trace=r['trace'],trace_sha256=r['trace_sha256'])
    linked[name]=[r['trace']]
    return row
def multi(name,m,L,n,policy,optimized=False):
    row,q=point(name,m,L,n,policy)
    a=evidence(name,'pass' if optimized else 'fast')
    assert a['archive_sha256']==row['sha256'] and len(a['rows'])==15
    vals=[];p=np.zeros_like(q[:,:5]);back=[]
    for k,r in enumerate(a['rows']):
        assert k==r['k']
        z=q[:,5*k:5*k+5]
        vals.append(verify_one(r,p,z));back.append((p,z));p=z
    for z,b in reversed(back):
        assert np.array_equal(p,b);p=z
    assert not p.any()
    cc=sum(vals);assert cc==a['ccx']
    score=row['lambda_eff']*Q*(2*cc+T)
    row.update(pass_ccx=cc,loaders=' '.join(map(str,vals)),width=a['max_q'],hmr=sum(r['hmr'] for r in a['rows']),
       mutations_killed=a['mutations'],Q=Q,T_nonloader=T,formal_product_M=score/1e6,
       eligible_projection_M=score/1e6 if row['chemistry_pass'] else '',
       beats_276_91M=bool(row['chemistry_pass'] and score<276910000),
       beats_243_73M=bool(row['chemistry_pass'] and score<243730000),
       pass_receipt=f"results/{name}_{'pass' if optimized else 'fast'}.json")
    linked[name+'_'+policy]=[r['trace'] for r in a['rows']]
    print('verified',name,cc,rss(),flush=True)
    return row
def publish():
    global base_cc
    row,q=point('gauge',30,15,0,'control')
    base_cc=verify_one(evidence('gauge','angle')['rows'][0],q[:,65:70],q[:,70:])
    assert base_cc==276
    singles=[single(f'f1_{m}_{L}',m,L,'matched') for m,L in BASELINE]
    csvwrite('single_follower_pareto.csv',singles)
    extra=[single('try'+str(m),m,15,'extra') for m in (24,22)]
    for m,L in [(24,12),(22,12),(30,6),(22,6)]:
        name=f'pair_{m}_{L}'
        if Path('results/'+name+'_angle.json').exists():extra.append(single(name,m,L,'pair'))
    csvwrite('single_recovery.csv',extra)
    multirows=[]
    for family,m in [('tail',24),('wide',22)]:
        last_n=0;last=0.
        for n in [1,2,4,6,8,10,11]:
            row=multi(f'{family}{n:02d}',m,15,n,family)
            row['marginal_e2_per_follower']=(row['delta_e2_mHa']-last)/(n-last_n)
            last_n=n;last=row['delta_e2_mHa']
            multirows.append(row)
    for name,m,n,mode,flag in [('extra06',24,6,'extra',False),('extra06',24,6,'optimized',True),('rev22',22,2,'extra',False)]:
        row=multi(name,m,15,n,mode,flag)
        row['marginal_e2_per_follower']=''
        multirows.append(row)
    csvwrite('multi_follower_scaling.csv',multirows)
    stress=[]
    for m,L in [(24,15),(24,12),(24,10),(24,8),(22,6)]:
        row=multi(f'f2_{m}_{L}',m,L,2,'frozen_D14')
        one=next(v for v in singles if (v['m'],v['L'])==(m,L))
        row['one_follower_e2_mHa']=one['e2_mHa']
        row['second_increment_mHa']=row['e2_mHa']-one['e2_mHa']
        stress.append(row)
    csvwrite('stress_slopes.csv',stress)
    shape=[]
    for dims in [(11,127,42),(11,127,37),(10,127,43),(28,63,24)]:
        v=costs(dims)
        shape.append(dict(shape='/'.join(map(str,dims)),Q=v['Q'],T_nonloader=v['T_nl'],
            lambda_assumption=46.94,**{f'budget_below_{m}M':budget(v['Q'],v['T_nl'],46.94,m) for m in [276.91,243.73,243,195]}))
    csvwrite('shape_budgets.csv',shape)
    save('results/verifications.json',dict(archives=archives,passes=linked,traces=checked,trace_receipts=files,peak=check()))
    assert not any(v['beats_276_91M'] for v in multirows+stress)
if __name__=='__main__':publish()


