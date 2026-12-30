# SPDX-License-Identifier: Apache-2.0
from measure import *
from frontier import modes
from cost80 import *
from trace80 import recheck
import gzip

def audit():
    z,m,q,e,w,o,y=strict()
    leader=json.load(open('results/strict_leaders.json'))
    folds=json.load(open('results/strict_fold.json'));asym=json.load(open('results/strict47.json'))
    v=json.load(open('results/strict_chem.json'));lam=v['post']['lambda_eff']
    assert v['post_sign_sha256']==m['post_sign_sha256']
    def route(rows):
        prev=np.zeros((len(y),5),'u1');back=[]
        for k,r in enumerate(rows):
            assert k==r['k']
            path=r['trace'];assert sha(path)==r['trace_sha256']
            a=json.loads(gzip.decompress(Path(path).read_bytes()))
            assert np.array_equal(a['prev'],prev)
            cur=y[:,k*5:k*5+5]
            assert np.array_equal(a['post'],cur)
            r['payload_m16'],r['L16']=modes(prev,cur)
            assert k==0 or r['payload_m16']==m['post_sign_m16'][k]
            assert recheck(path)['ccx']==r['ccx']
            back.append((prev,cur));prev=cur
        for a,b in reversed(back):
            assert np.array_equal(prev,b);prev=a
        assert not prev.any()
        cc=sum(r['ccx'] for r in rows)
        return dict(ccx_per_pass=cc,modeled_score=lam*(6935+2*cc)*407,
             ccx=[r['ccx'] for r in rows],max_q=max(r['nq'] for r in rows),
             mutations=sum(r['killed'] for r in rows),checked=sum(r['checked'] for r in rows),
             summed_hmr=sum(r['hmr'] for r in rows),rows=rows)
    chosen=route(leader+folds);other=route(leader+asym)
    rows=[]
    for shape in [(11,127,42),(11,127,37),(10,127,43),(28,63,24),(28,64,24),(22,64,24)]:
        c=costs(shape,5,lam)
        z=dict(shape='/'.join(map(str,shape)),Q=c['Q'],T_nl=c['T_nl'],lambda_eff=lam,
               cost_at_same_ccx=(c['T_nl']+2*chosen['ccx_per_pass'])*c['Q']*lam)
        for t in TARGET:
            b=c['CCX_max_'+str(t)];z['ccx_below_'+str(t)]=b
            z['remaining11_below_'+str(t)]=b-sum(chosen['ccx'][:4])
        rows.append(z)
    save('f11_strict11_audit.json',dict(input_sha256=m['sha256'],widths_sha256=sha('inputs/strict.widths.json'),
        chemistry=v,chemical_gate=passed(v['post']),official_salts_run=0,certified=False,score_kind='unmodified chemistry and official resource formula on symbolic gates',
        Q=407,T_outer=364,T_inner=4621,T_givens=1950,T_nl=6935,shape=[11,127,42],
        gauge=m['gauge'],source_bank=8,mixed_at_M16=[sum((v>>(2*i)&1)^(v>>(2*i+1)&1) for i in range(92)) for v in m['gauge']],
        m8=m['post_sign_m8'],m16=m['post_sign_m16'],L16=[r['L16'] for r in chosen['rows']],
        best_emitted=chosen,asymmetric_with_mixed_gauge_excluded_from_high_basis=other,beat_61=chosen['modeled_score']<277677784.49685113,
        conditional_same_total=rows,peak=check()))
    csvwrite('results/shape_sensitivity.csv',rows)
if __name__=='__main__':audit()
