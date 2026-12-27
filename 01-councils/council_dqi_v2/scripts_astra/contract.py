"""Independent arithmetic and audited source maps. Never imports/runs the verifier."""
from common import *
import math, csv, io, ast
import numpy as np
from statistics import fmean
M=4095;R=2016;N=102400;L=35
def weights():
    ns=np.arange(36,dtype=np.float64)
    diag=ns*((4096-2*R)/math.sqrt(R*(4096-R)))
    off=np.sqrt(ns[1:]*(4096-ns[1:]))
    mat=np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
    lam,v=np.linalg.eigh(mat)
    w=abs(v[:,-1]);w/=np.linalg.norm(w)
    assert np.max(np.abs(mat@w-lam[-1]*w))<1e-10
    return (w*w).tolist()
def logtail(k,p,n=N):
    if not p:return 0.
    # Descend from the largest summand at k, for p>k/n.
    z=1.;term=1.
    for j in range(k,0,-1):
        term*=j*(1-p)/((n-j+1)*p)
        z+=term
    return math.log(z)+math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)+k*math.log(p)+(n-k)*math.log1p(-p)
def cp(k):
    if k==0:return -math.expm1(-128*math.log(2)/N)
    lo,hi=k/N,1.
    for _ in range(64):
        mid=(lo+hi)/2
        if logtail(k,mid)>-128*math.log(2):lo=mid
        else:hi=mid
    return hi
def rep(p):
    return math.log(2)/-math.log(0.5+2*math.sqrt(p)) if p<1/16 else None
RR=rep(cp(0))
def score(q,t):return RR*q*q*t/1e9
def main():
    for path in pins:assert sha(path)==pins[path]
    src=VERIFY.read_text(encoding='utf8')
    assert len(src.splitlines())==501
    # Cover every line including comments, blank lines, imports and entry point.
    regions=[(1,51,'contract, doc, imports'),(52,106,'defaults and spec'),(107,129,'field and r'),
      (130,173,'R and CP'),(174,204,'eigenvector, scalar helper, bit layout'),(205,235,'validation'),
      (236,265,'actual batch distribution'),(266,292,'input constraints'),(293,309,'digest, salt'),
      (310,333,'worker plumbing'),(334,358,'verify, Z_POW, registers'),(359,393,'batch, restoration, phase and T'),
      (394,405,'seed streams and aggregation'),(406,416,'acceptance and mean'),(417,446,'returned score and metadata'),
      (447,501,'CLI and errors')]
    assert [j for i,k,_ in regions for j in range(i,k+1)]==list(range(1,502))
    ast.parse(src)
    w=weights()
    mu=sum(i*p for i,p in enumerate(w))
    with (OUT/'weights.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(('k','weight_squared','Pr_leq','expected_in_one_draw'))
        writer.writerows((i,p,sum(w[:i+1]),p*N) for i,p in enumerate(w))
    with archive(EVID) as e:
        totals=json.loads(e.read('release/draws/results.json'))
        out={}
        for name,n in (('official',3),('engine',5)):
            seen=[]
            for j in range(n):
                row=json.loads(e.read(f'release/draws/{name}-{j}.json'))
                assert row['circuit_sha256']==totals['sha256']
                assert row['verified_shots']==N and not row['value_errors']+row['phase_errors']
                t=sum(row['shot_operation_counts'][kind] for kind in ('CCX','CCZ','CSWAP'))/N
                assert t==row['toffoli_count'] and math.isclose(score(889,t)*1e9,row['score'],abs_tol=.001)
                assert abs(mu-row['mean_error_weight'])<1e-10
                seen.append(t)
            assert abs(fmean(seen)-totals[name]['mean_T'])<1e-7
            out[name]=seen
        assert out['engine'][:3]==out['official']
    with archive(ZIP) as z:
        tag=z.read('dependencies/kickmix/src/kickmix/id/id_tagging.h').decode()
        assert 'MAX_NUM_BITS = 500000000;' in tag
    assert '699050' not in src and '699_050' not in src
    base=fmean(out['official'])
    verdicts=[]
    lo,hi=0,6400
    while lo+1<hi:
        mid=(lo+hi)//2
        if logtail(mid,.0625)<-128*math.log(2):lo=mid
        else:hi=mid
    assert cp(lo)<1/16<=cp(hi)
    for k in (0,1,2,3,5,10,20,50,100,500,1000,lo,hi):
        p=cp(k);r=rep(p)
        verdicts.append(dict(k=k,eps=p,R=r,B=r*889**2*base/1e9 if r else None,
                            extra_T_to_offset=base*(1-RR/r) if r else None))
    budgets={}
    for q in (840,852,865,877,878,879,880,881,882,883,884,888,889,901):
        budgets[q]=dict(flat_B=score(q,base),width_budget_T=base*((889/q)**2-1),targets={})
        for b in (304.332,290,270):
            cap=b*1e9/(RR*q*q)
            budgets[q]['targets'][b]=dict(strict_T_cap=cap,needed_uniform_integer_saving=math.floor(base-cap)+1)
    st=totals['official']['stage_means']
    s3=st['converter']+st['converter_return']
    family={}
    for label,q,t in [('baseline',889,base),('minus_1422',889,base-1422),('free_4547',889,base-4547),
             ('remove_all_49_qubits',840,base),('screen_290_at_889',889,base-19000),
             ('screen_270_at_889',889,base-40000),('gauge_877_unchanged',877,base),('reference_swap_floor',1803,444*893),
             ('remove_S3_gross',889,base-s3),('full_F12_sweep',889,2*70*35*42+st['chien']),
             ('BM_fixed_36x2',889,2*70*(35+36)*42+st['chien']),
             ('bare_35_step_fixed_LU',889,(35*34*69//6)*42),
             ('add_6_to_218',889,base+6*32),('remove_1_all_3373',889,base-3373),
             ('free_4547_and_1422',889,base-4547-1422),('phase_and_npclose_free',889,base-15*218-33*338)]:
        family[label]=dict(Q=q,T=t,B=score(q,t))
    data=dict(sha256={p.name:v for p,v in pins.items()},regions=regions,receipts=out,mean_T=base,score_B=score(889,base),
        CP=verdicts,mean_weight=mu,weighted_tail={i:sum(w[:i+1]) for i in [0,1,2,3,10,15,16,17,18,19,20,24,27,29,30,31,32,33,34]},
        budgets=budgets,reference_n_iters=222,reference_mul_calls=2*sum(72+(i>=2) for i in range(222)),
        families=family,converter_T=s3,new_direct_cap={b:s3+budgets[889]['targets'][b]['strict_T_cap']-base for b in (304.332,290,270)},
        critical_gross={q:score(q,base-4547) for q in (889,895,896,901)})
    dump('contract.json',data)
    for k in ['mean_T','score_B','CP','mean_weight','weighted_tail','families','new_direct_cap','critical_gross']:print(k,data[k])
    for q in (840,877,884,889):print(q,budgets[q])
if __name__=='__main__':main()
