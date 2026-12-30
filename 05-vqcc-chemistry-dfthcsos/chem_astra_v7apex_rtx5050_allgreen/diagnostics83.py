# SPDX-License-Identifier: Apache-2.0
"""Do not assign a model score to a chemistry miss. Price the structured transitions on the actual words."""
from emit import *
from tail83 import extend
from v7_tools80 import check_syndromes
from structured import check_quad,check_six
from orientation import planted_shift
def diagnostics():
    rows=[]
    for stage in ['checkp24','checkp22','recheckq22','outq20','recheckq18','recheckq16','outt14','outt12','outt10','outt8','outt8b','outt6']:
        src=Path('runs/Ds')/stage
        r=json.loads((src/'report.json').read_text())
        rec=r['best'];p=src/'candidates'/rec['stage']/'candidate.npz'
        assert sha(p)==rec['archive_sha256']
        meta=json.loads((src/'plans.json').read_text())
        z=dict(np.load(p,allow_pickle=False))
        q,_=plant(z['angle_words'],z['tree_edges'])
        assert pure(q)==[0]*5
        w=widths(q,z['tree_edges'])
        L=r['L'];m=r['m'];nf=r['followers']
        if L==12:check_quad(q^planted_shift(len(q)),m,nf)
        if L==6:check_six(q^planted_shift(len(q)),meta['six'],m)
        if L==15:
            import chain
            chain.check(q,meta['plans'])
            targets=[x['batch'] for x in meta['plans']]
        else:targets=list(range(15-nf,15))
        observed=[w['loaders'][k] for k in targets]
        assert all(t['m']<=m and t['L']<=L for t in observed)
        r=dict(stage=stage,archive=str(p),sha256=sha(p),m=m,L=L,nf=nf,targets=targets,
               observed=observed,mixed_at_M16=pure(q),gate=rec['gate'],post_sign=rec['post_sign'])
        if L==6:
            # Price all 15 loaders on the failed pilot, and separately exclude
            # the five high-only gauges to reproduce the #80 comparator.
            x,y=q[:,65:70],q[:,70:75]
            G=((x>>6)^((x>>5)&1))[::16]
            ops,s=narrow(x,y,G,80,use_gauge=False)
            v=verify_trace(ops,x,y);assert v['ccx']==s['ccx']
            r.update(no_high_controls=v,loaders=[transition(q,k) for k in range(15)])
            r['ccx_pass']=sum(a['ccx'] for a in r['loaders'])
            r['last_ccx']=r['loaders'][-1]['ccx']
        if L==12:
            r['structured_traces']=[transition(q,k) for k in targets]
            r['last_ccx']=r['structured_traces'][-1]['ccx']
        rows.append(r);save('results/diagnostics.json',rows)
        print(stage,rec['gate'],r.get('ccx_pass'),r.get('last_ccx'),flush=True)
    check()
if __name__=='__main__':diagnostics()
