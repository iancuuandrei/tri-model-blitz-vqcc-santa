# SPDX-License-Identifier: Apache-2.0
"""Generate and score each row independently. Run one Windows process only."""
from lab import *
import cp_solver as sol
import recover
import gzip, traceback
def pyvalue(item):
    if isinstance(item,np.ndarray):return item.tolist()
    return item.item()
def show(c,n,M,raw):
    f=BASE[c]
    q,e,w,o=inputs(f)
    h0=np.load('h0.npy')
    H=sol.stiffness(q,e,w,o,dm,h0)
    z,t,v,b,h,info=sol.prepare_layout(q,e,w,o,H,n,M,dm)
    stem=f'{c}_{n}_{M}'
    path=Path(f'charts/{stem}.json')
    meta=dict(chart=info,base=sha(f),q=digest(z),edge=digest(t),W=digest(v),pid=os.getpid())
    if not path.exists():
        meta['official']=assess(z,t,v,b,raw)
        meta['peak_bytes']=rss()
        assert max(abs(meta['official'][k]-read('bases.json')['bases'][str(c)][k]) for k in ('error_1','error_2','lambda_eff'))<1.e-10
        save(path,meta)
        print('symmetry',stem,info['row_proxy'],info['sign_max'],rss(),flush=True)
    else:
        old=read(path)
        assert all(meta[k]==old[k] for k in meta if k!='pid')

    methods=sol.VARIANTS[:5] if M==32 else sol.VARIANTS[5:]
    for budget in (149,183,135,170):
        for method in methods:
            tag=f'{c}_{n}_{method}_{budget}'
            receipt=Path(f'rows/{tag}.json')
            if receipt.exists():continue
            tm=time.perf_counter()
            y,plans,proxy=sol.project(z,h,n,method,budget)

            w1,o1,diagnosis=v,b,dict(mode='frozen')
            planfile=Path(f'plans/{tag}.json.gz')
            content=json.dumps(plans,default=pyvalue,separators=(',',':')).encode()
            planfile.write_bytes(gzip.compress(content,compresslevel=2,mtime=0))
            # Only save the suffix. Prefix, chart and W refit replay deterministically.
            np.save(f'plans/{tag}.npy',y[:,5*(14-n):])
            sk=time.perf_counter()
            vals=assess(y,t,w1,o1,raw)
            record=dict(tag=tag,c=c,n=n,M=M,method=method,budget=budget,chart_file=str(path),chart_sha256=sha(path),
                table_sha256=digest(y),fitted_W=digest(w1),offset=digest(o1),plan_sha256=sha(planfile),
                H=proxy,fit=diagnosis,official=vals,ccx=[p['basis']+p['rank'] for p in plans],
                ranks=[p['rank'] for p in plans],basis=plans[0]['basis'],s=signed_bits(plans),pid=os.getpid(),
                solve_seconds=sk-tm,eval_seconds=time.perf_counter()-sk,peak_bytes=rss())
            save(receipt,record)
            print(tag,*(round(vals[k]*1e3,4) for k in ('error_1','error_2')),round(vals['lambda_eff'],5),vals['passes'],round(sk-tm,3),round(time.perf_counter()-sk,3),rss(),flush=True)
def signed_bits(plans):return 7 if plans[0]['s']==128 else 6
if __name__=='__main__':
    for s in ('charts','rows','plans'):Path(s).mkdir(exist_ok=True)
    print(os.getpid(),rss(),flush=True)
    raw=reference()
    for n in (1,2,4,8,14):
        for c in (42,37):
            for M in (32,16):show(c,n,M,raw)
    save('sweep_done.json',dict(peak_bytes=rss(),pid=os.getpid(),rows=len(list(Path('rows').glob('*.json')))))

