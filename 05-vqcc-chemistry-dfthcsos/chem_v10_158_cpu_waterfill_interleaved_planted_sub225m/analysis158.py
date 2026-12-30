# SPDX-License-Identifier: Apache-2.0
from schedule import *
import gc
def analyse(name,cont,alt):
    tag=name+('_continuous' if cont else '_7bit')+('_maxleaf' if alt else '')
    out=Path('runs')/(tag+'.json')
    if out.exists():return
    z=source(name,cont,alt);s=z['h'].sum(0)
    stats=dict(source=z['source_sha'],tree=z['ed'],B7=s.sum()*STEP156**2*1e6/12,layouts={},orders={})
    stats['actual7']=np.sum(z['h']*(z['x']-choices(z['x'],1,0))**2)*STEP156**2*1e6
    base=pack_order(z['ed'],s)
    orders=dict(measured=np.arange(75),schur=base)
    for i in range(3):orders['water'+str(i)]=interleave(z['ed'],z['h'],schedule_p(LAY['P11'],i))
    # Water-fill over a more moderate lane split. Reserve the five softest legal edges for B14.
    mild=np.r_[np.zeros(20,int),np.tile([1,2,2,2,3],4),np.tile([2,3,3,3,3],4),np.tile([2,3,3,4,4],2),[5]*5]
    orders['mild']=interleave(z['ed'],z['h'],mild)
    if alt:orders={k:v for k,v in orders.items() if k in ['schur','water0','mild']}
    for order,o in orders.items():
        t=time.monotonic();x,h,info=reorder(z,o);stats['orders'][order]=info
        C=setup_cost(x,h)
        for title,ms in LAY.items():
            if (cont or alt) and title not in ('P7','P9','P11','P11x'):continue
            table=stats['layouts'].setdefault(title,{})
            def record(label,p,shared):
                d=costs(C,h,p,shared);d.update(order=order,shared=shared)
                table[order+'_'+label+('_S' if shared else '_I')]=d
                return d
            for shared in (False,True):
                row=record('uniform',widths(ms,shared),shared)
                if order=='measured' and not alt and title in ('P7','P9','P11'):
                    oldres=json.loads((old/'chem'/('stats_'+tag+'.json')).read_text())['layouts']
                    ref=oldres[next(k for k in oldres if k.startswith(title))]['shared' if shared else 'independent']
                    for key in ('fixed','hybrid'):assert abs(row[key]-ref[key+'_ratio'])<1e-10
                for i in range(3 if len(ms)>1 else len(GRIDS[ms[0]])):
                    record('profile'+str(i),schedule_p(ms,i,shared),shared)
                if order=='measured':continue
                for mode in ('fixed','hybrid','actual'):
                    if mode=='actual' and (cont or alt):continue
                    p=dp(C,h,ms,shared,mode)
                    record('dp_'+mode,p,shared)
                if not shared and len(ms)>1 and not (alt or cont):
                    record('dp_compatible',dp(C,h,ms,True,'independent_lift'),False)
        del C;gc.collect()
        print(tag,order,round(time.monotonic()-t,2),g.peak_rss_bytes(),flush=True)
    for title,rows in stats['layouts'].items():
        for shared in ([False] if title.startswith('B14') else [False,True]):
            if alt or cont:continue
            eligible={k:r for k,r in rows.items() if r['shared']==shared and (shared or 'dp_compatible' in k or len(LAY[title])==1)}
            k=min(eligible,key=lambda j:eligible[j]['actual_ratio'])
            print(tag,title,'S' if shared else 'I',k,rows[k]['actual_ratio'],flush=True)
    g.safe_dump_json(out,stats)
if __name__=='__main__':
    for alt in (False,True):
        for cont in (False,True):
            for name in NAMES:analyse(name,cont,alt)

