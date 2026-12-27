# SPDX-License-Identifier: Apache-2.0
"""Replay every exact rational LP upper certificate and recheck all feasible integer fits."""
from sweep import *
from fractions import Fraction as F
import csv
from collections import Counter
FILES='survey finite refine streamed study extra lastfit breaks'.split()
def dual(s,r):
 support=r['support'];n=r['rotations'];x=np.array([v[0] for v in support],np.int64)
 t,w=trace(s,x)
 total=F();bound=F();columns=[F() for _ in range(n)]
 for (_,side,coef),xi,z,off in zip(support,x,w,t[:,7]):
    z=int(z);xi=int(xi)
    wgt=F(coef)
    assert wgt>0
    total+=wgt
    root=math.isqrt((1<<130)//xi)
    tick=(root+1)>>1;tol=root>>25
    err=(((z<<28)+(int(off)<<61)-tick+(1<<63))%(1<<64))-(1<<63)
    if n==32:err-=(z&1)<<28
    bound+=wgt*(tol-side*err)
    for j in range(n):
        if z>>(j+33-n)&1:columns[j]+=wgt*side
 assert total==1 and not any(columns) and bound==F(r['exact_upper']),(s,r['exact_upper'],bound)
 assert (bound<0)==r['rejected']
def main():
 t=Test();seen=set();good={};summary=Counter();rows=[]
 for name in FILES:
    for i,line in enumerate((BASE/(name+'.jsonl')).read_text().splitlines()):
        info=json.loads(line);s=Spec(**info['spec'])
        assert info['domain']==N
        applied=False
        for r in info['lp']:
            dual(s,r)
            summary['exact_duals']+=1
            q=(s,r['rotations'])
            if q not in seen:
                summary['distinct_spec_rotation_pairs']+=1
                seen.add(q)
            if not r['rejected']:
                if q not in good:
                    if not applied:
                        redone=t.run(s);assert redone['stats']==info['stats']
                        applied=True
                    d=np.array(r['delta'],np.int64)
                    if r['rotations']==32:d[0]=-(1<<28)
                    table=np.zeros((3,2048),np.int64)
                    for j in range(11):table[:,1<<j:2<<j]=table[:,:1<<j]+d[j::11,None]
                    low=np.zeros(2,np.int64)
                    n=lib.sep(N,*arr(t.w,t.err,t.tol,table),0,1,*arr(low,t.ids,t.gaps))
                    assert n==0 and low[0]==r['margin'] and low[1]+1==r['worst_x'],(s,low,r['margin'])
                    good[q]=(int(low[0]),int(low[1]+1))
                assert good[q]==(r['margin'],r['worst_x'])
                summary['feasible_records']+=1
            else:summary['infeasible_records']+=1
            rows.append(dict(file=name,index=i,**asdict(s),**info['stats'],R=r['rotations'],decision='infeasible' if r['rejected'] else 'feasible',
                     exact_upper=r['exact_upper'],actual_margin=r.get('margin') if not r['rejected'] else None,charge=r.get('charge'),
                     Q_low=s.m+28,Q_high=s.m+29,peak_rss_bytes=r['peak_rss']))
    print(name,summary,check(),flush=True)
 with open('feasibility.csv','w',encoding='utf8',newline='') as f:
    z=csv.DictWriter(f,fieldnames=rows[0]);z.writeheader();z.writerows(rows)
 summary['distinct_feasible_replayed']=len(good)
 summary['replay_domain']=N;summary['peak_rss_bytes']=check();summary['search_max_rss_bytes']=max(r['peak_rss_bytes'] for r in rows)
 print(summary)
 Path('certificate_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
