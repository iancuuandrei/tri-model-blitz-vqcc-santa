#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stronger impossibility test with a hypothetical, free global phase."""
from angle_certificate import *
import unwrap
ANCHOR=ROOT/'analysis/unwrap_bias.json'
OUT=ROOT/'analysis/bias_certificate.json'
def build():
    unwrap.build(True,ANCHOR)
    d=json.loads(DEST.read_text())
    xs=np.array(sorted({x for rec in d['restricted']+[d['full']] for x,s,w in rec['terms']}),dtype=int)
    all_a,all_e,all_t,u,inds=matrix()
    pool=np.unique(np.r_[xs-1,np.arange(512),np.argpartition(all_t-np.abs(all_e),1000)[:1000],np.linspace(0,N-1,200,dtype=int)])
    xs=pool+1
    a,e,t=all_a[:,pool],all_e[pool],all_t[pool]
    a=np.vstack((a,np.ones(len(xs),np.int8)))
    def solve(j=None,f=None):
        r=witness(a,e,t,u,list(range(len(xs))),j,f)
        for tr in r['terms']:tr[0]=int(xs[tr[0]-1])
        return r
    full=solve()
    print('free phase bound',full['upper_floor'],flush=True)
    records=[]
    for j in range(len(u)):
        for f in (0,1<<61):records.append(solve(j,f))
    print('largest restricted bound',max(r['upper_floor'] for r in records),flush=True)
    OUT.write_text(json.dumps(dict(circuit=sha(SOURCE),full=full,restricted=records,free_bias=True),indent=1)+'\n')
def verify():
    unwrap.verify(ANCHOR)
    d=json.loads(OUT.read_text())
    check(d['circuit']==sha(SOURCE) and d['free_bias'],'wrong circuit')
    xs=sorted({x for rec in d['restricted']+[d['full']] for x,s,w in rec['terms']})
    check(all(1<=x<=N for x in xs),'invalid input')
    a,e,t,u,inds=matrix(np.array(xs,dtype=int))
    check(set((r['column'],r['fixed_units']) for r in d['restricted'])=={(k,v) for k in range(33) for v in (0,1<<61)},'missing dual')
    for rec in d['restricted']+[d['full']]:
        j,f=rec['column'],rec['fixed_units']
        acc=[0]*33
        num=den=bias=0
        for x,s,w in rec['terms']:
            check(type(w)==int and w>0 and s in (1,-1),'invalid dual weight')
            i=xs.index(x)
            val=int(e[i])+(int(a[j,i])*(f-u[j]) if j is not None else 0)
            num+=w*(int(t[i])-s*val)
            bias+=s*w
            den+=w
            for k in range(33):acc[k]+=s*w*int(a[k,i])
        check(den>0 and num==rec['numerator'] and den==rec['denominator'] and num//den==rec['upper_floor'],'invalid bound')
        check(not bias and all(not v for k,v in enumerate(acc) if k!=j),'free angles did not cancel')
        if j is not None:check(num<0,'nonnegative bound at '+str((j,f)))
    print('PASS 66 negative bounds with a free bias, witness inputs',len(xs),flush=True)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    verify()
