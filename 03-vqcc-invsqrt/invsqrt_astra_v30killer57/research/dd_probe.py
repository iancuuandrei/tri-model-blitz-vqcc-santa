# SPDX-License-Identifier: Apache-2.0
"""Width, tapered rows, injectivity, and physical high/low correction tests."""
import json, math
from pathlib import Path
import numpy as np
from arithmetic import N, front, pair_table, main, reference, top_check
from angles import lp
OUT=Path(__file__).resolve().parent.parent/'receipts'
OUT.mkdir(exist_ok=True)
def score(k,y,target,tol):
    w=y<<k
    out={}
    for bits,z in ((32,w&~1),(32,(w+1)&~1),(33,w)):
        a=lp(z,target,tol,bits)
        out[str(bits)+('_ceil' if z is not w and not np.array_equal(z,w&~1) else '')]={key:a[key] for key in ('bound','margin','worst_x','ratio','charge')}
    return out
def span(y):
    return [int(y.min()),int(y.max())]
def coll(key,flag):
    idx=np.argsort(key,kind='stable')
    b=key[idx];v=flag[idx]
    diff=(b[1:]==b[:-1])&(v[1:]!=v[:-1])
    z=np.flatnonzero(diff)
    return dict(count=len(np.unique(b[z])),example=[int(idx[z[0]])+1,int(idx[z[0]+1])+1] if len(z) else None)
def run():
    x=np.arange(1,N+1,dtype=np.int64)
    t,tol=reference(x)
    k,d,a,p=front(x,6,wrap=False)
    h,npair,neg=pair_table(6,4)
    u=2*p+h[p]
    y,r=main(d,6,u,wrap=False)
    phys,_=main(d,6,u,wrap=True)
    data=dict(inputs=N,pairs=npair,D1=span(a),P=span(p),U=span(u),D1_overflow_19=int(np.count_nonzero((a<-(1<<18))|(a>=(1<<18)))),
              D1_overflow_20=int(np.count_nonzero((a<-(1<<19))|(a>=(1<<19)))),
              U_overflow_21=int(np.count_nonzero(abs(u)>=1<<20)),top=top_check(d,y,6),
              wrap_changes=int((y!=phys).sum()),max_wrap_change=int(abs(y-phys).max()),fits={},cuts=[])
    print('Widths',data,flush=True)
    # A nine-bit unsigned increment in magnitude coordinates. K is the
    # positive correction crossing bit 11. Test which bits can reconstruct it.
    p0=np.unique(p)
    for L in (9,10,11,12):
        inc=(u>>L)-(2*p>>L)
        tag=u&((1<<L)-1)
        high=u>>L
        key=((high&((1<<(21-L))-1))<<6)|(d>>1&63)
        item=dict(split=L,K=span(inc),outside_two_bits=int(((inc<0)|(inc>3)).sum()),
                  low_without_d=coll(high,inc),high_with_d=coll(key,inc),with_d_and_msb=coll(2*key+(tag>>(L-1)),inc),
                  full_dU=coll((key<<L)+tag,inc),d_and_no_U0=coll(((key<<L)+tag)>>1,u&1))
        data['cuts'].append(item)
    data.update(unique_p=len(p0),collisions=len(p0)-len(np.unique(2*p0+h[p0])))
    print('Lift',data['cuts'],flush=True)
    for z,label in ((y,'unbounded'),(phys,'wrapped')):
        data['fits'][label]=score(k,z,t,tol)
        print(label,data['fits'][label],flush=True)
        (OUT/'dd_probe.json').write_text(json.dumps(data,indent=2)+'\n')
    k,d,aa,pp=front(x,6,wrap=True)
    uu=2*pp+h[pp]
    data['changed_at_front']=int((pp!=p).sum())
    for rule in (9,5,4,3):
        v,r=main(d,6,uu,rule=rule,wrap=True)
        label='physical_rule_'+str(rule)
        data['fits'][label]=score(k,v,t,tol)
        print(label,data['fits'][label],flush=True)
        (OUT/'dd_probe.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
