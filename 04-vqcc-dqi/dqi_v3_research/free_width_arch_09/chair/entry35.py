# SPDX-License-Identifier: Apache-2.0
"""Orientation and final tilt of the paired tape via prefix tests on different physical registers.
Both sides contain the same prefix indicators. No support input or lookup.
"""
from paired_gates import *
from double35 import expose

def old_order(x,y):
    # The first nonzero among these words has index exactly h=35-m.
    return [w for i in range(0,35,2) for w in (x[i],y[i])][:35]

def opening(s,x,y):
    t=s.alloc(1);zero(s,y[0],t);zero(s,x[0]+y[0],t)
    for u,v in zip(x[2:],y[1:]):
        for i,j in zip(u,v):s.ccx(t,i,j)
    mt=s.hmr(t)
    h=s.alloc(1);prev=None;debts=[]
    for w in old_order(x,y):
        cur=s.alloc(1);zero(s,w,cur,prev);s.cx(cur,h)
        if prev is not None:debts.append(s.hmr(prev))
        prev=cur
    debts.append(s.hmr(prev))
    for u,v in zip(x[1:],y):cswap(s,h,u,v)
    mh=s.hmr(h)
    assert len(debts)==35
    return mt,mh,debts
def closing(s,x,y,record):
    mt,mh,debts=record
    h=s.alloc(1);chain=[None]*36
    def push(order,i):
        assert chain[i] is None
        chain[i]=s.alloc(1)
        zero(s,order[i-1],chain[i],chain[i-1])
    def popbit(order,i):
        zero(s,order[i-1],chain[i],chain[i-1])
        s.release(chain[i]);chain[i]=None
    for i in range(1,36):
        push(x,i)
        s.pay_z(debts[i-1][0],chain[i]);s.settle(debts[i-1])
        s.cx(chain[i],h)
        if i==12:
            for j in range(11,0,-1):popbit(x,j)
    s.pay_z(mh[0],h);s.settle(mh)
    for u,v in zip(x[1:],y):cswap(s,h,u,v)
    prior=old_order(x,y)
    for i in range(35,0,-1):
        if i==12:
            for j in range(1,12):push(prior,j)
        s.cx(chain[i],h);popbit(prior,i)
    s.release(h)
    t=s.alloc(1);zero(s,y[0],t);zero(s,x[0]+y[0],t)
    s.pay_z(mt[0],t);s.settle(mt)
    for u,v in zip(x[2:],y[1:]):
        for a,b in zip(u,v):s.ccx(t,a,b)
    zero(s,y[0],t);zero(s,x[0]+y[0],t);s.release(t)

def canonical(a,b,degree):
    out=blank(71,len(degree))
    for k,i in groups(degree):
        out[:k+1,i]=a[:k+1,i][::-1]
        out[36:36+k,i]=b[:k,i][::-1]
    return out

def exercise(src,out):
    N=len(src);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(src.T),N,37,852);before=s.v.copy()
    X,Y=layout(35)
    x=[regs[i] for i in X];y=[regs[i] for i in Y]
    ds=opening(s,x,y)
    assert s.live==852 and all(s.v[i]==0 for i in s.spare) and len(s.hmr_targets)==37
    equal(s,x[::-1]+y[::-1],out.T)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    closing(s,x,y,ds)
    rec=ag.measurement(s,before,phase,ops,mid,N,a,s.t_count()-a,after)
    rec.update(input_sha=sha(src),output_sha=sha(out),pending_at_phase=37)
    print('VERIFIED',N,rec['peak_Q'],a,s.t_count()-a,rec['sign_lane_pairs'],flush=True)
    return rec
def directed_cases():
    # Cover all degree differences and every possible order of the second row.
    rng=np.random.default_rng(970101)
    tag=[(m,r) for m in range(36) for r in range(m+1)]
    a=blank(36,len(tag));b=blank(35,len(tag))
    for i,(m,r) in enumerate(tag):
        a[:m+1,i]=rng.integers(1,4096,size=m+1)
        if r<m:b[r:m,i]=rng.integers(1,4096,size=m-r)
    m=np.asarray([x for x,_ in tag])
    return exercise(target(a,b,m).T.astype(np.uint16),canonical(a,b,m).T.astype(np.uint16))
def main():
    check7();fast='--fast' in sys.argv
    counts={};tt=[];yy=[]
    art=directed_cases()
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast and name=='weighted':src=src[-256:]
        hh=Hs('boundary','unpacked','all_boundary','all_unpacked')
        selected=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());a,b,k,ok,j=normal(t);eq(k,m)
            x=target(a,b,m)
            y=canonical(a,b,m)
            tt.append(x.T.astype(np.uint16));yy.append(y.T.astype(np.uint16))
            selected+=pop(ok)
            for h,z in zip(hh.values(),(x[:,ok],y[:,ok],x,y)):h.update(canonical_bytes(z))
        sums=hexes(hh)
        if not fast:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            assert selected==old['supported'] and sums['boundary']==old['hashes']['boundary']
        counts[name]=dict(rows=len(src),linked=selected,hashes=sums)
    t=np.vstack(tt);y=np.vstack(yy);del tt,yy
    main=exercise(t,y)
    for k in ('forward_T','return_T','peak_Q'):assert art[k]==main[k]
    finish9('entry35',dict(physical=main,synthetic=art,cohorts=counts,
       scope='Unfold carried cofactor, remove all zero-pair shifts, output exact zero-extended D and cofactor. Excludes their production and weighted inversion.'),
       dict(missing=['extraction of paired tape','gaps of length three or greater upstream','weighted inverse and scan','global gates'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
