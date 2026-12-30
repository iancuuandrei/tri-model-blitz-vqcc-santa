# SPDX-License-Identifier: Apache-2.0
"""Four q digits from raw moments. All zero prefixes are covered, using
the already-zero word for a skipped reciprocal. Read-only R13 primitives.
"""
from pathlib import Path
import sys
ROOT14=Path(__file__).resolve().parents[1]
R13=ROOT14.parent/'free_width_arch_13'
sys.path.insert(0,str(R13/'chair'))
from head import *
from odd import all_digits,special,moments
from narrow import cswap

def finish14(k,v,p):
    assert not p['build'] and p['net_saving'] is None and p['new_score'] is None
    if '--fast' in sys.argv:return
    q=ROOT14/'receipts'/(k+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',k,digest(q),flush=True)

def fused(s,a,b,c):s.emit_bipartite(both(a),both(b),both(c),tensor())

def correct1(s,a,b,c):
    lift24(s,b,False);fused(s,a,b,c);lift24(s,b,True)

def correct2(s,a,b,d,mask=None):
    y=s.alloc(24);t=[y[:12],y[12:]]
    lift24(s,a,False)
    fused(s,a,b,t)
    lift24(s,b,False);fused(s,t,b,d);lift24(s,b,True)
    if mask is None:
        h=s.hmr(y)
        s.pay_bipartite_hmr(both(a),both(b),h,tensor());s.settle(h)
    else:
        for i,j in zip(both(b),y,strict=True):s.ccx(mask,i,j)
        s.swap(y,both(b));h=s.hmr(y)
    lift24(s,a,True)
    if mask is not None:return h

def all_divide(s,c,tail):
    # All coordinates divide by the same nonzero c. Combine the two
    # measurement families with the original scale before clearing it.
    items=[]
    for z in tail:
        h=mul_digit(s,c,z,True)
        items.append((z,(h[:12],h[12:]),False,True))
    if len(tail)==1:pt.narrow(s,c,items,False)
    else:pt.wide(s,c,items)

def round_digit(s,v,back,stash):
    a=v[0];rest=v[1:];k=len(rest)
    if not back:
        stash['head']=flip(s,a)
    if not k:
        if back:flip(s,a,stash.pop('head'))
        return
    b=rest[0]
    z=s.alloc(1);zero(s,both(a),z)
    if not back:
        if k>=2:correct1(s,a,b,v[2])
        debts=[]
        if k==3:debts.append(correct2(s,a,b,v[3],z))
        s.cx(z,a[0][0]);lift24(s,a,False)
        for x in rest[int(k==3):]:debts.append(mul_digit(s,a,x,False))
        lift24(s,a,True);s.cx(z,a[0][0])
        conjugated(s,a,b)
        stash['rows']=debts
    else:
        conjugated(s,a,b)
        s.cx(z,a[0][0]);lift24(s,a,False)
        all_divide(s,a,rest)
        for h,x in zip(stash.pop('rows'),rest,strict=True):pt.pay(s,h,both(x))
        lift24(s,a,True);s.cx(z,a[0][0])
        if k==3:correct2(s,a,b,v[3])
        if k>=2:correct1(s,a,b,v[2])
    zero(s,both(a),z);s.release(z)
    if back:flip(s,a,stash.pop('head'))

def skipflag(s,left,mid,f):
    v=s.alloc(1);zero(s,both(left),v)
    s.cx(v,f);zero(s,both(mid),f,v)
    zero(s,both(left),v);s.release(v)

def adjust_special(s,b,c,d,control):
    conjugated(s,c,b)
    for x,y in zip(both(b),both(d),strict=True):s.ccx(control,x,y)
    conjugated(s,c,b)

def four(s,w,ds,back):
    v=[w[i:i+2] for i in range(0,8,2)]
    a,b,c,d=v;led=[]
    for i in (range(3,-1,-1) if back else range(4)):
        t=s.t_count()
        book=ds.pop(i) if back else {}
        if i>=2:
            fresh=s.alloc(1)
            skipflag(s,v[i-2],v[i-1],fresh)
            if i==2 and back:adjust_special(s,b,c,d,fresh)
            cswap(s,fresh,both(v[i-2]),both(v[i]))
        round_digit(s,v[i:],back,book)
        if i>=2:
            cswap(s,fresh,both(v[i-2]),both(v[i]))
            if i==2 and not back:adjust_special(s,b,c,d,fresh)
            skipflag(s,v[i-2],v[i-1],fresh)
            s.release(fresh)
        if back:assert not book
        else:ds[i]=book
        led.append(s.t_count()-t)
    return led[::-1] if back else led

def test(raw,y):
    n=len(raw);s=g.ExactGateSim(pack(raw.T),n,37,840);before=s.v.copy()
    w=[list(range(i*12,i*12+12)) for i in range(70)]
    to_jet(s,w,False)
    linear=s.ops.copy();assert s.t_count()==0
    book={};f=four(s,w,book,False)
    equal(s,w,y.T)
    assert s.live==840 and not any(s.v[i] for i in s.spare)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    b=four(s,w,book,True)
    assert not book
    to_jet(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert sum(f)==a and sum(b)==rec['return_T']
    rec.update(input_sha=sha(raw),output_sha=sha(y),linear_ops=dict(linear),pending_at_phase=pending,
        forward_by_index=f,return_by_index=b)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],pending,f,b,flush=True)
    return rec

def main():
    check7();quick='--fast' in sys.argv
    hold=read(R13/'receipts'/'distribution.json')['VERIFIED']
    fresh=np.vstack([moments(np.array(r['roots'],np.int32)[:,None],np.array(r['amplitudes'],np.int32)[:,None]).T for r in hold['examples']])
    def cohort(k):
        x=data6()[COHORTS[k]][:,:70]
        return x[-128:] if quick and k=='weighted' else x
    sources=[(k,cohort(k)) for k in ('historical','directed','weighted')]+[('missed_draws',fresh),('synthetic',special())]
    X=[];Y=[];counts={}
    for name,cases in sources:
        x=cases.astype(np.uint16)
        y=np.empty_like(x);ct=Counter()
        for i in range(0,len(x),2048):
            sl=slice(i,i+2048);raw=x[sl].T.astype(np.int32)
            target,spans,m=all_digits(raw)
            jet=br.change(br.basis('input',70),raw)
            ct['rows']+=len(m)
            z0,z1,z2=[~target[j:j+2].any(axis=0) for j in (0,2,4)]
            ct['skip2']+=pop(z0&~z1);ct['skip3']+=pop(z1&~z2)
            ct['all_zero']+=pop(~target[:8].any(axis=0))
            jet[:8]=target[:8];y[sl]=jet.T
        X.append(x);Y.append(y);counts[name]=dict(ct)
        print(name,counts[name],flush=True)
    a=np.vstack(X);b=np.vstack(Y);del X,Y
    ans=test(a,b)
    finish14('jet_four',dict(physical=ans,cohorts=counts,
       scope='Starts with all 70 raw moments and returns to them. Computes first four q digits and all remaining t coefficients.'),
       dict(build=False,new_score=None,net_saving=None,missing=['31 later q digits','controlled block arithmetic','exceptional terminal pivots and global qualification']))
if __name__=='__main__':main()
