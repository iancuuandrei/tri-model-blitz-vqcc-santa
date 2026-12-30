# SPDX-License-Identifier: Apache-2.0
"""Real first two digits from all 70 raw moments, plus the 33 remaining
untouched t-jet coefficients. Shares an inverse norm on the way back.
All old masks are settled against restored wires with no simulated oracle.
"""
from first_column import *
from odd import all_digits,special,moments
from chart import sqrt_words
def lift24(s,c,reverse):
    if not reverse:sqrt_words(s,c,True)
    axpy(s,c[1],c[0],2048)
    if reverse:sqrt_words(s,c)

def flip(s,c,input_debt=None,second=None):
    # For reverse use a shared normalization to recover both c^-1 and
    # a second coordinate divided by c^2. The old second is now available.
    t=s.t_count()
    if second is not None:
        assert input_debt is not None
        lift24(s,c,False)
        h=mul_digit(s,c,second,True)
        lift24(s,c,True)
    n=pt.norm(s,c)
    p=make(s,n,False)
    if second is not None:
        sqrt_words(s,[n,p],True)
        for x in second:scale(s,n,p,x,True)
        sqrt_words(s,[n,p])
        lift24(s,c,False)
        s.pay_bipartite_hmr(both(c),both(second),h,tensor());s.settle(h)
        lift24(s,c,True)
    if input_debt is None:
        pt.norm(s,c,n)
        masks=[]
        for x in c:
            y=s.alloc(12);xorprod(s,p,x,y);s.swap(x,y)
            masks.extend(s.hmr(y))
        add(s,c[1],c[0]);pt.norm(s,c,p)
        assert s.t_count()-t==192
        return masks
    for x in c:scale(s,n,p,x,True)
    add(s,c[1],c[0])
    # p=Norm(c_new), n=inv0(p), also when c_new=0.
    clear(s,p,n,False)
    pt.norm(s,c,p)
    pt.pay(s,input_debt,both(c))
    assert s.t_count()-t==228+183*int(second is not None)

def conjugated(s,c,d):
    add(s,c[0],d[0]);add(s,c[1],d[0]);add(s,c[1],d[1])

def first_pair(s,w):
    a,b=w[:2],w[2:4]
    da=flip(s,a)
    z=s.alloc(1);zero(s,both(a),z);s.cx(z,a[0][0])
    lift24(s,a,False)
    db=mul_digit(s,a,b,False)
    lift24(s,a,True)
    s.cx(z,a[0][0]);zero(s,both(a),z);s.release(z)
    conjugated(s,a,b)
    dd=flip(s,b)
    return da,db,dd

def last_pair(s,w,debts):
    a,b=w[:2],w[2:4];da,db,dd=debts
    flip(s,b,dd)
    conjugated(s,a,b)
    z=s.alloc(1);zero(s,both(a),z);s.cx(z,a[0][0])
    # At zero the old a debt was issued before the temporary unit.
    s.pay_z(da[0],z)
    flip(s,a,da,b)
    s.cx(z,a[0][0]);zero(s,both(a),z);s.release(z)
    pt.pay(s,db,both(b))

@cache
def jet_ops():
    a=br.basis('input',70).copy();ops=[]
    for i in range(70):
        j=i+int(np.flatnonzero(a[i:,i])[0])
        if i!=j:
            a[[i,j]]=a[[j,i]];ops.append(('swap',i,j,1))
        v=int(a[i,i]);assert v
        if v!=1:
            a[i]=mul(a[i],I[v])
            ops.append(('scale',i,i,v))
        for j in np.flatnonzero(a[:,i]):
            if i==j:continue
            u=int(a[j,i]);ops.append(('add',i,int(j),u));a[j]^=mul(u,a[i])
    eq(a,np.eye(70,dtype=np.int32))
    return ops[::-1]
def to_jet(s,w,rev):
    for t,i,j,c in (reversed(jet_ops()) if rev else jet_ops()):
        if t=='swap':s.swap(w[i],w[j])
        elif t=='scale':s.apply_linear(w[i],linear_ops(c)[::-1] if rev else linear_ops(c))
        else:axpy(s,w[i],w[j],c)

def exercise(raw,y):
    n=len(raw);s=g.ExactGateSim(pack(raw.T),n,37,840);before=s.v.copy()
    w=[list(range(i*12,i*12+12)) for i in range(70)]
    to_jet(s,w,False)
    linear=s.ops.copy();assert s.t_count()==0
    debts=first_pair(s,w)
    equal(s,w,y.T)
    assert s.live==840 and not any(s.v[i] for i in s.spare)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    last_pair(s,w,debts);to_jet(s,w,True)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert a==529 and rec['return_T']==685 and pending==72
    rec.update(input_sha=sha(raw),output_sha=sha(y),linear_ops=dict(linear),pending_at_phase=pending)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],pending,flush=True)
    return rec

def main():
    check7();quick='--fast' in sys.argv
    hold=read(ROOT13/'receipts'/'distribution.json')['VERIFIED']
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
            ct['first_zero']+=pop(~jet[:2].any(axis=0))
            ct['second_zero']+=pop(~target[2:4].any(axis=0))
            jet[:4]=target[:4];y[sl]=jet.T
        X.append(x);Y.append(y);counts[name]=dict(ct)
        print(name,counts[name],flush=True)
    a=np.vstack(X);b=np.vstack(Y);del X,Y
    ans=exercise(a,b)
    finish13('head',dict(physical=ans,cohorts=counts,
       scope='Starts with the original 70 moments. Only the first two q digits and a public change of basis on the remaining 66 words.'),
       dict(build=False,new_score=None,net_saving=None,missing=['33 later digits not synthesized','coherent jump selection and terminal pivot exceptions','full contest integration']))
if __name__=='__main__':main()
