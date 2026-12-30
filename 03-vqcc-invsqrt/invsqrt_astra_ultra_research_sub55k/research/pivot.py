# SPDX-License-Identifier: Apache-2.0
"""Search the affine trajectory masks with a warm-started dual-simplex filter.
Use the full rational solver and a fresh uint64 pass for a claimed winner."""
from bus_opt import *
from cube_base import make as cube_table
import highspy
from functools import reduce
from angle_lp import SCALE
class Warm:
    def __init__(self,a,b,e0,e1,t):
        self.n=n=len(a)
        C=34
        X=np.r_[a,b]
        v=((X[:,None]>>np.arange(33,dtype=U))&1).astype(float)
        A=np.empty((4*n,C),float)
        A[::2,:33]=v;A[1::2,:33]=-v;A[:,33]=1
        e=np.r_[e0,e1];t=np.tile(t,2)
        r=np.empty(4*n,float)
        r[0::2]=(t-e)/SCALE;r[1::2]=(t+e)/SCALE
        self.rhs=r
        h=highspy.Highs()
        h.setOptionValue('output_flag',False);h.setOptionValue('threads',1)
        h.setOptionValue('parallel','off');h.setOptionValue('solver','simplex')
        h.setOptionValue('presolve','off');h.setOptionValue('simplex_strategy',1)
        h.setOptionValue('primal_feasibility_tolerance',1e-8)
        h.setOptionValue('dual_feasibility_tolerance',1e-9)
        h.addCols(C,np.r_[np.zeros(C-1),1.0],np.full(C,-1e5),np.full(C,1e5),0,np.zeros(C+1,np.int32),np.empty(0,np.int32),np.empty(0,float))
        h.setMaximize()
        nz,ix=np.nonzero(A)
        rhs=r.copy();rhs[2*n:]=highspy.kHighsInf
        h.addRows(4*n,np.full(4*n,-highspy.kHighsInf),rhs,len(ix),np.searchsorted(nz,np.arange(4*n+1)).astype(np.int32),ix.astype(np.int32),A[nz,ix])
        self.prev=np.zeros(n,np.uint8)
        self.h=h;self.mask=a!=b
        self.ll=np.full(4*n,-highspy.kHighsInf)
    def score(self,bits):
        h=self.h;n=self.n
        j=np.flatnonzero(self.mask&(self.prev!=bits)).astype(np.int32)
        if len(j):
            k=2*(j+bits[j].astype(np.int32)*n)
            l=2*(j+(1-bits[j].astype(np.int32))*n)
            idx=np.concatenate((k,k+1,l,l+1))
            rhs=self.rhs[idx];rhs[2*len(j):]=highspy.kHighsInf
            assert h.changeRowsBounds(len(idx),idx,self.ll[:len(idx)],rhs)==highspy.HighsStatus.kOk
            self.prev=bits.copy()
        h.run()
        assert h.getModelStatus()==highspy.HighsModelStatus.kOptimal,h.getModelStatus()
        return h.getObjectiveValue()*SCALE
    def support(self):
        y=np.asarray(self.h.getSolution().row_dual)
        return np.unique((np.flatnonzero(y>1e-9)//2)%self.n)
def fresh(w,t,z):
    if w is t:
        x=coords2(w,np.arange(3));assert len(x[0])==3
    return json.loads((BASE/f'receipts/{z}.json').read_text())['winner']
def coords2(w,idx):
    x=idx+1;u=w['W0'][idx];v=w['W1'][idx]
    return u,v,err(w,u,x),err(w,v,x),refs()[idx,1].view(I)
def search(src,tag,seed=30,iterations=40):
    w=t=cube_table(6)
    win=fresh(w,t,src)
    initial=win['fit']['min_margin']; zbest=int(win['mask'],16)
    d=np.array(win['fit']['mods'],I)
    ideal=np.array(json.loads((BASE/'receipts/cbase6.json').read_text())['fits'][1]['mods'],I)
    keys=[tuple(k) for k in json.loads((BASE/'receipts/bus_start.json').read_text())['columns']]
    assert [k for i,k in enumerate(keys) if zbest>>i&1]==[tuple(k) for k in win['taps']]
    # The cheap screen includes the extremal rows under several different angle fits.
    idx=np.arange(255)
    for r in (d,ideal,delta0()):
        a,b=domains(w,t,r)
        idx=np.unique(np.r_[idx,np.flatnonzero(np.minimum(a,b)<135000000)])
        del a,b
    idx=np.unique(np.r_[idx,[j-1 for j,s in win['fit']['support']]])
    M=boolmat(w,idx+1,keys)
    A,B,E,F,T=coords2(w,idx)
    def slacks(V):return T-np.abs(E+subset_sum(A,V)),T-np.abs(F+subset_sum(B,V))
    a,b=slacks(d)
    R0=w['s0'][idx];R1=w['s1'][idx]
    xvals=np.flatnonzero(A!=B)
    best=initial;seen={zbest};rnd=np.random.default_rng(seed)
    witness=set(np.searchsorted(idx,[j-1 for j,s in win['fit']['support']]).tolist())
    pk=[pack(c) for c in M.T]
    n=len(pk)
    def transform(z):
        d=0
        while z:
            p=z&-z;d^=pk[p.bit_length()-1];z^=p
        return d
    def unpack(z):
        return np.unpackbits(np.frombuffer(z.to_bytes((len(idx)+7)//8,'little'),np.uint8),bitorder='little')[:len(idx)]
    def bits(z):return unpack(transform(z))
    tested=[];releases=[]
    start=time.monotonic()
    print('full working set',len(idx),'best',initial,flush=True)
    for it in range(iterations):
        cur=bits(zbest)
        a,b=slacks(d);c=np.where(cur,b,a);alt=np.where(cur,a,b)
        assert c.min()>=best-15,(c.min(),best)
        lock=np.array(sorted(witness),I)
        # Risk of the alternative is the score a mask exchange can lose.
        focus=worst_rows(c,120)
        weak=worst_rows(alt,245)
        sel=np.unique(np.r_[focus,weak,lock]).astype(I)
        warm=Warm(A[sel],B[sel],E[sel],F[sel],T[sel])
        price=warm.score(cur[sel])
        assert abs(price-best)<40,(price,best)
        candidates=np.flatnonzero((A!=B)&(alt>c)&(c<=best+1000))
        bias=np.minimum(a,b).astype(float)
        if it%4:
            test=np.rint((1-.06*(it%5))*d+.06*(it%5)*ideal).astype(I)
            lo,hi=slacks(test);bias=np.minimum(lo,hi).astype(float)
        bias+=rnd.normal(0,(1+(it%7))*1000000,len(idx))
        order=xvals[np.argsort(bias[xvals])]
        # Exchange one or two currently priced directions on the optimal face.
        candidates=candidates[rnd.permutation(len(candidates))]
        if len(candidates):
            order=np.r_[candidates[:1+(it//4)%2],order]
        basis,P=choices(M,order)
        focus_bits=1 if len(candidates) else 0
        z=zbest
        if it%3==2:
            z=linear(P,(b>a)[basis])
        if z==zbest and focus_bits:z^=P[0]
        if it%5==4 and len(candidates)>1:z^=P[1]
        candrows=[0]+P[::-1]
        tail=P[-24:]
        candrows.extend(h^g for h,g in itertools.combinations(tail,2))
        for _ in range(220):
            k=int(rnd.integers(3,10))
            s=rnd.choice(np.arange(n-32,n),size=k,replace=False)
            candrows.append(reduce(lambda a,b:a^b,(P[r] for r in s),0))
        res=[];cnt=0;deep=0
        # The dual filter only screens. Final score uses every x.
        for change in candrows:
            candidate=z^change
            if candidate in seen or candidate==0:continue
            seen.add(candidate)
            v=bits(candidate)
            check=np.where(v,b,a)
            if int(check.min())<-24000000:continue
            ub=warm.score(v[sel]);cnt+=1
            if ub<best+5:continue
            small=np.unique(np.r_[sel,worst_rows(check,120)])
            q=solve_lp(np.where(v[small],B[small],A[small]),np.where(v[small],F[small],E[small]),T[small],33)
            if q['upper']<best:continue
            deep+=1
            p=solve_lp(np.where(v,B,A),np.where(v,F,E),T,33)
            if p['upper']>best:
                res.append((p['upper'],candidate,p['active']))
        res.sort(key=lambda t:-t[0])
        for val,candidate,support in res[:3]:
            if val<best:break
            taps=[keys[k] for k in range(n) if candidate>>k&1]
            response=allmask(w,taps)
            assert np.array_equal(response[idx],bits(candidate))
            report=full_response(w,t,response,np.unique(np.r_[np.arange(255),idx[support],idx[sel]]))
            del response
            if report['min_margin']<=best:continue
            best=report['min_margin'];zbest=candidate
            d=np.asarray(report['mods'],I)
            witness.update(support.tolist())
            p=dict(mask=hex(candidate),taps=taps,fit=report)
            releases.append(p)
            write(tag+'_winner',dict(winner=p,iteration=it,seen=len(seen)))
            print('record',it,best,round(val),len(taps),flush=True)
            break
        tested.append([it,len(seen),cnt,deep,len(res),best])
        print('iteration',tested[-1],len(sel),'s',round(time.monotonic()-start,1),flush=True)
    write(tag+'_search',dict(source=src,initial=initial,tested=tested,records=releases,seed=seed))
if __name__=='__main__':search(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
