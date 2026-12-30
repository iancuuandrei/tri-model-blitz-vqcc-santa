# SPDX-License-Identifier: Apache-2.0
"""A 35 -> 1+17+17 congruence with an actual, zero-extra-wire change of basis.
Two identical reduced Hankel systems share coefficients. Their full solve is a word reference."""
from core import *
from pivot import TestSim,bitpack,g,xorprod,kernel,expected
from direct import divide_one,psum
from functools import cache
def reduced(a,b,dual):
    out=np.zeros_like(dual)
    def advance(x,y,prev,pol,ids):
        deg=degree(y)
        for t in np.unique(deg):
            t=int(t);assert t>=0
            active=deg==t
            ix=slice(None) if active.all() else active
            sub=ids[ix];bb=y[:t+1,ix]
            q,rem=divide_one(x[:,ix],bb)
            d=len(q)-1
            u=pol[:,ix]
            for j in (0,1):
                yj=dual[1-j]
                hs=np.array([psum(mul(u,yj[i:i+len(u),sub])) for i in range(d)])
                z=np.array([psum(mul(hs[:d-i],q[i+1:])) for i in range(d)])
                delta=prod(u,z)
                out[j,:len(delta),sub]^=delta.T
            if t:
                nxt=plus(prev[:,ix],prod(u,q))
                advance(bb,rem,u,nxt,sub)
    advance(a,b,np.zeros_like(a[:1]),np.ones_like(a[:1]),np.arange(a.shape[1]))
    return out
def raw(a,b0,m):
    # Compute h0,...,h33 in a word reference; only h0,...,h17 are present in the circuit.
    p=np.zeros((34,a.shape[1]),np.int32)
    p[:18]=b0[::-1]
    for i in range(1,34):
        size=min(17,i)
        p[i]^=psum(mul(a[-1-size:-1][::-1],p[i-size:i][::-1]))
    dual=m.copy()
    for i in range(1,35):dual[i]^=psum(mul(p[:(i+1)//2],m[:i][::-2]))
    x=np.array([dual[1::2],dual[2::2]])
    v=reduced(a,(b0^mul(p[0],a))[:-1],x)
    check=np.zeros_like(x)
    for j in range(17):
        check[0,j]=psum(mul(p[j+1:j+18],v[1]))
        check[1,j]=psum(mul(p[j+1:j+18],v[0]))
    assert np.array_equal(check,x)
    y=dual.copy();y[1::2]=v[0];y[2::2]=v[1]
    w=y.copy()
    for i in range(34):
        tail=y[i+1::2]
        w[i]^=psum(mul(p[:len(tail)],tail))
    return p[:18],dual,y,w

@cache
def plan(n,step):
    if n==1:return (0,0)
    def price(k):
        total=plan(k,step)[0]+plan(n-k,step)[0]
        for j in range(step):
            count=len(range(j,k,step))
            dst=len([i for i in range(k,n) if (i-1)%step==j])
            if count and dst:total+=count+dst-1
        return total
    return min((price(k),k) for k in range(1,n))
def xor(values):
    z=0
    for v in values:z^=v
    return z
def powrow(z,n):
    t=1;out=[]
    for i in range(n):out.append(t);t=M.mul(t,z)
    return out
@cache
def vdm(n):
    # V[increment, point]=point**increment. Solve V times weights = coefficients.
    u=[list(row)+[int(i==j) for j in range(n)] for i,row in enumerate(zip(*(powrow(x,n) for x in range(n))))]
    for j in range(n):
        pos=next(i for i in range(j,n) if u[i][j]);u[j],u[pos]=u[pos],u[j]
        u[j]=[M.div(v,u[j][j]) for v in u[j]]
        for k,r in enumerate(u):
            if k!=j and r[j]:u[k]=[x^M.mul(y,r[j]) for x,y in zip(r,u[j])]
    out=[r[n:] for r in u]
    assert all(xor(M.mul(powrow(k,n)[i],row[j]) for k,row in enumerate(out))==int(i==j) for i in range(n) for j in range(n))
    return out
@cache
def lincols(c):return tuple(M.mul(c,1<<i) for i in range(12))
@cache
def ops(c):return g.cx_ops_for_rows(g.rows_from_cols(lincols(c)))
def axpy(sim,x,y,c):
    if c:sim.xor_linear_cols(x,y,lincols(c))
def hold(sim,x,row):
    j=next(j for j,c in enumerate(row) if c)
    c=row[j]
    def prep():
        for i,k in enumerate(row):
            if i!=j and k:axpy(sim,x[i],x[j],M.div(k,c))
    prep()
    if c!=1:sim.apply_linear(x[j],ops(c))
    def release():
        if c!=1:sim.apply_linear(x[j],ops(M.inv(c)))
        prep()
    return x[j],release
def cross(sim,coeff,source,dest):
    a,b=len(source),len(dest);n=a+b-1
    assert len(coeff)==n
    for pt,left in enumerate(vdm(n)):
        l,close1=hold(sim,coeff,left)
        r,close2=hold(sim,source,powrow(pt,a)[::-1])
        def fan():
            for reg,c in zip(dest[1:],powrow(pt,b)[1:]):axpy(sim,dest[0],reg,c)
        fan();xorprod(sim,l,r,dest[0]);fan()
        close2();close1()
def triangular(sim,coeff,x,step,back=False):
    # Apply unit lower Toeplitz with only subdiagonals 1,1+step,... . For transpose reverse x.
    n=len(x)
    if n<=1:return
    charge=sim.t_count()
    goal,k=plan(n,step)
    def join():
        for j in range(step):
            src=list(range(j,k,step));dst=[i for i in range(k,n) if (i-1)%step==j]
            if not src or not dst:continue
            base=(dst[0]-src[-1]-1)//step
            co=coeff[base:base+len(src)+len(dst)-1]
            cross(sim,co,[x[i] for i in src],[x[i] for i in dst])
    if back:
        triangular(sim,coeff,x[:k],step,True);join();triangular(sim,coeff,x[k:],step,True)
    else:
        triangular(sim,coeff,x[k:],step);join();triangular(sim,coeff,x[:k],step)
    assert sim.t_count()-charge==goal*42,(n,k,step,sim.t_count()-charge,goal)
def sqrt_words(sim,w,reverse=False):
    cols=[M.sqrt(1<<j) for j in range(12)]
    ll=g.cx_ops_for_rows(g.rows_from_cols(cols))
    for reg in w:sim.apply_linear(reg,ll[::-1] if reverse else ll)
def pack(arr):return [z for row in arr for z in bitpack(row)]
def setwords(sim,regs,arr):
    for w,val in zip(regs,arr,strict=True):
        for i,z in zip(w,bitpack(val),strict=True):sim.v[i]=z
def equal(sim,regs,arr):
    assert [sim.v[i] for w in regs for i in w]==pack(arr)
def test(D,m,h,r,y,W):
    n=D.shape[1]
    test=TestSim(np.vstack([D[:35],m]),92,840)
    q=[list(range(i*12,(i+1)*12)) for i in range(70)]
    a=q[1:35:2][::-1];b=q[0:35:2][::-1];rhs=q[35:]
    assert len(a)==17 and len(b)==18 and len(rhs)==35
    initial=test.v.copy();parts=collections.Counter()
    def charged(k,fn,*args):
        t=test.t_count();fn(test,*args);parts[k]+=test.t_count()-t
    sqrt_words(test,q)
    charged("series_in",triangular,a,b,1,True)
    equal(test,b,h)
    charged("mu_to_dual",triangular,b,rhs,2)
    equal(test,rhs,r)
    # A real Schur pivot is exercised and reversed at this point on the very same wires.
    # This measurement is independent of the word solve substituted below. No double credit.
    s=[b[1],b[2],b[3],rhs[1],rhs[3],rhs[2],rhs[4]]
    missing=test.v.copy()
    charged("isolated_first_pivot_forward",kernel,False,s)
    vals=np.vstack([h[1:4],r[[1,3,2,4]]])
    equal(test,s,expected(vals)[0])
    charged("isolated_first_pivot_return",kernel,True,s)
    assert test.v==missing
    # Non-circuit boundary. Only the 34 RHS coordinates change. No external scratch claimed.
    assert np.array_equal(y[0],r[0])
    setwords(test,rhs[1:],y[1:])
    charged("to_scan",triangular,b,rhs[::-1],2)
    equal(test,rhs,W)
    charged("series_out",triangular,a,b,1)
    sqrt_words(test,q,True)
    equal(test,q[:35],D[:-1]);equal(test,rhs,sq(W))
    # Stand-in phase of a linear mask on scan-ready data; no scan cost assigned here.
    sample=0
    for bit in range(420,840,11):sample^=test.v[bit];test.z_ext(bit,test.one)
    sqrt_words(test,q)
    charged("series_back_in",triangular,a,b,1,True)
    charged("from_scan",triangular,b,rhs[::-1],2,True)
    equal(test,rhs,y)
    # The reference solution was checked in both directions in raw().
    setwords(test,rhs[1:],r[1:])
    charged("dual_to_mu",triangular,b,rhs,2,True)
    charged("series_back_out",triangular,a,b,1)
    sqrt_words(test,q,True)
    assert test.v==initial and sample==test.phase
    test.check_clean()
    tally={k:v for k,v in parts.items() if not k.startswith('isolated')}
    return dict(subtotals=dict(parts),gates_including_pivot_probe=dict(test.ops),chart_T=sum(tally.values()),
        chart_Q=840,chart_HMR=0,with_pivot_Q=test.peak,HMR_per_instance=test.next_mid,mask_coefficients=test.hmr_checked_lanes)
def main():
    s=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    direct=read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(s)==direct['raw_70_moments_sha256']
    x=data()
    if '--fast' in sys.argv:s=np.vstack((s[::101][:1000],s[-14:]))
    out=hashlib.sha256();hdr=hashlib.sha256()
    total=0;last=None
    for i in range(0,len(s),8192):
        section=slice(i,i+8192)
        D=x[section,:36].T.astype(np.int32);D=mul(D,I[D[-1]])
        m=s[section,:35].T.astype(np.int32)
        h,r,y,w=raw(S[D[1::2]],S[D[::2]],S[m])
        hdr.update(h.T.astype(np.uint16).tobytes())
        out.update(np.vstack((D[:-1],sq(w))).T.astype(np.uint16).tobytes())
        val=test(D,m,h,r,y,w)
        total+=val.pop('mask_coefficients')
        if last is not None:assert last==val
        last=val
        if not i or len(w[0])<8192:print('VERIFIED chart',i+len(w[0]),val,flush=True)
    if '--fast' in sys.argv:return
    assert out.hexdigest()==direct['monic_D_K_sha256']
    assert total==102414*408
    assert last['chart_T']==4*(59+129)*42==31584
    store('chart',dict(VERIFIED=dict(scope="Exact gates for both triangular basis changes in both directions, plus one actual pivot and its inverse. The two H17 solves are word references only, charged separately in the price screen.",
        weighted=102400,historical=14,sha_input=sha(x),monic_D_K_sha256=out.hexdigest(),h_sha256=hdr.hexdigest(),chart=last,errors=0,
        pivot_checks_same_as_standalone_not_additive=total),
        PROJECTED=dict(complete_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
