# SPDX-License-Identifier: Apache-2.0
"""A complete q-coordinate simple clock 18 -> 19, including both W shears.
Input is exactly the preceding F,G,Y, without any prefabricated low tap or pivot.
The fixture is computed independently using both residuals, not the low-window equations.
"""
from spine import *
I=18;L=17;K=9
def fixture(q):
    source=j.data6()[j.COHORTS['weighted']]
    if q:source=source[::79]
    n=len(source);_,lin,_=B.h_matrices()
    src=np.empty((n,71),np.uint16);dst=np.empty_like(src)
    for a in range(0,n,2048):
        raw=source[a:a+2048,69::-1].T.astype(Z);m=len(raw[0])
        f=np.ones((1,m),Z);g0=zero(0,m)
        u=B.linear_mat(lin,raw).reshape(35,2,m)
        v=zero(*u.shape);v[0,0]=1
        for i in range(I+1):
            fc=B.q_pack_words(f,(i+2)//2)[0]
            assert u[0].any(0).all() and fc.any(0).all()
            d=qinv(qmul(fc,u[0])[0])
            fn=B.r16.br.timesq(g0)
            fn[:-1]^=mul(d[0],f);fn[1:]^=mul(d[1],f)
            if i==I:
                y=prod(u,v,L)
                src[a:a+m]=np.vstack((f,g0,y.reshape(2*L,m))).T
                # Cross-check the separate product-state recurrence.
                fq=B.q_pack_words(f,10);gq=B.q_pack_words(g0,9)
                w=y.copy()
                f1,d1=step(fq,gq,w,0)
                eq(d,d1[0]);eq(fn,B.q_unpack_words(f1,len(fn)))
            un=prod(d[None],u,len(u))^v
            assert not un[0].any()
            u,v=un[1:],u[:-1]
            f,g0=fn,f
        yn=prod(u,v,L-1)
        eq(yn,w[1:])
        dst[a:a+m]=np.vstack((f,g0,yn.reshape(2*(L-1),m))).T
    return src,dst

def scaled(s,c,w,divide):
    h=B.mul_digit(s,c,w,divide)
    B.pt.narrow(s,c,[(w,(h[:12],h[12:]),not divide,divide)],False)

def triangular(s,f,data,divide):
    # R23's middle product split. Reclaim the inverse between consecutive
    # leaves to keep the 71-word boundary and at most 28 spare wires.
    n=len(data);df=len(f)-1
    if not n:return
    if n==1:
        scaled(s,f[:2],data[0],divide)
        return
    _,(k,u,v)=B.tri_dp(n,df)
    def cross():
        x=sum(data[k-u:k],[]);y=sum(data[k:k+v],[])
        for a,b,w in B.cross_plan(u,v,df,1):
            l,close=B.hold(s,f,a);r,end=B.hold(s,x,b)
            B.ag.spread(s,l,r,y,w)
            end();close()
    first,second=(data[:k],data[k:]) if divide else (data[k:],data[:k])
    triangular(s,f,first,divide);cross();triangular(s,f,second,divide)

def sweep(s,f,x,offset,first_index,asc):
    # At offset zero the first input W0 is reconstructed separately.
    n=len(x);k=(n-offset+1)//2
    for i in (range(first_index,k) if asc else range(k-1,first_index-1,-1)):
        start=offset+2*i
        assert start>i
        for p in range(n-start):
            t=start+p
            s.emit_bipartite(f[2*p]+f[2*p+1],B.both(x[i]),sum(sum(x[t:t+2],[]),[]),net(t+1<n))

def active_border(s,fn,y):
    # W0=1/(F' mod q). The unshifted product by F'[0] contributes only
    # carry b^2 * conjugate(F'[0]). Obtain b from the inverse norm.
    c=fn[:2]
    p,sn,st=B._open_inv_tower(s,c)
    b=s.alloc(12);B.xorprod(s,p,c[1],b)
    border(s,c,y[1],b)
    h=s.hmr(b);payprod(s,p,c[1],h);s.settle(h)
    B._close_inv_tower(s,c,p,sn,st)
    B.inv24_inplace(s,c)
    for r in range(1,len(y)):
        s.emit_bipartite(fn[2*r]+fn[2*r+1],B.both(c),sum(sum(y[r:r+2],[]),[]),net(r+1<len(y)))
    B.inv24_inplace(s,c)
def simulate(src,dst):
    n=len(src);start=B.pack(src.T)
    s=g.ExactGateSim(start,n,28,852);before=s.v.copy()
    w=[list(range(12*k,12*(k+1))) for k in range(71)]
    f,g0=w[:19],w[19:37]
    flat=w[37:];yy=[flat[i:i+2] for i in range(0,len(flat),2)]
    d=yy[0];fn=d+g0
    book=Counter()
    def charge(k,op,*args):
        a=s.t_count();z=op(s,*args)
        book[k]+=s.t_count()-a
        return z
    def before_transfer(back):
        if not back:
            B.split(s,f)
            charge('first_tri',triangular,f,yy[:K],False)
            B.split(s,f,True)
        if back:
            charge('pivot_inverse',B.inv24_inplace,d)
            B.split(s,f)
            charge('pivot_product',scaled,f[:2],d,True)
            B.split(s,f,True)
        B.to_q_gates(s,g0)
        charge('first_shear',sweep,g0,yy[:K],1,0,not back)
        B.to_q_gates(s,g0,True)
        if back:
            B.split(s,f)
            charge('first_tri',triangular,f,yy[:K],True)
            B.split(s,f,True)
        else:
            B.split(s,f)
            charge('pivot_product',scaled,f[:2],d,False)
            B.split(s,f,True)
            charge('pivot_inverse',B.inv24_inplace,d)
    def after_transfer(back):
        if back:
            B.split(s,f)
            charge('second_tri',triangular,f,yy[1:K],False)
            B.split(s,f,True)
        B.to_q_gates(s,fn)
        if back:charge('W0',active_border,fn,yy[:K])
        charge('second_shear',sweep,fn,yy[:K],0,1,back)
        if not back:charge('W0',active_border,fn,yy[:K])
        B.to_q_gates(s,fn,True)
        if not back:
            B.split(s,f)
            charge('second_tri',triangular,f,yy[1:K],True)
            B.split(s,f,True)
    before_transfer(False)
    charge('high',top,flat,L,False)
    debt=charge('continuant',B.advance_fg,d,f,g0)
    after_transfer(False)
    assert s.live==852 and not any(s.v[z] for z in s.spare)
    B.equal_sim(s,fn+f+flat[2:],dst.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    forward=dict(book)
    phase=B.ag.phase_probe(s,852);after=s.ops.copy()
    after_transfer(True)
    charge('continuant',B.retreat_fg,d,f,g0,debt)
    charge('high',top,flat,L,True)
    before_transfer(True)
    rec=B.ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert pending==24 and rec['peak_Q']<=880 and sum(book.values())==s.t_count()
    rec.update(input_sha=checksum_array(src),output_sha=checksum_array(dst),pending=24,
               total_T=s.t_count(),forward_ledger=forward,ledger=dict(book))
    return rec
def main():
    q='--fast' in sys.argv
    x,y=fixture(q)
    print('VERIFIED fixture',len(x),flush=True)
    rec=simulate(x,y)
    print('VERIFIED',len(x),rec['peak_Q'],rec['total_T'],rec['ledger'],flush=True)
    ref=json.loads((ROOT27/'receipts'/'spine.json').read_text('utf-8-sig'))['VERIFIED']['cuts']['18']
    partial=ref['forward_T']+ref['return_T']
    assert partial==rec['ledger']['continuant']+rec['ledger']['high']
    finish('whole18',dict(physical=rec,overlap_T=partial,increment_T=rec['total_T']-partial),
        scope='Exact simple block 18 to 19. Remaining input steps must supply F,G,Y at this cut and process its full result.')
if __name__=='__main__':main()
