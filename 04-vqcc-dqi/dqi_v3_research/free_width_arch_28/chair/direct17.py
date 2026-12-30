# SPDX-License-Identifier: Apache-2.0
"""A degree-17 S3 on 71 persistent words. Divide both payloads by C
immediately. A cross sum in a clean pair has its exact sign paid against
the deeper coefficients. All branching is on public dimensions and direction.
"""
from squarefree import *
import deferred as df
from pivot import add,xorprod
from chart import sqrt_words,hold,powrow,axpy
from opposite import no_scratch
from functools import cache
M=A.M
D=A.S3_PLACES
def flat(x):return x[0]+x[1]
def matrix(a):return tuple(tuple(map(int,row)) for row in a)
@cache
def plan(rows):
    a=np.asarray(rows,np.int32).copy();n=len(a);inv=np.eye(n,dtype=np.int32);ops=[]
    for i in range(n):
        k=i+int(np.flatnonzero(a[i:,i])[0])
        if i!=k:
            a[[i,k]]=a[[k,i]];inv[[i,k]]=inv[[k,i]];ops.append(('s',i,k,0))
        v=int(a[i,i])
        if v!=1:
            a[i]=mul(a[i],I[v]);inv[i]=mul(inv[i],I[v]);ops.append(('m',i,i,v))
        for k in range(n):
            if k!=i and a[k,i]:
                v=int(a[k,i]);a[k]^=mul(a[i],v);inv[k]^=mul(inv[i],v);ops.append(('a',i,k,v))
    eq(a,np.eye(n,dtype=np.int32))
    return ops[::-1],inv
def linear(s,x,rows,rev=False):
    ops,_=plan(rows)
    assert len(x)==len(rows)
    for k,i,j,a in (reversed(ops) if rev else ops):
        if k=='m':s.apply_linear(x[i],linear_ops(a)[::-1] if rev else linear_ops(a))
        elif k=='s':s.swap(x[i],x[j])
        else:axpy(s,x[i],x[j],a)
@cache
def grid(n):
    return matrix([powrow(i,n) for i in range(n)])
@cache
def chart(n,d):
    assert n>=2
    b=list(A.quad_mod_coeffs(n-1,d))
    for k in range(n-2):b.append(mul(np.array(powrow(k,n),np.int32),int(I[M.mul(k,k)^k^d])))
    return matrix(b)
@cache
def extrap(n,d):
    k=n-2
    v=mul(np.asarray(powrow(k,n),np.int32),int(I[M.mul(k,k)^k^d]))
    return tuple(map(int,np.bitwise_xor.reduce(mul(v[:,None],plan(chart(n,d))[1]),axis=0)))
def shear(s,head,w,c,d,back):
    # w has n-1 divided evaluations, c has n-2 and its remainder pair.
    m=len(w);assert len(c)==m+1
    if back:linear(s,w,grid(m))
    for j in range(m):
        u,close=(c[j+2],None) if j+1<m else hold(s,c,extrap(len(c),d))
        axpy(s,head[1],head[0],j)
        xorprod(s,head[0],u,w[j])
        axpy(s,head[1],head[0],j)
        if close:close()
    if not back:linear(s,w,grid(m),True)
@cache
def shift(d):
    return next(t for t in range(4096) if M.mul(t,t)^t==d^2048)
def rem(s,w,d):
    l,t=A.quad_mod_coeffs(len(w)-1,d)
    for i in range(2,len(w)):
        axpy(s,w[i],w[0],l[i]);axpy(s,w[i],w[1],t[i])
def native(s,x,d):
    axpy(s,x[1],x[0],shift(d))
@cache
def tensor(d,k=1):
    a=shift(d)
    def row(m):
        return m^sum(((M.mul(a,1<<i)&m).bit_count()%2)<<(12+i) for i in range(12))
    def out(v):
        return M.mul(k,(v&4095)^M.mul(a,v>>12))^(M.mul(k,v>>12)<<12)
    return [(row(x),row(y),out(z)) for x,y,z in df.tensor()]
def prod(s,u,v,z,d):
    s.emit_bipartite(flat(u),flat(v),flat(z),tensor(d))
def stamp(s,tag,op,*args):
    a=s.t_count();v=op(s,*args)
    s.totals[tag]+=s.t_count()-a
    return v
def scale_many(s,c,words,divide):
    u=df.make(s,c,False)
    for x in words:df.scale(s,c,u,x,divide)
    df.clear(s,c,u,False)

def visit(s,c,entries,d,tag,last=False):
    # A divided word is multiplied by the same pivot after its use.
    # A multiplication preceding a future division defers its input
    # signs. A final multiplication pays immediately using 1/Norm(c).
    book=s.books.setdefault(tag,{})
    native(s,c,d)
    items=[];need=[];released=[]
    for key,x,how in entries:
        native(s,x,d)
        div=how=='/'
        masks=df.mul_digit(s,c,x,div)
        if how=='*later':
            assert ('m',key) not in book;book['m',key]=masks
        else:items.append((x,(masks[:12],masks[12:]),not div,div))
        if div:need.append((key,x))
        else:released.append((key,x))
    if items:
        tower,debts=df.invert(s,c,items,book.pop('tower',None),last)
        if tower:book['tower']=tower
        assert len(debts)==2*len(need)
        for i,(key,x) in enumerate(need):
            assert ('d',key) not in book
            book['d',key]=debts[2*i:2*i+2]
            if ('m',key) in book:df.pt.pay(s,book.pop(('m',key)),flat(x))
    for key,x in released:
        if ('d',key) in book:df.retired(s,c,x,book.pop(('d',key)))
    for _,x,_ in entries:native(s,x,d)
    native(s,c,d)
    if last:
        assert not book,(tag,book.keys())
        del s.books[tag]
    no_scratch(s)
def centre(s,b,ys,frames,back):
    tau=[w[0] for w in ys]
    if not back:scale_many(s,b[0],tau,True)
    for side,t in enumerate(tau):
        sig=s.alloc(12)
        def collect(h):add(s,h[side][1],sig)
        def push(q,h):
            for x,y in zip(q,h[side]):xorprod(s,x,t,y)
        if back:
            for r,q,h in frames:collect(h)
            for r,q,h in frames:
                xorprod(s,r[1],sig,t);collect(h);push(q,h)
        else:
            for r,q,h in reversed(frames):
                push(q,h);collect(h);xorprod(s,r[1],sig,t)
            for r,q,h in frames:collect(h)
        s.release(sig)
    if back:scale_many(s,b[0],tau,False)
def cross(s,c,q,ys,i,rev):
    if i==7:return
    di=D[i];R,W=A.s3_tables()[3][i]
    linear(s,c,chart(len(c),di),True)
    for y in ys:
        # Accumulate Z=sum_j w_j [c_j*T_j]_{delta_j} directly in
        # coefficient coordinates. The final product uses delta_i.
        t=s.alloc(24);z=[t[:12],t[12:]]
        def walk(mask=None):
            for j,w in enumerate(W,i+1):
                d=D[j];b=flat(y[2*(j-i):2*(j-i)+2])
                rem(s,c,d)
                if mask is None:s.emit_bipartite(flat(c),b,t,tensor(d,w))
                else:s.pay_bipartite_hmr(flat(c),b,mask,tensor(d,w))
                rem(s,c,d)
        if not rev:
            for a in y[:2]:s.apply_linear(a,linear_ops(R))
        walk();prod(s,q,z,y[:2],di);mask=s.hmr(t);walk(mask);s.settle(mask)
        if rev:
            for a in y[:2]:s.apply_linear(a,linear_ops(R)[::-1])
    linear(s,c,chart(len(c),di))

def recurse(s,a,b,ys,rev,frames=()):
    n=len(b);i=len(frames)
    assert len(a)==n+1 and all(len(y)==n for y in ys)
    if n==1:
        stamp(s,'centre',centre,b,ys,frames,rev);return
    d=D[i]
    r,c=a[:2],a[2:];q,e=b[:2],b[2:]
    heads=[y[:2] for y in ys];low=[y[2:] for y in ys]
    def enter(w,back=False):linear(s,w,chart(len(w),d),back)
    def hs(op):return [(f'h{j}',h,op) for j,h in enumerate(heads)]
    enter(a);enter(b)
    if not rev:
        for y in ys:enter(y)
    stamp(s,'pivot_B',visit,q,[('r',r,'/')]+(hs('*') if rev else []),d,('B',i))
    stamp(s,'sweep',shear,r,c,b,d,False);enter(c)
    stamp(s,'pivot_C',visit,c[:2],[('q',q,'/')]+([] if rev else hs('/')),d,('C',i))
    if rev:stamp(s,'cross',cross,c,q,ys,i,True)
    else:
        for h,w in zip(heads,low):stamp(s,'payload',shear,h,w,c,d,False)
    stamp(s,'sweep',shear,q,e,c,d,False);enter(c,True)
    recurse(s,c,e,low,rev,frames+((r,q,heads),))
    enter(c);stamp(s,'sweep',shear,q,e,c,d,True)
    if rev:
        for h,w in zip(heads,low):stamp(s,'payload',shear,h,w,c,d,True)
    else:stamp(s,'cross',cross,c,q,ys,i,False)
    stamp(s,'pivot_C',visit,c[:2],[('q',q,'*' if rev else '*later')]+(hs('*') if rev else []),d,('C',i),rev)
    enter(c,True);stamp(s,'sweep',shear,r,c,b,d,True)
    stamp(s,'pivot_B',visit,q,[('r',r,'*' if rev else '*later')]+([] if rev else hs('/')),d,('B',i),rev)
    if rev:
        for y in ys:enter(y,True)
    enter(a,True);enter(b,True)

@cache
def crt(n):
    w=np.eye(n,dtype=np.int32);rows=[]
    for d in D:rows.extend(A.quad_mod_coeffs(n-1,d))
    # Coefficients of the quotient by the degree 16 product.
    L=A.s3_tables()[0]
    for i in reversed(range(16,n)):
        w[i-16:i]^=mul(L[:16,None],w[i])
    return matrix(rows+list(w[16:]))
def cells(s,a,v,u,w,H,rev):
    for i in (reversed(range(8)) if rev else range(8)):
        d=D[i];x=a[:2];b=v[:2];t=u[2*i:2*i+2];y=w[2*i:2*i+2]
        rem(s,a,d);rem(s,v,d)
        def rotate(x,y):
            k=int(A.SQRT[d])
            axpy(s,x[0],y[0],k);axpy(s,x[1],y[0],d)
            axpy(s,x[0],y[1],1);axpy(s,x[1],y[1],k^1)
        def trace():
            alpha=A.s3_tables()[2][i][1]
            s.apply_linear(H,linear_ops(alpha)[::-1])
            xorprod(s,x[0],y[1],H)
            add(s,y[1],y[0]);xorprod(s,x[1],y[0],H);add(s,y[1],y[0])
            s.apply_linear(H,linear_ops(alpha))
        if not rev:trace()
        rotate(x,b);rotate(y,t)
        def run(z,key):
            native(s,b,d);native(s,z,d)
            mask=df.mul_digit(s,b,z,rev)
            if not rev:s.books['cell',i,key]=mask
            else:
                df.pt.narrow(s,b,[(z,(mask[:12],mask[12:]),False,True)],False)
                df.pt.pay(s,s.books.pop(('cell',i,key)),flat(z))
            native(s,z,d);native(s,b,d)
        run(t if rev else y,rev)
        prod(s,x,t,y,d)
        run(y if rev else t,not rev)
        rotate(y,t);rotate(x,b)
        if rev:trace()
        rem(s,v,d);rem(s,a,d)
def outside(s,a,v,u,w,H,up,rev):
    q=v[-1];lead=a[-1]
    if not up:
        if not rev:scale_many(s,lead,[q,H],True)
        for k,r in enumerate(a[:-1]):
            xorprod(s,r,q,v[k]);xorprod(s,r,H,u[k])
        if rev:scale_many(s,lead,[q,H],False)
    else:
        if rev:
            scale_many(s,lead,[q],True)
            xorprod(s,q,w[-1],u[-1]);xorprod(s,q,u[-1],H)
        for k,r in enumerate(a[:-1]):xorprod(s,r,q,v[k])
        if not rev:
            xorprod(s,q,u[-1],H);xorprod(s,q,w[-1],u[-1])
            scale_many(s,lead,[q],False)
def convert_gates(s,regs,rev=False):
    if not rev:s.books={}
    old=s.t_count();s.totals=Counter()
    d=regs[:36];payload=regs[36:]
    a,v=d[1::2],d[::2];u,w=payload[:-1:2],payload[1::2];H=payload[-1]
    sqrt_words(s,regs)
    if rev:
        linear(s,u+[H],crt(18));linear(s,w,crt(17))
        s.swap(H,w[-1]);s.swap(u[-1],H)
        stamp(s,'cells',cells,a,v,u,w,H,True)
    stamp(s,'outer',outside,a,v,u,w,H,rev,rev)
    recurse(s,a,v[:-1],[u,w],rev)
    stamp(s,'outer',outside,a,v,u,w,H,not rev,rev)
    if not rev:
        stamp(s,'cells',cells,a,v,u,w,H,False)
        s.swap(u[-1],H);s.swap(H,w[-1])
        linear(s,u+[H],crt(18),True);linear(s,w,crt(17),True)
    sqrt_words(s,regs,True)
    if rev:assert not s.books
    no_scratch(s)
    assert sum(s.totals.values())==s.t_count()-old
    print('GATES',rev,s.t_count()-old,s.peak,len(s.hmr_targets),dict(s.totals),flush=True)
    return dict(s.totals)
def compare(s,regs,want):
    b=pack(want.T);bad=[(i//12,i%12,(s.v[x]^b[i]).bit_count()) for i,x in enumerate(sum(regs,[])) if s.v[x]!=b[i]]
    assert not bad,(len(bad),bad[:8])
def main():
    q='--fast' in sys.argv
    # Short check uses one sample of every available weight and several
    # real pivots, retaining the zero-support case.
    x,raw,oracle,support=witness(q)
    if q:x=x[np.unique(np.r_[np.arange(12),np.unique(first(x[:,:36].T.astype(np.int32)),return_index=True)[1]])]
    v,_=padded(x,A.build_padding_family())
    want,errors,_=convert(v);assert not errors,errors[:5]
    del raw,oracle,x
    n=len(v);s=g.ExactGateSim(pack(v.T),n,24,852)
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    f=convert_gates(s,w)
    compare(s,w,want)
    a=s.t_count();m=s.next_mid;ops=s.ops.copy();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=convert_gates(s,w,True)
    rec=ag.measurement(s,before,phase,ops,m,n,a,s.t_count()-a,after)
    print('VERIFIED isolated',n,s.t_count(),s.peak,rec['sign_lane_pairs'],flush=True)
    rec.update(forward=f,backward=b,pending=pending,total_T=s.t_count(),input_sha=sha(v),output_sha=sha(want))
    finish('direct17',rec,scope='New converter on supplied squarefree padded D and numerator. Phase probe only.')
if __name__=='__main__':main()
