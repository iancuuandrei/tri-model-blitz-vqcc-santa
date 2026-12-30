# SPDX-License-Identifier: Apache-2.0
"""Retest the original 7 boundary and the common 9 mask after applying
the same streaming rule. Adapted from round 06 astra_seven/check.py."""
from local7 import *
from rows35 import wire_layout,make,clear,pa,pack,equal,row,row2
from pivot import add,xorprod,payprod
from ordered import start,erase,high
from bank7 import square_pair,settle
from hwalk import encodeH
import fixed
C=852

def group(m):
    return list(range(1,7-m)) if m<4 else []

def inject(s,d,q,H,t,A,L,M,k):
    """A=a1 or a bypass payload. L and M vanish on every bypass.
    At k=4,m=2 q[0] is the old constant. At k=2,3 it holds a[2:].
    No references, packet oracle or overwritten H enter the calculation.
    """
    m = len(q)
    R = s.alloc(12)
    terms = []
    def prod(l,r):
        xorprod(s,l,r,R)
        terms.append((False,l,r))
    def sq(l,r):
        ag.times_square(s,l,r,R)
        terms.append((True,l,r))
    ops = ag.square_ops()
    if k==1:
        sq(t,A)
    elif k==4 and m==1:
        # q0=1 and a4=0. Fold the extra square into the clean word.
        sq(t,A)
        s.apply_linear(R,ops)
    elif k==4 and m==2:
        # Fold the borrowed contribution into the d0 H4 product.
        # (d0+q0)H4 + q0 (sqrt(H4)+t² A)² = d0 H4 + q0 e1².
        D=H[4]
        add(s,q[0],d[0])
        xorprod(s,d[0],D,R)
        add(s,q[0],d[0])
        s.apply_linear(D,ops[::-1])
        ag.times_square(s,t,A,D)
        ag.times_square(s,D,q[0],R)
    elif k<=m+1:
        sq(t,q[k-2])
    if k>=2:
        for i in range(int(k==4 and m==2),min(m,k-2)+1):
            prod(d[i],H[k-i])
    square_pair(s,R,L,M,H[2*k:2*k+2],k in group(m))
    if k==4 and m==1:
        # Pay in the basis used at the output, including the square of t²A.
        ms = s.hmr(R)
        s.apply_linear(t,ops)
        s.apply_linear(A,ops)
        ag.times_square(s,t,A,ms,True)
        s.apply_linear(A,ops[::-1])
        s.apply_linear(t,ops[::-1])
        terms=terms[1:]
    else:
        ms = s.hmr(R)
    if k==4 and m==2:
        ag.times_square(s,D,q[0],ms,True)
        ag.times_square(s,t,A,D)
        s.apply_linear(D,ops)
        add(s,q[0],d[0])
        payprod(s,d[0],D,ms)
        add(s,q[0],d[0])
    for square,l,r in terms:
        if square:
            ag.times_square(s,l,r,ms,True)
        else:
            payprod(s,l,r,ms)
    s.settle(ms)

def step(s,d,q,H,packet,back):
    """Five words for the pivot, including the two occupied inputs."""
    m = len(q)
    assert 1<=m<=4
    x,y = H[:2]
    if not back:
        u=packet
        pa.on_bypass(s,x,u)
        t=s.alloc(12)
        xorprod(s,d[0],x,t)
        erase(s,x,u,t)
        s.swap(x,t)
        s.release(t)
        a=pa.rcpt(s,x,False)
        s.swap(x,a)
        t=a
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(s,y,t,w,True)
        s.swap(y,w)
        s.release(w)
    else:
        t=packet
        u=make(s,d[0])
        # Preserve the second bypass payload inside the unmasked a1.
        pa.on_bypass(s,x,t)
    L=s.alloc(12)
    xorprod(s,u,x,L)
    erase(s,x,d[0],L)
    if back:
        xorprod(s,L,d[1],y)
        xorprod(s,u,y,x)
        xorprod(s,L,d[1],y)
        s.swap(x,y)
        ag.erase_product(s,L,t,u)
    elif m>=3:
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)
    else:
        # L(d1+t)=L d1 + c/d0. Transform u directly into a1.
        xorprod(s,d[0],y,u)
        if m==1:
            high(s,d,q,L,y)
        add(s,t,d[1])
        xorprod(s,L,d[1],u)
        add(s,t,d[1])
        s.swap(x,u)
        s.release(u)
    # x=a1 (or one of the bypass payloads), y=M. One free word.
    def run(k):
        inject(s,d,q,H,t,x,L,y,k)
    if back:settle(s,L,y,H,group(m))
    if m==2 and not back:
        run(4)
        high(s,d,q,L,y)
    end=3 if m==2 else 6-m
    for k in (range(1,end+1) if back else range(end,0,-1)):
        run(k)
    if m==2 and back:
        # Restore just q0 for k=4, leaving q1 + M*d1 in the last slot.
        add(s,d[2],d[1])
        ag.spread(s,y,d[1],q,[1,1])
        add(s,d[2],d[1])
        add(s,y,L)
        xorprod(s,L,d[2],q[0])
        add(s,y,L)
        run(4)
    if not back:settle(s,L,y,H,group(m))
    u=s.alloc(12)
    xorprod(s,L,t,u)
    if not back:
        # M=u*a1 + d1*u*L. Its former wires hold the product u*L.
        ms=s.hmr(y,release=False)
        payprod(s,u,x,ms)
        xorprod(s,u,L,y)
        payprod(s,d[1],y,ms)
        s.settle(ms)
        erase(s,y,u,L)
        pa.cswap(s,C,x,y)
        xorprod(s,d[0],L,x)
        ag.erase_product(s,u,x,L)
        pa.on_bypass(s,y,t)
        clear(s,d[0],u)
        return t
    # Return x=a1 to a0 on active lanes. Its bypass contents stay put.
    if m>=3:
        high(s,d,q,L,y,x)
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
    else:
        # a1 + M d1 + (L+M)(d0+d1) = a0. Fan out M d1 once.
        ag.spread(s,y,d[1],[x,q[-1]],[1,1])
        add(s,d[1],d[0])
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
        add(s,d[1],d[0])
    ag.erase_product(s,u,x,L)
    pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    pa.on_bypass(s,x,u)
    return u


def advance(s,steps,m,t,back):
    d,q,H=steps[m]
    if not m:return start(s,H,t,back,6)
    if m<5:return step(s,d,q,H,t,back)
    if m==5:return row2(s,d,q,H[0],H[1],t,back,H[2:4])
    return row(s,d,q,H[0],H[1],t,back)

def test(src,stop):
    n=len(src);z=np.ones((n,71),np.uint16);z[:,1:]=src[:,:70]
    c=src[:,70]>=stop
    h={(7,i):np.zeros((n,16),np.uint16) for i in range(1,8)}
    _,steps=wire_layout()
    for a in h.values():a[:,:15]=z[:,:15]
    for pos,u in pieces(src,4096):
        sel=u[70]>=stop
        if not sel.any():continue
        ix=pos+np.flatnonzero(sel);d=homogeneous(len(ix));q=d[:0];e=u[:14,sel]
        for i in range(1,8):
            d,q,e=ag.forward(d,q,e,1)
            t=encodeH(d,q,e) if len(e) else d[:0]
            dr,qr,hr=steps[i]
            slots=[a[0]//12 for a in dr+qr+hr[:len(e)]]+[15]
            h[7,i][np.ix_(ix,slots)]=np.vstack((d,q,t,I[d[0]])).T
    n=len(z);ctrl=c.astype(np.uint16)
    bits=int.from_bytes(np.packbits(ctrl,bitorder='little').tobytes(),'little')
    words,steps=wire_layout()
    s=pa.g.ExactGateSim(pack(z.T)+[bits],n,36,853);orig=s.v.copy()
    def compare(i,t):
        equal(s,words[:15]+[t],h[7,i].T)
        assert s.live==865 and s.v[180:853]==orig[180:853]
        assert s.phase==phase and not s.hmr_targets and not s.hmr_paid
        assert all(not s.v[a] for a in s.spare)
    def walk(t,back):
        stamps=[]
        for i in (range(6,-1,-1) if back else range(7)):
            if back:compare(i+1,t)
            tick=s.t_count()
            t=advance(s,steps,i,t,back)
            stamps.append(s.t_count()-tick)
            if not back:compare(i+1,t)
        return t,stamps
    phase=0
    p,f=walk(None,False)
    final=z.copy();final[:,:15]=h[7,7][:,:15]
    equal(s,words,final.T)
    clear(s,steps[7][0][0],p);s.check_clean()
    fw=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,853);after=s.ops.copy()
    p=make(s,steps[7][0][0])
    _,b=walk(p,True)
    result=ag.measurement(s,orig,phase,ops,mid,n,fw,s.t_count()-fw,after)
    result.update(control_sha=sha(ctrl),input_sha=sha(z),output_sha=sha(final),
        active=pop(c),off=pop(~c),threshold=stop,rows_fwd=f,rows_back=b[::-1])
    print('VERIFIED',stop,n,pop(c),fw,result['return_T'],s.peak,result['sign_lane_pairs'],flush=True)
    return result
def main():
    check6()
    src=data6();fast='--fast' in sys.argv
    if fast:src=src[-1090:]
    a=test(src,7);b=test(src,9)
    if fast:return
    old=read(OLD6/'astra_seven'/'receipt.json')['VERIFIED']['measured']
    joined=rec7('combined')['VERIFIED']['fixed']
    for k in ('control_sha','input_sha','output_sha','active','peak_Q'):
        assert a[k]==old[k]
    assert b['output_sha']==joined['input_sha'] and b['control_sha']==joined['control_sha']
    total=a['forward_T']+a['return_T']
    assert total==b['forward_T']+b['return_T']
    done7('short',dict(seven=a,common=b,closed_T=total,saved_vs_old=14226-total,
        scope='Original seven-step flag, plus separate replay with the nine-step enable to match the actual fixed cut. The second test keeps 59 further samples on bypass.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
