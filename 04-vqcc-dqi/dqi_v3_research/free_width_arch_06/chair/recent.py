# SPDX-License-Identifier: Apache-2.0
"""Recent moments as a temporary chart of the B slots. Two tested circuits
meet via an UNPRICED reversible chart exchange. No state injection in either."""
from local6 import *
sys.path.insert(0,str(HERE6/'chair'))
from hybrid import mixed,couple,tri
from rows35 import wire_layout,make,clear,pa,pack,equal
from unit import mask
from pivot import xorprod
from chart import vdm,powrow
from tree_ranks import append
C=852
OFFSETS=tuple(range(7,35,2))
def projection(s,d,r,t,v,back):
    # A and the recent m words. Multiply by J4(A) then insert the
    # m x 4 middle product once. No A², odd/even double projection or H.
    def scale4():
        diag,finish=mask(s,C,d[0])
        pa.flip0(s,diag,t)
        tri(s,d[1:],[],diag,t,v,not back)
        pa.flip0(s,diag,t);finish()
    if not back:scale4()
    couple(s,d[1:],[],r,v)
    if back:scale4()
def last(s,d,q,e,p,back):
    # Direct E pivot. No tail remains in this chart.
    a,b=e
    def pivot():
        v=s.alloc(12);ag.times_square(s,t,b,v)
        pa.pair_move(s,t,a,b,v);pa.erase_y(s,t,b,v)
    if back:
        t=p;u=make(s,d[0])
        pa.on_bypass(s,a,t)
        pa.high(s,d,q,a,b,u,t,True,True)
        pivot();clear(s,a,t)
        return u
    u=p;t=make(s,a)
    pivot();pa.high(s,d,q,a,b,u,t,False,True)
    clear(s,d[0],u)
    return t
def chart(s,A):
    m=len(A)-1
    deg=m-np.argmax(A[::-1]!=0,axis=0)
    # First m-deg(A) raw entries repair the rank defect. These slots
    # multiply only absent leading coefficients at the middle product.
    return np.where(np.arange(m)[:,None]<m-deg,s[:m],s[m:2*m]),deg

def prepare(src,m):
    words,steps=wire_layout()
    def indices(w):return [r[0]//12 for r in w]
    A,B,E=steps[m];D,Q,_=steps[m+2]
    base=np.ones((len(src),71),np.uint16);base[:,1:]=src[:,:70]
    hit=src[:,70]>=m+2
    flag=hit.astype(np.uint16)
    raw=base.copy();middle=base.copy();out=base.copy()
    t=np.zeros((1,len(src)),np.uint16);w=t.copy()
    defect=np.zeros(len(src),np.int32)
    for pos,u in pieces(src,4096):
        sel=u[70]>=m+2
        if not sel.any():continue
        z=u[:,sel];ix=pos+np.flatnonzero(sel);s=z[:70]
        v=dict(S=s,level=z[70],f=z[71:].reshape(35,2,-1))
        d,q=rows6(v,m)
        a,b=rows6(v,m+2)
        _,_,e=head6(s,m,d,q)
        rr,deg=chart(s,d)
        defect[ix]=m-deg
        raw[np.ix_(ix,indices(A+B))]=np.vstack((d,rr)).T
        middle[np.ix_(ix,indices(A+B+E[:4]))]=np.vstack((d,q,e)).T
        out[np.ix_(ix,indices(D+Q))]=np.vstack((a,b)).T
        t[0,ix]=I[d[0]];w[0,ix]=I[a[0]]
    after=raw.copy();after[:,indices(E[:4])]=middle[:,indices(E[:4])]
    # The gap is exactly the B<->R exchange, including the branch mask.
    bridge=after.copy();bridge[:,indices(B)]=middle[:,indices(B)]
    eq(bridge,middle)
    return flag,defect,raw,after,middle,out,t,w

def test(src,m):
    flag,defect,raw,after,middle,out,t,w=prepare(src,m)
    words,steps=wire_layout();a,b,e=steps[m];c,d,r=steps[m+1]
    N=len(src)
    fv=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    def half(port):
        z,end=(raw,after) if port else (middle,out)
        def run(p,back):
            if port:
                projection(s,a,b,p,e[:4],back)
                return p
            if back:
                p=last(s,c,d,r[:2],p,True)
                return mixed(s,a,b,e[:4],[],p,True)
            p=mixed(s,a,b,e[:4],[],p,False)
            return last(s,c,d,r[:2],p,False)
        s=pa.g.ExactGateSim(pack(z.T)+[fv],N,36,853)
        before=s.v.copy();incoming=make(s,a[0]);equal(s,[incoming],t)
        setup=s.t_count()
        p=run(incoming,False)
        equal(s,words,end.T);equal(s,[p],t if port else w)
        assert s.v[C]==fv
        fw=s.t_count();mid=s.next_mid;ops=s.ops.copy()
        ph=ag.phase_probe(s,853);aft=s.ops.copy()
        h=run(p,True)
        equal(s,[h],t)
        clear(s,a[0],h)
        ret=s.t_count()-fw
        rec=ag.measurement(s,before,ph,ops,mid,N,fw,ret,aft)
        assert s.peak==889
        assert setup==69
        rec.update(inside_fwd=fw-69,inside_back=ret-39,input_hash=sha(z),output_hash=sha(end))
        return rec
    left=half(True);right=half(False)
    assert left['inside_fwd']==left['inside_back']==54*m+612
    assert (right['inside_fwd'],right['inside_back'])==(84*m+1302,84*m+1326)
    print('VERIFIED',m,pop(flag),pop(defect>0),[x[k] for x in (left,right) for k in ('inside_fwd','inside_back')],flush=True)
    return dict(m=m,rows=N,active=pop(flag),off=N-pop(flag),weighted_active=pop(flag[:102400]),
        active_cohorts={tag:pop(flag[sl]) for tag,sl in COHORTS.items() if tag!='all'},
        control_sha=sha(flag),defective=pop(defect>0),defect_max=int(defect.max()),
        port=left,rows_E=right,exchange_T=None,full_Q=None)

def main():
    src=data6()
    if '--fast' in sys.argv:
        for m in (7,19,33):test(src[102000:],m)
        return
    rows={m:test(src,m) for m in OFFSETS}
    done6('recent',dict(sites=rows,scope='Two controlled circuits per cut. The chart exchange is external on each side of the projected residual. Full costs include an artificial reciprocal packet opening and closing for each local verification.'),
        dict(chart_T=None,complete_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
