# SPDX-License-Identifier: Apache-2.0
"""Stream E_j directly inside the pivot using the reciprocal of E_0.
The row interpolation and simulator harness adapt free_width_arch_05/chair/hpair.
The common control is supplied. Every active x is nonzero.
"""
from local6 import *
sys.path.insert(0,str(HERE6/'chair'))
from hybrid import first,mixed,change
from rows35 import wire_layout,ordinary,make,clear,pa,pack,equal,row,row2
from pivot import xorprod,payprod
from chart import axpy,hold,vdm,powrow
from prefix import start

def consume(s,d,q,e,packet,back):
    x,y=e[:2]
    width=len(e)//2-1
    assert 2<=width<=5 and len(e)%2==0 and len(q)>0
    def erase(reg,l,r,square=False):
        ms=s.hmr(reg,release=False)
        if square:ag.times_square(s,l,r,ms,True)
        else:payprod(s,l,r,ms)
        s.settle(ms)

    def update(a):
        # a = c/(d0*x). Only a and the output accumulator W are live
        # while paying the quadratic source terms. No extra sign cache.
        def contribute(j,W,pay):
            for i in range(min(len(d),j+1)):
                (payprod if pay else xorprod)(s,d[i],e[j-i],W)
            for k in range(j//2):
                r=j-2-2*k
                if r>=len(q):continue
                assert k<=1
                w=s.alloc(12)
                for i in range(k+1):xorprod(s,d[i],e[k-i],w)
                if len(q)==1:
                    # Only used at row 1, q0=D0=1 even on bypass.
                    # Using the actual word here also tests arbitrary bypass data.
                    assert r==0
                ag.times_square(s,w,q[r],W,pay)
                ms=s.hmr(w)
                for i in range(k+1):payprod(s,d[i],e[k-i],ms)
                s.settle(ms)
        for j in (range(1,width+1) if back else range(width,0,-1)):
            W=s.alloc(12);contribute(j,W,False)
            r=s.alloc(12);xorprod(s,a,W,r)
            ag.times_square(s,r,x,e[2*j]);ag.times_square(s,r,y,e[2*j+1])
            ag.erase_product(s,a,W,r)
            ms=s.hmr(W);contribute(j,ms,True);s.settle(ms)
    def x_to_a(u):
        h=make(s,x);a=s.alloc(12);xorprod(s,u,h,a)
        ag.erase_product(s,d[0],a,h);ag.erase_product(s,x,a,u)
        update(a)
        u=s.alloc(12);xorprod(s,x,a,u)
        pa.on_bypass(s,x,u)
        w=s.alloc(12);xorprod(s,x,d[0],w)
        erase(x,u,w)
        s.swap(x,a);s.release(a)
        return w,u
    def a_to_x(u):
        w=s.alloc(12);xorprod(s,t,u,w)
        ag.erase_product(s,d[0],w,t)
        pa.on_bypass(s,w,u)
        ag.erase_product(s,w,x,u)
        s.swap(w,x)
        update(w)
        u=s.alloc(12);xorprod(s,x,w,u)
        h=s.alloc(12);xorprod(s,d[0],w,h)
        ag.erase_product(s,u,h,w)
        clear(s,x,h)
        return u
    def y_to_m():
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(y,t,w,True)
        s.swap(y,w);s.release(w)
    def m_to_y():
        w=s.alloc(12)
        ag.times_square(s,t,y,w)
        erase(y,x,w,True)
        s.swap(y,w);s.release(w)
        pa.on_bypass(s,y,t)
    if not back:
        t,u=x_to_a(packet);y_to_m()
    else:
        t=packet;u=make(s,d[0])
        pa.on_bypass(s,x,u);pa.on_bypass(s,y,t)
    L=s.alloc(12);xorprod(s,u,x,L)
    n=len(q);rows=vdm(n+1)
    def high():
        for k in range(1,n+1):
            axpy(s,y,L,k)
            h,close=hold(s,d[1:],powrow(k,n))
            ag.spread(s,L,h,q,rows[k][1:])
            close();axpy(s,y,L,k)
    def finish():ag.spread(s,L,d[1],[y]+q,rows[0])
    if not back:high()
    else:finish()
    # x=d0 L can be measured. Use its wires to change M to d0 M.
    erase(x,d[0],L)
    xorprod(s,u if back else d[0],y,x)
    erase(y,d[0] if back else u,x)
    s.swap(x,y)
    xorprod(s,d[0],L,x)
    if not back:finish()
    else:high()
    ag.erase_product(s,u,x,L)
    if not back:
        pa.on_bypass(s,y,t);pa.on_bypass(s,x,u)
        clear(s,d[0],u)
        return t
    m_to_y();return a_to_x(u)

from hwalk import encodeH
def case(src,b,k,stop):
    # k initial pairs of E and b-k pairs of H. stop>0 converts
    # the remaining E registers to H before row stop.
    assert 1<=stop<b and (k==0 or (stop<k<b and k-stop+1>=b-k))
    words,steps=wire_layout()
    z=np.ones((len(src),71),np.uint16);z[:,1:]=src[:,:70]
    hit=src[:,70]>=b
    flag=hit.astype(np.uint16);N=len(z)
    data=pack(z.T)+[int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')]
    sim=pa.g.ExactGateSim(data,N,36,853);orig=sim.v.copy()
    checks={}
    def compare(m,live):
        # Independent check from the stored forward multipliers and raw S.
        phys=z.copy();all_t=np.zeros((1,N),np.uint16)
        d0,q0,e0=steps[m]
        loc=[a[0]//12 for a in d0+q0+e0[:2*(b-m)]]
        for pos,v in pieces(src,4096):
            sel=v[70]>=b
            if not sel.any():continue
            u=v[:,sel];ix=pos+np.flatnonzero(sel)
            d,q=rows6(dict(level=u[70],f=u[71:].reshape(35,2,-1)),m)
            assert d[0].all()
            out=[d,q]
            if m<b:
                E=np.stack([np.bitwise_xor.reduce(mul(d,u[m+i:2*m+i+1][::-1]),axis=0) for i in range(2*(b-m))])
                assert E[0].all()
                n=2*(k-m) if k and m<=stop else 0
                out.extend([E[:n],encodeH(d,q,E)[n:]])
            phys[np.ix_(ix,loc)]=np.vstack(out).T
            all_t[0,ix]=I[d[0]]
        equal(sim,words,phys.T);equal(sim,[live],all_t)
        assert sim.v[852]==orig[852]
        checks[m]=sha(phys)
    def run(t,back):
        stamps={}
        for m in (range(b-1,-1,-1) if back else range(b)):
            d,q,e=steps[m];pre=sim.t_count()
            e=e[:2*(b-m)];n=2*(k-m)
            if not m:
                t=first(sim,d,e[:n],e[n:],t,back) if k else start(sim,e,t,back,b-1)
            elif m<stop:
                t=mixed(sim,d,q,e[:n],e[n:],t,back)
            else:
                def boundary(t):
                    old=sim.t_count();change(sim,d,q,e[:n],t,back)
                    stamps['change']=sim.t_count()-old
                if k and m==stop and not back:boundary(t)
                if m==b-1:t=row(sim,d,q,e[0],e[1],t,back)
                elif m==b-2:t=row2(sim,d,q,e[0],e[1],t,back,e[2:])
                else:t=consume(sim,d,q,e,t,back)
                if k and m==stop and back:boundary(t)
            stamps[str(m)]=sim.t_count()-pre-(stamps['change'] if k and m==stop else 0)
            if not back and m+1 in (stop,b-2,b):compare(m+1,t)
        return t,stamps
    t,forward=run(None,False)
    clear(sim,steps[b][0][0],t);sim.check_clean()
    fw=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    t=make(sim,steps[b][0][0])
    _,back=run(t,True);ret=sim.t_count()-fw
    r=ag.measurement(sim,orig,phase,ops,mid,N,fw,ret,after)
    print('VERIFIED',b,k,stop,N,pop(hit),forward,fw,ret,sim.peak,r['sign_lane_pairs'],flush=True)
    assert ret-fw==12*(stop-1) and sim.peak==889
    r.update(degree=b,E_pairs=k,to_H=stop,active=pop(hit),off=pop(~hit),control_sha=sha(flag),
      input_sha=sha(z),output_sha=checks[b],checkpoints=checks,forward_rows=forward,reverse_rows=back,
      active_cohorts={tag:pop(hit[sl]) for tag,sl in COHORTS.items() if tag!='all'})
    return r
def main():
    src=data6()
    if '--fast' in sys.argv:src=src[102000:]
    h=case(src,7,5,4)
    t=case(src,9,6,4)
    if '--fast' in sys.argv:return
    h0=rec6('hybrid')['VERIFIED']['measured']
    for key in ('control_sha','input_sha','output_sha','active','off','peak_Q'):
        assert h[key]==h0[key]
    p7=sum(h[k] for k in ('forward_T','return_T'))
    p9=sum(t[k] for k in ('forward_T','return_T'))
    assert p7==17634 and p9==31482
    budget7=180582-19854+p7
    rows=sum(42*(m+1)+f for m,f in [(7,576),(8,363)])
    assert rows==1653
    P7=84*(7+5)+222+24*(7-1)
    budget9=budget7-p7-2*(rows+P7)+p9
    done6('ladder',dict(prefix_7=h,prefix_9=t,additional_rows_T_both=2*rows,
         marginal_T_after_rows=p9-p7-2*rows,scope='Two controlled prefixes, respective enables level>=7 and level>=9. Cost differences are static. Earlier stops, skips and generation of the controls are not synthesized.'),
         dict(build=False,net_saving=None,full_T=None,new_score=None,
           proxy_7_T_both=2*P7,prefix7_front_T=budget7,prefix7_B=score6(budget7),
           prefix9_front_T=budget9,prefix9_B=score6(budget9)))
if __name__=='__main__':main()
