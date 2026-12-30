# SPDX-License-Identifier: Apache-2.0
"""Temporal reuse of the two pivot words. Fixed DQI prefix, ordinary branch only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j
from rows35 import wire_layout,make,clear,pa,pack,equal,row,row2
from prefix import start
from pivot import xorprod,payprod
from chart import axpy,hold,vdm,powrow
import json
np=j.np
ag=j.ag

def fused(s,d,q,e,packet,back):
    # u is initially c/d0, t finally c/a0. The bypass parks x,y in u,t.
    x,y=e[:2]
    n=len(q)
    assert 1<=n<=4
    def erase(reg,l,r,square=False):
        ms=s.hmr(reg,release=False)
        if square:ag.times_square(s,l,r,ms,True)
        else:payprod(s,l,r,ms)
        s.settle(ms)
    def x_to_a():
        pa.on_bypass(s,x,u)
        w=s.alloc(12);xorprod(s,x,d[0],w)
        erase(x,u,w)
        s.swap(x,w);s.release(w)
        w=pa.rcpt(s,x,False)
        s.swap(x,w)
        return w
    deferred=None
    def a_to_x():
        s.swap(x,t);pa.unrcpt(s,x,t,False)
        w=s.alloc(12);xorprod(s,x,u,w)
        erase(x,d[0],w)
        s.swap(x,w);s.release(w)
        if deferred is not None:
            payprod(s,d[1],x,deferred);s.settle(deferred)
        pa.on_bypass(s,x,u)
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
        if deferred is not None:payprod(s,d[0],y,deferred)
        pa.on_bypass(s,y,t)
    if not back:
        u=packet;t=x_to_a();y_to_m()
    else:
        t=packet;u=make(s,d[0])
        pa.on_bypass(s,y,t);pa.on_bypass(s,y,x)
    L=s.alloc(12)

    def left():
        # x=a0, y=M, u=c/d0 or Xoff. Release both x,u with HMR.
        if not back:
            xorprod(s,u,x,L)
            erase(x,d[0],L)
            pa.on_bypass(s,x,u)
            erase(u,t,L)
        else:
            xorprod(s,t,L,u)
            xorprod(s,d[0],L,x)
            erase(L,u,x)
    def right():
        # (x,y,u,t,L)=(a1 or Xoff,M,0,t,L). K=tL^2=u0*L, u0=c/d0.
        # u0^2=tK, a0=d0^2 K, and M=u0*a1+K*d1.
        if not back:
            ag.times_square(s,L,t,u)
            erase(L,d[0],u)
            xorprod(s,t,u,L)
            s.apply_linear(L,ag.square_ops()[::-1])
            ms=s.hmr(y,release=False)
            payprod(s,L,x,ms);payprod(s,u,d[1],ms);s.settle(ms)
            ag.times_square(s,d[0],u,y)
            erase(u,L,y,True)
            s.swap(x,y);s.swap(L,u)
        else:
            ag.times_square(s,u,x,L)
            erase(x,d[0],L,True)
            xorprod(s,u,y,x);xorprod(s,L,d[1],x)
            s.apply_linear(u,ag.square_ops())
            erase(u,t,L)
            xorprod(s,d[0],L,u)
            erase(L,u,t,True)
            s.swap(x,y);s.swap(L,u)
    def high():
        # Apply the whole product before either f coefficient is lost.
        rows=vdm(n+1)
        for k in range(1,n+1):
            axpy(s,y,L,k)
            h,close=hold(s,d[1:],powrow(k,n))
            ag.spread(s,L,h,q,rows[k][1:])
            close();axpy(s,y,L,k)
        ag.spread(s,L,d[1],[x]+q,rows[0])
    def inject(w,r):
        ag.times_square(s,w,L,e[2*r])
        ag.times_square(s,w,y,e[2*r+1])
    def advance():
        # At n=2 project r=4 with the old q0 before the high update.
        # u is temporarily e1=t^2*a1 on and Xoff off.
        def transient():
            pa.on_bypass(s,x,u)
            xorprod(s,d[0],y,x);xorprod(s,d[1],L,x)
            ag.times_square(s,t,x,u)
            ms=s.hmr(x,release=False)
            payprod(s,d[0],y,ms);payprod(s,d[1],L,ms);s.settle(ms)
        def release():
            nonlocal deferred
            # Route Xoff away. Measure e1 now and pay d0*y + d1*x
            # only when the two original H words have been restored.
            pa.on_bypass(s,x,u)
            deferred=s.hmr(u,release=False)
            s.swap(x,u)
        def exceptional():
            def value(dest,pay):
                for i in range(3):
                    (payprod if pay else xorprod)(s,d[i],e[4-i],dest)
                ag.times_square(s,u,q[0],dest,pay)
            value(x,False);inject(x,4)
            ms=s.hmr(x,release=False);value(ms,True);s.settle(ms)
        if not back:
            if n==2:transient();exceptional()
            xorprod(s,d[0],y,x)
            high()
            if n==2:
                pa.on_bypass(s,u,y)
                erase(u,t,x,True)
                pa.on_bypass(s,x,y)
        else:
            if n==2:
                pa.on_bypass(s,x,u)
                ag.times_square(s,t,x,u)
            high()
            if n!=2:pa.on_bypass(s,x,u)
            erase(x,d[0],y)
            if n==2:exceptional();release()
    def shifts():
        # Here x=a1 on Xoff off, y=M and q=a[2:]. The lower H
        # input words are still in place when used in descending order.
        def project(r):
            def value(dest,pay):
                for i in range(min(n,r-2)+1):
                    (payprod if pay else xorprod)(s,d[i],e[r-i],dest)
                if r<=n+1:
                    ag.times_square(s,t,x if r==1 else q[r-2],dest,pay)
                if r==4:
                    assert n==1
                    s.apply_linear(t,ag.square_ops())
                    s.apply_linear(x,ag.square_ops())
                    ag.times_square(s,t,x,dest,pay)
                    s.apply_linear(x,ag.square_ops()[::-1])
                    s.apply_linear(t,ag.square_ops()[::-1])
            value(u,False);inject(u,r)
            ms=s.hmr(u,release=False);value(ms,True);s.settle(ms)
        top=3 if n==2 else 6-n
        for r in (range(1,top+1) if back else range(top,0,-1)):project(r)
    if not back:
        left();advance();shifts();right()
    else:
        right();shifts();advance();left()
    s.release(L)
    if not back:
        pa.on_bypass(s,y,x);pa.on_bypass(s,y,t)
        clear(s,d[0],u)
        return t
    m_to_y();a_to_x()
    return u

def execute(source,level):
    N=len(level)
    assert N==103078 and source.shape==(N,70)
    flag=(level>=7).astype(np.uint16);on=flag!=0
    z=np.ones((N,71),np.uint16);z[:,1:]=source
    words,steps=wire_layout()
    bits=int.from_bytes(np.packbits(flag,bitorder="little").tobytes(),"little")
    s=pa.g.ExactGateSim(pack(z.T)+[bits],N,36,853);original=s.v.copy()
    # Store only the prefix in each reference frame. All other wires must be identical.
    refs=[z[:,:15].copy() for i in range(8)]
    packets=np.zeros((8,N),np.uint16)
    for pos,v in j.batches6():
        take=np.flatnonzero(v['level']>=7)
        if not len(take):continue
        w=j.subset(v,take)
        e=w['S'][:14];d=j.homogeneous(len(take));q=d[:0]
        for m in range(1,8):
            d,q,e=ag.forward(d,q,e,1)
            da,qa=j.rows6(w,m);j.eq(d,da);j.eq(q,qa)
            h=e.copy()
            if len(e):
                # Square the polynomial, including the zero odd coefficients.
                q2=j.blank(len(e),len(take))
                q2[::2]=j.sq(e[:len(e)//2])
                p=j.prod(q,q2)
                if len(e)>2:h[2:]^=p[:len(e)-2]
                h=ag.solve(h,d,len(e))
                if m in (1,3,5):
                    wsite=j.site6(w,m)
                    j.eq(h[:4],wsite['H'])
            a,b,c=steps[m]
            loc=[wire[0]//12 for wire in a+b+c[:len(e)]]
            refs[m][np.ix_(pos+take,loc)]=np.vstack([d,q,h]).T
            packets[m,pos+take]=j.I[d[0]]
    def compare(i,t):
        equal(s,words[:15],refs[i].T)
        if i:equal(s,[t],packets[i:i+1])
        assert s.v[180:853]==original[180:853]
        assert s.live==853+12*(i>0) and all(s.v[w]==0 for w in s.spare)
        assert s.v[852]==bits and not s.hmr_targets
    def run(back,t):
        tariff=[]
        for m in (range(6,-1,-1) if back else range(7)):
            d,q,e=steps[m]
            old=s.t_count()
            if m==0:t=start(s,e,t,back,6)
            elif m<5:t=fused(s,d,q,e,t,back)
            elif m==5:t=row2(s,d,q,e[0],e[1],t,back,e[2:4])
            else:t=row(s,d,q,e[0],e[1],t,back)
            tariff.append(s.t_count()-old)
            compare(m if back else m+1,t)
        return t,tariff[::-1] if back else tariff
    t,forward=run(False,None)
    clear(s,steps[7][0][0],t);s.check_clean()
    fw=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    assert s.phase==0 and s.peak==889 and s.v[852]==bits
    phase=ag.phase_probe(s,853);after=s.ops.copy()
    t=make(s,steps[7][0][0])
    t,reverse=run(True,t)
    rev=s.t_count()-fw
    r=ag.measurement(s,original,phase,ops,mid,N,fw,rev,after)
    assert (fw,rev,s.peak)==(7143,7203,889)
    assert fw-sum(forward)==39 and rev-sum(reverse)==69
    physical=z.copy();physical[:,:15]=refs[7]
    r.update(active=int(on.sum()),off=int((~on).sum()),forward_rows=forward,reverse_rows=reverse,
             active_cohorts={k:int(on[sl].sum()) for k,sl in j.COHORTS.items() if k!='all'},
             input_sha=j.sha(z),output_sha=j.sha(physical),control_sha=j.sha(flag),
             forward_packet_close_T=39,return_packet_open_T=69,
             frame_tests=14*N,frame_words=71,words_bits=12,
             input_Q=853,packet_Q=12,other_workspace_Q=24,
             deferred_sign_lane_pairs=12*N)
    return r

def main():
    v=j.data6()
    r=execute(v[:,:70],v[:,70])
    # Match the I/O commitments, not the implementation, of the old closed prefix.
    archive=j.OLD5/'receipts'/'seven_rows.json'
    prior=json.loads(archive.read_text(encoding="utf-8"))["VERIFIED"]["measured"]
    for key in ("rows","active","off","active_cohorts","input_sha","output_sha","control_sha"):
        assert r[key]==prior[key],key
    old=prior["forward_T"]+prior["return_T"]
    new=r["forward_T"]+r["return_T"]
    assert old==19854 and new==14346 and r["sign_lane_pairs"]==r["rows"]*(r["HMR_forward"]+r["HMR_return"])
    baseline=4281+1485
    verified=dict(scope="Closed ordinary 0 to 7 prefix from raw S, common control c supplied. The circuit rewrites the interior of 0 to 5.",
        measured=r,archive_IO_match=True,archive_prefix_roundtrip_T=old,
        prefix_roundtrip_T=new,local_reduction_T=old-new,
        excess_over_4281_plus_1485_forward_T=r["forward_T"]-baseline,
        excess_over_4281_plus_1485_return_T=r["return_T"]-baseline)
    # Both closed implementations include the same 39 T closure and 69 T preparation.
    # Their difference also holds at the open boundary. Count that difference once.
    fixed=102798-old+new
    remaining_ports,proxy=65016,12768
    front=fixed+remaining_ports+proxy
    room=float(j.room6(290))
    assert front==175074 and front<room
    projected=dict(scope="Sensitivity only, all 14 later joins still using the inherited access proxy and common control.",
        fixed_with_edges_T=fixed,ports_T=remaining_ports,access_proxy_T=proxy,
        front_T=front,front_exclusive_290_T=room,room_to_290_T=room-front,
        conditional_B=float(j.score6(front)),full_T=None,complete_Q=None,new_score=None,
        build=False,net_saving=None)
    h=dict(track="astra_phase",scope="0 to 7 from raw S with supplied ordinary control, including inverse and closed packet.",
        verified=dict(forward_T=r["forward_T"],return_T=r["return_T"],peak_Q=r["peak_Q"],
                      rows=r["rows"],active=r["active"],sign_lane_pairs=r["sign_lane_pairs"],
                      local_reduction_T=old-new,output_sha=r["output_sha"]),
        projected=projected,
        missing=["Physical access for 14 later joins","Control generation and skipped degrees",
                 "End costs, S3 integration and global width","Official circuit and verification"],
        build=False,net_saving=None)
    for name,obj in (("receipt.json",dict(VERIFIED=verified,PROJECTED=projected)),("handoff.json",h)):
        Path(name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    print("VERIFIED",r["rows"],r["active"],r["forward_T"],r["return_T"],r["peak_Q"],r["sign_lane_pairs"],r["output_sha"],flush=True)
    print("PROJECTED",front,projected["conditional_B"],projected["room_to_290_T"],flush=True)
if __name__=="__main__":main()
