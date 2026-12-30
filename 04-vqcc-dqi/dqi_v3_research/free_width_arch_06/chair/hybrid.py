# SPDX-License-Identifier: Apache-2.0
"""A movable E/H boundary. No reference data, index oracle or prior history in the circuit.
The masked interpolation and harness are adapted from the Apache-2.0
free_width_arch_04/astra_pivot and free_width_arch_05/chair/seven_rows.
"""
from local6 import *
from rows35 import wire_layout,ordinary,make,clear,pa,pack,equal,row,row2
from pivot import xorprod,payprod,add
from chart import hold,vdm,powrow,axpy
from unit import mask,scale,schedule
from seven_rows import extension
C=852
def couple(s,coeff,tied,src,dst):
    # For absent strict diagonals, omit the corresponding source.
    # Only the numerator uses D+c(A+D). Inactive division cancels this D.
    n=len(src)+len(dst)-1
    for p,r in enumerate(vdm(n)):
        def fetch(row):
            a=r[:len(row)]
            return hold(s,row,a) if any(a) else (None,lambda:None)
        A,ca=fetch(coeff)
        D,cd=fetch(tied if tied is not None else [])
        if A is None and D is None:continue
        X,cx=hold(s,src,powrow(p,len(src))[::-1])
        def fan():
            for reg,v in zip(dst[1:],powrow(p,len(dst))[1:]):axpy(s,dst[0],reg,v)
        fan()
        if tied is None:
            xorprod(s,A,X,dst[0])
        else:
            if D and A:add(s,D,A)
            k,finish=mask(s,C,A or D)
            if D:add(s,D,k)
            xorprod(s,k,X,dst[0])
            if D:add(s,D,k)
            finish()
            if D and A:add(s,D,A)
        fan();cx();cd();ca()

def tri(s,coeff,tied,diag,ri,tail,times):
    if len(tail)==1:
        scale(s,diag,ri,tail[0],not times)
        return
    # Sparse bands may be cheaper as small direct crosses.
    _,k=schedule(len(tail))
    if len(coeff)==1:k=1
    first,second=tail[:k],tail[k:]
    def call(vec):tri(s,coeff,tied,diag,ri,vec,times)
    call(second if times else first)
    b=max(len(coeff),len(tied or []))
    couple(s,coeff,tied,first[-b:],second[:b])
    call(first if times else second)

def inject(s,e,h,L,M):
    # For r remaining E pairs the tail starts at H[2r]. The
    # multipliers are already masked when these products run.
    r=len(e)//2
    assert len(e)==2*r and len(h)%2==0 and len(h)//2<=r
    for j in range(len(h)//2):
        ag.times_square(s,e[r+j],L,h[2*j])
        ag.times_square(s,e[r+j],M,h[2*j+1])

def first(s,d,e,h,t,back):
    # d0=1 even on the bypass. There is one extra word during the band solve.
    a,b=e[:2]
    if not back:t=make(s,a)
    v=s.alloc(12);ag.times_square(s,t,b,v)
    def pivot():
        if back:s.swap(a,t);s.swap(b,v)
        inject(s,e,h,t,v)
        if not back:s.swap(a,t);s.swap(b,v)
    if not back:pivot()
    else:pa.on_bypass(s,b,v);pa.on_bypass(s,a,t)
    s.x(d[0][0]);pa.on_bypass(s,t,d[0]);pa.flip0(s,a,t)
    for j in (range(2,len(e)) if back else range(len(e)-1,1,-1)):
        if not back:scale(s,a,t,e[j],False)
        xorprod(s,b,e[j-1] if j>2 else v,e[j])
        if back:scale(s,a,t,e[j],True)
    pa.flip0(s,a,t);pa.on_bypass(s,t,d[0]);s.x(d[0][0])
    if back:pivot()
    else:pa.on_bypass(s,b,v);pa.on_bypass(s,a,t)
    pa.erase_y(s,t,b,v)
    if back:clear(s,a,t);return None
    return t

def mixed(s,d,q,e,h,held,back):
    """Use exactly one interpolation of A_{m+1} while all E sources live."""
    a,b=e[:2];A=[a,b]+q;tail=e[2:]
    def pivot(t):
        v=s.alloc(12);ag.times_square(s,t,b,v)
        pa.pair_move(s,t,a,b,v);pa.erase_y(s,t,b,v)
    def high(t,u):
        L=s.alloc(12)
        xorprod(s,u,a,L);add(s,a,t)
        ms=s.hmr(a,release=False)
        payprod(s,d[0],L,ms)
        if not back:
            s.x(C)
            for bit,sign in zip(t,ms):s.pay_cz(sign,C,bit)
            s.x(C)
        s.settle(ms)
        xorprod(s,L,d[1],b)
        M=a;xorprod(s,u,b,M)
        inject(s,e,h,L,M)
        count=len(q);mat=vdm(count+1)
        for point in range(1,count+1):
            assert mat[point][0]==0
            axpy(s,M,L,point)
            y,close=hold(s,d[1:],powrow(point,count))
            ag.spread(s,L,y,q,mat[point][1:])
            close();axpy(s,M,L,point)
        ms=s.hmr(M,release=False);payprod(s,u,b,ms);s.settle(ms)
        ag.spread(s,L,d[1],[b]+q,mat[0])
        xorprod(s,d[0],L,a);ag.erase_product(s,u,a,L)
        add(s,a,t);pa.on_bypass(s,a if back else u,t)
    def carry(t):
        v=s.alloc(12);ag.times_square(s,t,b,v)
        couple(s,A[1:],None,[t,v],tail[:len(A)-1])
        pa.erase_y(s,t,b,v)
    def numerator(t,u):
        if back:pa.on_bypass(s,a,u)
        pa.flip0(s,a,t)
        tri(s,A[1:],d[1:],a,t,tail,not back)
        pa.flip0(s,a,t)
        if back:pa.on_bypass(s,u,t)
        else:pa.on_bypass(s,a,u)
    def denominator(t,u):
        pa.on_bypass(s,d[0],t);pa.flip0(s,d[0],u)
        tri(s,d[1:],None,d[0],u,tail,back)
        pa.flip0(s,d[0],u);pa.on_bypass(s,d[0],t)
    if back:
        t=held;u=make(s,d[0])
        denominator(t,u);carry(t);numerator(t,u);high(t,u)
        pivot(t);clear(s,a,t)
        return u
    u=held;t=make(s,a)
    pivot(t);high(t,u);numerator(t,u);carry(t);denominator(t,u)
    clear(s,d[0],u)
    return t

def change(s,d,q,e,u,back):
    # H=(E+z² q E²)/d. Inactive strict coefficients must be zero here.
    def lower():
        for j in (range(len(e)) if back else range(len(e)-1,-1,-1)):
            for k,y in enumerate(q[:j-1] if j>=2 else []):
                if (j-k)%2:continue
                w,done=mask(s,C,y)
                ag.times_square(s,e[(j-k-2)//2],w,e[j])
                done()
    if not back:lower()
    v,done=mask(s,C,d[0]);pa.flip0(s,v,u)
    tri(s,d[1:],[],v,u,e,back)
    pa.flip0(s,v,u);done()
    if back:lower()
def test(v,k=5,switch=4):
    assert 1<=switch<=5 and switch<k<=6 and k-switch+1>=7-k
    N=len(v)
    z=np.ones((N,71),np.uint16);z[:,1:]=v
    source_z=z.copy()
    _,_,f0,_,_=ordinary(0,z,np.ones(N,np.uint16))
    _,_,f1,_,_=ordinary(1,z,f0)
    _,_,f3,_,_=ordinary(3,z,f1)
    ref5,ref7,flag,_,ref_t=ordinary(5,z,f3)
    hit=flag>0;words,steps=wire_layout()
    data=pack(source_z.T)+[int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')]
    sim=pa.g.ExactGateSim(data,N,36,853);orig=sim.v.copy()
    def compare(ref):
        physical=source_z.copy()
        physical[hit,:15]=ref[hit,:15]
        equal(sim,words,physical.T)
        assert sim.v[852]==orig[852]
        return sha(physical)

    def run(t,back):
        stamps={}
        for m in (range(6,-1,-1) if back else range(7)):
            if switch<5 and back and m==4:compare(ref5)
            d,q,e=steps[m];f=sim.t_count()
            z=2*(k-m)
            if not m:t=first(sim,d,e[:z],e[z:14],t,back)
            elif m<switch:
                t=mixed(sim,d,q,e[:z],e[z:14-2*m],t,back)
            else:
                def boundary(t):
                    old=sim.t_count();change(sim,d,q,e[:z],t,back)
                    stamps['change']=sim.t_count()-old
                if m==switch and not back:boundary(t)
                if m==6:t=row(sim,d,q,e[0],e[1],t,back)
                else:
                    extra=(lambda s,d,q,u,h:extension(s,d,q,u,h,e,back)) if m<5 else None
                    t=row2(sim,d,q,e[0],e[1],t,back,e[2:4],extra)
                if m==switch and back:boundary(t)
            if switch<5 and not back and m==4:compare(ref5)
            stamps[str(m)]=sim.t_count()-f-(stamps['change'] if m==switch else 0)
        return t,stamps
    t,forward=run(None,False)
    final_sha=compare(ref7);equal(sim,[t],ref_t[None,:])
    clear(sim,steps[7][0][0],t);sim.check_clean()
    fw=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    t=make(sim,steps[7][0][0])
    _,back=run(t,True);ret=sim.t_count()-fw
    r=ag.measurement(sim,orig,phase,ops,mid,N,fw,ret,after)
    print('VERIFIED',N,pop(hit),forward,back,fw,ret,sim.peak,r['sign_lane_pairs'],flush=True)
    assert ret-fw==12*(switch-1) and sim.peak==889
    r.update(active=pop(hit),off=pop(~hit),control_sha=sha(flag),input_sha=sha(source_z),output_sha=final_sha,
       forward_rows=forward,reverse_rows=back,active_cohorts={k:pop(hit[s]) for k,s in COHORTS.items() if k!='all'})
    return r

def main():
    src=source()
    fast='--fast' in sys.argv
    v=np.vstack((src[99000:99300],src[101900:102400])) if fast else np.vstack((src,extras()))
    if fast:
        test(v)
        return
    r=test(v)
    old=rec5('seven_rows')['VERIFIED']['measured']
    for key in ('control_sha','input_sha','output_sha','active','off','peak_Q'):
        assert r[key]==old[key]
    diff=old['forward_T']+old['return_T']-r['forward_T']-r['return_T']
    done6('hybrid',dict(measured=r,reference_both_T=19854,local_change_both_T=-diff,
             third_join_extra_T=[r[k]-4281-1485 for k in ('forward_T','return_T')],
             scope='0 to 7, input S, common externally supplied unit-enable bit. All 71 words tested.'),
          dict(full_T=None,net_saving=None,build=False,proxy_front_T=180582-diff,proxy_B=score6(180582-diff)))
if __name__=='__main__':main()
