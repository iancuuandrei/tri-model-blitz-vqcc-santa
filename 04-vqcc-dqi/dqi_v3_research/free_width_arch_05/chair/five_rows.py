# SPDX-License-Identifier: Apache-2.0
"""Five complete regular steps, two four-word joins. Live data only."""
from local5 import *
from rows35 import wire_layout,ordinary,make,clear,pa,pack,equal,row,row2
from prefix import start
from pivot import xorprod,payprod
def extension(s,d,q,u,h,e):
    # For i=2,3 add (x,y) (E_i/(d0 x))² to pair i.
    # q0=1 is a promise only at degree one on the active path.
    m=len(q);assert m in (1,2)
    x,y=e[:2]
    def common(back):
        w=s.alloc(12);xorprod(s,u,d[1],w)
        if m==1 and not back:xorprod(s,w,e[2],e[3])
        xorprod(s,w,y,e[2])
        if m==1 and back:xorprod(s,w,e[2],e[3])
        ag.erase_product(s,u,d[1],w)
    def quadratic():
        if m==1:ag.times_square(s,x,d[0],e[2])
        else:
            w=s.alloc(12);xorprod(s,d[0],q[0],w)
            ag.times_square(s,x,w,e[2])
            ag.erase_product(s,d[0],q[0],w)
    def inject(j):
        r=s.alloc(12);xorprod(s,h,e[j],r)
        if j==2 and m==2:xorprod(s,u,d[2],r)
        ag.times_square(s,r,x,e[2*j]);ag.times_square(s,r,y,e[2*j+1])
        ms=s.hmr(r);payprod(s,h,e[j],ms)
        if j==2 and m==2:payprod(s,u,d[2],ms)
        s.settle(ms)
    before=s.t_count()
    common(False);quadratic()
    inject(2)
    if m==1:inject(3)
    quadratic();common(True)
    assert s.t_count()-before==(14 if m==1 else 12)*42
def test(v):
    N=len(v)
    z=np.ones((N,71),np.uint16);z[:,1:]=v
    source_z=z.copy()
    _,_,f0,_,_=ordinary(0,z,np.ones(N,np.uint16))
    _,_,f1,_,_=ordinary(1,z,f0)
    ref3,ref5,flag,_,ref_t=ordinary(3,z,f1)
    hit=flag>0;words,steps=wire_layout()
    data=pack(source_z.T)+[int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')]
    sim=pa.g.ExactGateSim(data,N,36,853);orig=sim.v.copy()
    def compare(ref):
        physical=source_z.copy()
        physical[hit,:11]=ref[hit,:11]
        equal(sim,words,physical.T)
        assert sim.v[852]==orig[852]
        return sha(physical)
    def run(t,back):
        stamps={}
        def begin():
            f=sim.t_count()
            a=start(sim,steps[0][2],t,back,4)
            stamps['0']=sim.t_count()-f
            return a
        if not back:t=begin()
        for m in ((4,3,2,1) if back else (1,2,3,4)):
            if back and m==2:compare(ref3)
            d,q,e=steps[m];f=sim.t_count()
            if m==4:t=row(sim,d,q,e[0],e[1],t,back)
            else:
                extra=(lambda s,d,q,u,h:extension(s,d,q,u,h,e)) if m<3 else None
                t=row2(sim,d,q,e[0],e[1],t,back,e[2:4],extra)
            if not back and m==2:compare(ref3)
            stamps[str(m)]=sim.t_count()-f
        if back:t=begin()
        return t,stamps
    t,forward=run(None,False)
    final_sha=compare(ref5);equal(sim,[t],ref_t[None,:])
    clear(sim,steps[5][0][0],t);sim.check_clean()
    fw=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    t=make(sim,steps[5][0][0])
    _,back=run(t,True);ret=sim.t_count()-fw
    r=ag.measurement(sim,orig,phase,ops,mid,N,fw,ret,after)
    print('VERIFIED',N,pop(hit),forward,back,fw,ret,sim.peak,r['sign_lane_pairs'],flush=True)
    assert fw==ret==4281 and sim.peak==889
    r.update(active=pop(hit),off=pop(~hit),control_sha=sha(flag),input_sha=sha(source_z),output_sha=final_sha,
       forward_rows=forward,reverse_rows=back,active_cohorts={k:pop(hit[s]) for k,s in COHORTS.items() if k!='all'})
    return r
def main():
    src=source()
    if '--fast' in sys.argv:test(np.vstack((src[99000:99300],src[101900:102400])));return
    r=test(np.vstack((src,extras())))
    done5('five_rows',dict(measured=r,second_join_increase_T_per_direction=1473,packet_close_T=108,
         scope='All operations from raw input through degree 5 on supplied common control. No external prefix access. Inactive inputs preserved.'),
         dict(full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
