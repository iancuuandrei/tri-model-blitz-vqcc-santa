# SPDX-License-Identifier: Apache-2.0
"""Seven complete regular steps, three four-word joins. Live data only."""
from local5 import *
from rows35 import wire_layout,ordinary,make,clear,pa,pack,equal,row,row2
from prefix import start
from pivot import xorprod,payprod
def extension(s,d,q,u,h,e,reverse):
    # For 2 <= i <= 6-m, W_i = E_i/d0 - (d_i/d0)H0.
    # Operate on upper sources before touching their inputs.
    m=len(q);x,y=e[:2];assert 1<=m<=4
    def linear(batch,back):
        # The only within-batch dependencies are at lag one.
        for j in (range(m,0,-1) if back else range(1,m+1)):
            dest=[i for i in batch if i>j]
            if not dest:continue
            w=s.alloc(12);xorprod(s,u,d[j],w)
            for i in (dest if back else dest[::-1]):xorprod(s,w,e[i-j],e[i])
            ag.erase_product(s,u,d[j],w)
    def sq0(i):
        if i-2>=m:return
        if m==1:ag.times_square(s,x,d[0],e[i])
        else:
            w=s.alloc(12);xorprod(s,d[0],q[i-2],w)
            ag.times_square(s,x,w,e[i])
            ag.erase_product(s,d[0],q[i-2],w)
    def sq1():
        # q_0 * E_1²/d0, with h temporarily serving as an occupied target.
        w=s.alloc(12);xorprod(s,d[0],y,w);xorprod(s,d[1],x,w)
        if m==1:ag.times_square(s,w,u,e[4])
        else:
            ag.times_square(s,w,h,e[4]);xorprod(s,u,q[0],h)
            ag.times_square(s,w,h,e[4]);xorprod(s,u,q[0],h)
        ms=s.hmr(w);payprod(s,d[0],y,ms);payprod(s,d[1],x,ms);s.settle(ms)
    def quadratics(batch):
        for i in batch:
            sq0(i)
            if i==4:sq1()
            if i==5:assert m==1
    def inject(j):
        r=s.alloc(12);xorprod(s,h,e[j],r)
        if j<=m:xorprod(s,u,d[j],r)
        ag.times_square(s,r,x,e[2*j]);ag.times_square(s,r,y,e[2*j+1])
        ms=s.hmr(r);payprod(s,h,e[j],ms)
        if j<=m:payprod(s,u,d[j],ms)
        s.settle(ms)
    def process(batch):
        linear(batch,False);quadratics(batch)
        for j in batch:inject(j)
        quadratics(batch);linear(batch,True)
    batches={1:[[3,4,5],[2]],2:[[3,4],[2]],3:[[2,3]],4:[[2]]}[m]
    # The caller supplies direction by the order of the dependency groups.
    for batch in (batches[::-1] if reverse else batches):process(batch)
def test(v):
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
        def begin():
            f=sim.t_count()
            a=start(sim,steps[0][2],t,back,6)
            stamps['0']=sim.t_count()-f
            return a
        if not back:t=begin()
        for m in ((6,5,4,3,2,1) if back else (1,2,3,4,5,6)):
            if back and m==4:compare(ref5)
            d,q,e=steps[m];f=sim.t_count()
            if m==6:t=row(sim,d,q,e[0],e[1],t,back)
            else:
                extra=(lambda s,d,q,u,h:extension(s,d,q,u,h,e,back)) if m<5 else None
                t=row2(sim,d,q,e[0],e[1],t,back,e[2:4],extra)
            if not back and m==4:compare(ref5)
            stamps[str(m)]=sim.t_count()-f
        if back:t=begin()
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
    assert fw==ret and sim.peak==889
    r.update(active=pop(hit),off=pop(~hit),control_sha=sha(flag),input_sha=sha(source_z),output_sha=final_sha,
       forward_rows=forward,reverse_rows=back,active_cohorts={k:pop(hit[s]) for k,s in COHORTS.items() if k!='all'})
    return r
def main():
    src=source()
    if '--fast' in sys.argv:test(np.vstack((src[99000:99300],src[101900:102400])));return
    r=test(np.vstack((src,extras())))
    done5('seven_rows',dict(measured=r,third_join_increase_T_per_direction=r['forward_T']-4281-1485,packet_close_T=108,
         scope='All operations from raw input through degree 7 on supplied common control. No external prefix access. Inactive inputs preserved.'),
         dict(full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
