# SPDX-License-Identifier: Apache-2.0
"""A complete three-degree prefix directly on the 70 moments.
All four words in the first join are produced by gates from the live input."""
from local5 import *
from rows35 import wire_layout,ordinary,make,clear,pa,pack,equal,row,row2
def start(s,e,t,back,width=2):
    # At m=0, D=1, q is empty. H=S, z² H' = H+f H².
    x,y=e[:2]
    if not back:t=make(s,x)
    v=s.alloc(12);ag.times_square(s,t,y,v)
    if back:pa.pair_move(s,t,x,y,v)
    for j in (range(1,width+1) if back else range(width,0,-1)):
        ag.times_square(s,e[j],t,e[2*j])
        ag.times_square(s,e[j],v,e[2*j+1])
    if not back:pa.pair_move(s,t,x,y,v)
    pa.erase_y(s,t,y,v)
    if back:clear(s,x,t);return None
    return t
def main():
    fast='--fast' in sys.argv
    src=source()
    v=np.vstack((src[99000:99300],src[101900:102400])) if fast else np.vstack((src,extras()))
    z=np.ones((len(v),71),np.uint16);z[:,1:]=v
    source_z=z.copy()
    ref0,step0,f0,_,_=ordinary(0,z,np.ones(len(v),np.uint16))
    eq(source_z,ref0)
    ref1,step3,flag,_,ref_t=ordinary(1,z,f0)
    hit=flag>0
    # The independent reference uses an external transform only to
    # check the intermediate state. No reference-pair input on the sim.
    words,steps=wire_layout()
    data=pack(source_z.T)+[int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')]
    sim=pa.g.ExactGateSim(data,len(flag),36,853);orig=sim.v.copy()
    def compare(ref):
        physical=source_z.copy()
        for r in range(7):
            physical[hit,r]=ref[hit,r]
        equal(sim,words,physical.T)
        assert sim.v[852]==orig[852]
        return sha(physical)
    t=start(sim,steps[0][2],None,False)
    mid_sha=compare(ref1)
    first=sim.t_count()
    def run(t,back):
        for m in ((2,1) if back else (1,2)):
            d,q,e=steps[m]
            if m==1:t=row2(sim,d,q,e[0],e[1],t,back,e[2:4])
            else:t=row(sim,d,q,e[0],e[1],t,back)
        return t
    t=run(t,False)
    final_sha=compare(step3);equal(sim,[t],ref_t[None,:])
    # Include the final inverse release and its preparation, both billed.
    clear(sim,steps[3][0][0],t);sim.check_clean()
    fw=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    t=make(sim,steps[3][0][0])
    t=run(t,True);assert compare(ref1)==mid_sha
    start(sim,steps[0][2],t,True)
    ret=sim.t_count()-fw
    r=ag.measurement(sim,orig,phase,ops,mid,len(flag),fw,ret,after)
    assert first==303 and fw==ret==1491 and r['peak_Q']==889
    print('VERIFIED',len(v),pop(hit),fw,ret,r['sign_lane_pairs'],flush=True)
    if fast:return
    r.update(active=pop(hit),off=pop(~hit),control_sha=sha(flag),input_sha=sha(source_z),intermediate_sha=mid_sha,output_sha=final_sha,
       active_cohorts={k:pop(hit[s]) for k,s in COHORTS.items() if k!='all'})
    done5('prefix',dict(measured=r,join_T_per_direction=168,erasure_and_prep_T=108,
              scope='Common first-three-unit control supplied. Starts at raw moments. All steps including the join and inverse executed physically.'),
          dict(full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
