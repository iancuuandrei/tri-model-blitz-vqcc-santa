# SPDX-License-Identifier: Apache-2.0
"""All 35 rows with protected packets. The 17 long offsets between the
segments are NOT circuits. Sample each full local segment from its live port."""
from local5 import *
from xgate import consume as row
from hpair import consume as row2
from hwalk import encodeH
from chart import pack,equal
from mask3 import make,clear
from astra_pivot import check as pa
def wire_layout():
    words=[list(range(12*k,12*(k+1))) for k in range(71)]
    d,q,e=[words[0]],[],words[1:];steps={}
    for m in range(36):
        steps[m]=(d,q,e)
        d,q,e=e[:2]+q,d,e[2:]
    return words,steps
def initial(s,x,y,t,back):
    if not back:t=make(s,x)
    v=s.alloc(12);ag.times_square(s,t,y,v)
    pa.pair_move(s,t,x,y,v)
    pa.erase_y(s,t,y,v)
    if back:clear(s,x,t);return None
    return t
def ordinary(m,z,n):
    # z is in logical interleaved order. Advance one or two steps, while
    # assembling the materialized input/output *only for this local test*.
    count=1 if m==0 else 2
    before=z.copy();after=z.copy();tag=np.zeros(len(z),np.uint16)
    words,steps=wire_layout()
    def positions(u,h):
        d,q,e=steps[u]
        return [r[0]//12 for r in d+q+e[:h]]
    inv0=tag.copy();inv1=tag.copy()
    for pos,u in pieces(z,4096):
        ix=np.flatnonzero(n[pos:pos+u.shape[1]])
        if not len(ix):continue
        d,q,e=ag.decode(u[:,ix],m)
        good=e[0]!=0
        if not good.any():continue
        d,q,e=d[:,good],q[:,good],e[:,good]
        ix=ix[good]
        a,b,v=ag.forward(d,q,e,1)
        if count==2:
            good=v[0]!=0
            if not good.any():continue
            ix=ix[good];d,q,e=d[:,good],q[:,good],e[:,good]
            a,b,v=ag.forward(a[:,good],b[:,good],v[:,good],1)
        H=encodeH(d,q,e[:2*count])
        at=pos+ix
        before[np.ix_(at,positions(m,2*count))]=np.vstack((d,q,H)).T
        after[np.ix_(at,positions(m+count,0))]=np.vstack((a,b)).T
        z[at]=ag.encode(a,b,v).T
        tag[at]=1;inv0[at]=I[d[0]];inv1[at]=I[a[0]]
    return before,after,tag,inv0,inv1
def test(m,z,enabled):
    a,b,tag,inv0,inv1=ordinary(m,z,enabled)
    N=len(tag);f=int.from_bytes(np.packbits(tag,bitorder='little').tobytes(),'little')
    words,steps=wire_layout()
    sim=pa.g.ExactGateSim(pack(a.T)+[f],N,36,853);orig=sim.v.copy()
    def trace(packet,reverse):
        if not m:
            e=steps[0][2]
            return initial(sim,e[0],e[1],packet,reverse)
        for k in ((m+1,m) if reverse else (m,m+1)):
            d,q,e=steps[k]
            if k==m:packet=row2(sim,d,q,e[0],e[1],packet,reverse,e[2:4])
            else:packet=row(sim,d,q,e[0],e[1],packet,reverse)
        return packet
    u=None if not m else make(sim,steps[m][0][0])
    if m:equal(sim,[u],inv0[None,:])
    setup=sim.t_count()
    t=trace(u,False)
    equal(sim,words,b.T);assert sim.v[852]==f
    equal(sim,[t],inv1[None,:])
    if m==33:clear(sim,steps[35][0][0],t)
    fw=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    if m==33:t=make(sim,steps[35][0][0])
    u=trace(t,True)
    if m:equal(sim,[u],inv0[None,:])
    charge=sim.t_count()
    if m:clear(sim,steps[m][0][0],u)
    undo=sim.t_count()-charge
    r=ag.measurement(sim,orig,phase,ops,mid,N,fw,sim.t_count()-fw,after)
    assert (setup,undo)==((69,39) if m else (0,0))
    inside=fw-setup;out=charge-fw
    base=(42*(2*m+3)+576+363) if m else 0
    assert (inside,out)==((base+39*(m==33),base+69*(m==33)) if m else (135,105)),(inside,out,m)
    r.update(forward_inside_T=inside,reverse_inside_T=out,setup=setup,erase=undo,
       active=pop(tag>0),inactive=pop(tag==0),input_sha=sha(a),output_sha=sha(b),c_sha=sha(tag),
       cohorts={k:pop(tag[sl]>0) for k,sl in COHORTS.items() if k!='all'})
    print('VERIFIED',m,r['active'],inside,out,r['peak_Q'],r['sign_lane_pairs'],flush=True)
    return r,tag
def main():
    fast='--fast' in sys.argv
    src=source()
    s=np.vstack((src[99000:99300],src[101900:102400])) if fast else np.vstack((src,extras()))
    z=np.ones((len(s),71),np.uint16);z[:,1:]=s
    tag=np.ones(len(s),np.uint16);tab={}
    for m in (0,*range(1,35,2)):
        tab[m],tag=test(m,z,tag)
        if fast and m==3:return
    fw,bw=[sum(x[k] for x in tab.values()) for k in ('forward_inside_T','reverse_inside_T')]
    all_signs=sum(x['sign_lane_pairs'] for x in tab.values())
    assert fw+bw==85110
    print('VERIFIED',fw,bw,all_signs,flush=True)
    done5('rows35',dict(segments=tab,rows=len(s),total_signs=all_signs,core_forward_T=fw,core_return_T=bw,
         scope='Individual 35 rows in 18 segments. Longer offsets supplied from classical recurrence. Distinct flags supplied. Nominal path only, by local segment.'),
        dict(rows_and_edges_T=fw+bw+6084,closed_extra_T=17*108,full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
