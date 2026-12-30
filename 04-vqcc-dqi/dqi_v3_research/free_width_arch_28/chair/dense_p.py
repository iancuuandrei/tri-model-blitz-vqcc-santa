# SPDX-License-Identifier: Apache-2.0
"""R25 chair/opposite.py adapted to the padded locator and both M-scaled numerators.
No upstream simulation namespace is changed. Each measured phase is checked
against the original error vectors, not against converter outputs."""
from squarefree import *
from opposite import no_scratch,to_plane,M,axpy
def scan_short(s,d,k,oracle,roots,lanes_count,gains):
    cells,count,n,src=oracle
    assert n==s.n and roots==count.sum()
    mod,order_pts,ops,lin,emits,closes,checks=geometry(lanes_count)
    seed=0xEC02115
    rng=np.random.default_rng(seed)
    size=(n+7)//8;basis=hashlib.sha256();phase_ref=np.zeros(n,dtype=np.uint8)
    start=s.t_count();mid=s.next_mid;hits=0
    def bits(p):return np.unpackbits(np.frombuffer(p.to_bytes(size,'little'),dtype=np.uint8),bitorder='little',count=n)
    acc=s.alloc(lanes_count)
    assert s.live==852+lanes_count
    for at,x in enumerate(order_pts):
        def evaluate(row):
            a=x
            for i in range(1,len(row)):
                axpy(s,row[i],row[0],a);a=M.mul(a,x)
        evaluate(d);w=d[0]
        s.apply_linear(w,ops)
        def correct(j):
            for bit in mod.bits(lin):s.cx(w[bit],acc[j])
        for j in mod.bits(emits[at]):correct(j)
        slot=closes[at]
        if slot>=0:correct(slot)
        for b in w:s.x(b)
        stack=[];products=[]
        for i in range(5):
            u,v=w[2*i:2*i+2];last=(i==4 and slot>=0)
            if last:
                a=acc[slot]
                for z in products:s.cx(z,a)
                assert s.v[a]==s.v[u]&s.v[v]
            else:
                a=s.alloc(1);s.ccx(u,v,a)
            products.append(a);stack.append((u,v,a,last))
        for j in mod.bits(emits[at]):
            for a in products:s.cx(a,acc[j])
        q=products[0]
        for b in products[1:]+w[10:]:
            a=s.alloc(1);s.ccx(q,b,a);stack.append((q,b,a,False));q=a
        point=int(I[x])
        gain=int(gains[x]);assert gain
        evaluate(k);s.apply_linear(k[0],linear_ops(gain))
        data=cells[point,:count[point]];lanes=data>>12
        z=np.zeros(n,dtype=np.uint8);z[lanes]=1
        assert s.v[q]==to_plane(z),(x,'selector')
        hits+=len(data)
        for b,u in enumerate(k[0]):
            public=rng.bytes(size);basis.update(public)
            mask=int.from_bytes(public,'little')&s.one
            z[lanes]=(data>>b)&1
            assert s.v[q]&s.v[u]==to_plane(z),(x,b,'payload')
            phase_ref[lanes]^=z[lanes]&bits(mask)[lanes]
            s.cz(q,u,mask)
        s.apply_linear(k[0],linear_ops(int(I[gain])));evaluate(k)
        for u,v,w0,held in reversed(stack):
            ms=s.hmr(w0,release=not held);s.pay_cz(ms[0],u,v);s.settle(ms)
        for b in w:s.x(b)
        s.apply_linear(w,ops[::-1]);evaluate(d)
        assert s.live==852+lanes_count
    s.release(acc)
    goal=to_plane(phase_ref)
    assert s.phase==goal and 0<goal.bit_count()<n
    assert s.t_count()-start==11*4025-len(checks)
    assert s.next_mid-mid==11*4025
    no_scratch(s)
    return goal,dict(nonzero_points=4025,mask_family='70 public polynomial coefficients and 4025 independent residual masks',
        mask_seed=seed,mask_sha=basis.hexdigest(),support_sha=src,root_incidents=hits,total_incidences=roots,
        phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(goal.to_bytes(size,'little')).hexdigest(),
        phase_bits=goal,scan_T=s.t_count()-start,scan_masks=s.next_mid-mid,
        selector_lane_pairs=4025*n,payload_basis_lane_pairs=4025*12*n,
        omitted=70,accumulators=lanes_count,closures=len(checks),failed_selectors=0,failed_payload_coefficients=0)



def run_probe(k,oracle,mode,cap=876):
    n=len(k);s=g.ExactGateSim(pack(k.T),n,cap-852,852)
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    phase,stats=scan_short(s,w[:36],w[36:],oracle,int(oracle[1].sum()),cap-863,factors()[mode])
    s.check_clean()
    assert s.v==before and not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes==s.next_mid*n and s.peak==cap
    assert stats.pop('phase_bits')==s.phase==phase
    stats.update(sign_lane_pairs=s.hmr_checked_lanes,peak_Q=s.peak,ops=dict(s.ops),rows=n,
                 input_sha=sha(k),return_sha=sha(k),failed_signs=0,dirty=0)
    print('VERIFIED scan',mode,n,s.peak,s.t_count(),s.hmr_checked_lanes,stats['phase_sha'],flush=True)
    return phase,stats
def run(mode):
    q='--fast' in sys.argv
    geometry(13)
    x,raw,oracle,support=witness(q)
    before,opening=dense_opening(oracle,raw)
    t=make_A(x,raw) if mode else x
    tag=('P','A')[mode]
    del raw,x
    u,dist=padded(t,A.build_padding_family())
    dest=sha(t);del t
    k,errors,reasons=convert(u)
    assert not errors,errors[:6] # do not drop any failing lanes
    del u;gc.collect()
    phase,stats=run_probe(k,oracle,mode)
    joint=phase^before
    opening.update(combined_phase_sha=hashlib.sha256(joint.to_bytes((len(k)+7)//8,'little')).hexdigest(),
                   combined_phase_ones=joint.bit_count())
    if not q:
        prev=load(LAB/'free_width_arch_27'/'receipts'/'combined_scan.json')['VERIFIED']
        assert opening==prev['opening']
        for field in ('mask_sha','phase_sha','support_sha','selector_lane_pairs','root_incidents','total_incidences'):
            assert stats[field]==prev['physical'][field],field
        pair=load(ROOT/'receipts'/'transfer.json')['VERIFIED']['variants'][tag]
        assert stats['input_sha']==pair['output_sha'] and dest==pair['input_sha']
    finish('dense_'+tag.lower(),dict(physical=stats,opening=opening,numerator=tag,source_sha=dest),
           scope='Reversed Chien scan from the supplied padded locator and S3 word outputs. No S3 gate credit.')
if __name__=='__main__':run(0)
