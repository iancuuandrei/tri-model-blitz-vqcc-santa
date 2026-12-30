# SPDX-License-Identifier: Apache-2.0
"""Connect R23 to the R20 scan through the true, unweighted numerator.
Only the 71-word boundary and everything down to the phase is physical.
"""
from port import ROOT24,LAB24,batch,finish24
from linked import *
def scan856(s,d,k,oracle,roots):
    cells,count,n,src=oracle
    assert n==s.n and roots==count.sum()
    seed=0xEC02115
    rng=np.random.default_rng(seed)
    size=(n+7)//8;basis=hashlib.sha256()
    phase_ref=np.zeros(n,dtype=np.uint8)
    start=s.t_count();mid=s.next_mid;hits=0
    def plane(bits):return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    def bytes_plane(p):return p.to_bytes(size,'little')
    def bits(p):return np.unpackbits(np.frombuffer(bytes_plane(p),dtype=np.uint8),bitorder='little',count=n)
    for t in range(4095):
        x=int(powers[t]);weight=x;assert weight
        def evaluate(row):
            for i in range(1,len(row)):axpy(s,row[i],row[0],int(powers[t*i%4095]))
        evaluate(d)
        for u in d[0]:s.x(u)
        q=d[0][0];stack=[]
        for u in d[0][1:]:
            a=s.alloc(1);s.ccx(q,u,a);stack.append((q,u,a));q=a
        evaluate(k)
        s.apply_linear(k[0],linear_ops(int(I[weight])))
        # At a locator root the unweighted K(x)=x*e(x). At other points the emitted
        # coefficient is zero. Compare every bit on every lane at this cut.
        data=cells[x,:count[x]]
        lanes=data>>12
        z=np.zeros(n,dtype=np.uint8);z[lanes]=1
        assert s.v[q]==plane(z),(x,'selector')
        hits+=len(data)
        for b,u in enumerate(k[0]):
            public=rng.bytes(size);basis.update(public)
            mask=int.from_bytes(public,'little')&s.one
            z[lanes]=(data>>b)&1
            assert s.v[q]&s.v[u]==plane(z),(x,b,'payload')
            phase_ref[lanes]^=z[lanes]&bits(mask)[lanes]
            s.cz(q,u,mask)
        s.apply_linear(k[0],linear_ops(weight));evaluate(k)
        for u,v,w in reversed(stack):
            m=s.hmr(w);s.pay_cz(m[0],u,v);s.settle(m)
        for u in d[0]:s.x(u)
        evaluate(d)
    goal=plane(phase_ref)
    assert hits==roots and s.phase==goal and 0<goal.bit_count()<n
    assert s.t_count()-start==s.next_mid-mid==45045
    midcheck(s)
    return goal,dict(nonzero_points=4095,mask_family='independent public bit masks, one per point, bit and lane',
                    mask_seed=seed,mask_sha=basis.hexdigest(),support_sha=src,root_incidents=hits,
                    phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(bytes_plane(goal)).hexdigest(),
                    scan_T=s.t_count()-start,scan_masks=s.next_mid-mid,
                    selector_lane_pairs=4095*n,payload_basis_lane_pairs=4095*12*n,
                    failed_selectors=0,failed_payload_coefficients=0)




def connected(t,want,raw,roots):
    with_scan=True;cap=889;solver=packed;scanner=scan856
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(t.T),n,cap-852,852)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    d=regs
    no_scratch(s)
    total_pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    p=order(d)
    charge('inlet',inlet,d,False)
    expected_stop=np.maximum(0,(first(want[:,:36].T)//2).astype(np.int32)-2)
    s.expected_stop=bitpack(expected_stop)[:4]
    charge('common',solver,d,False)
    midcheck(s)
    charge('outlet',physical_outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',physical_outlet,p,True)
    charge('undo_common',solver,d,True)
    assert not hasattr(s,'surviving_stop')
    del s.expected_stop;no_scratch(s)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra,flush=True)
    return rec



def main():
    q='--fast' in sys.argv
    (name,v,(inputs,values)),=batch(q,weighted_only=True)
    assert name=='weighted'
    oracle=reference(q)
    r=connected(inputs,values,oracle,v['incidences'])
    assert r['input_sha']==v['hashes']['DP'] and r['output_sha']==v['hashes']['DK']
    assert r['peak_Q']==889 and r['total_T']==221073
    assert r['pending_at_entry']==1632
    if q:return
    control=read(LAB24/'free_width_arch_20'/'receipts'/'weighted.json')['VERIFIED']['physical']
    for k in ('rows','mask_sha','phase_sha','phase_negative','root_incidents','selector_lane_pairs','payload_basis_lane_pairs','support_sha','scan_T'):
        assert r[k]==control[k],k
    for key,price in r['parts'].items():assert price==control['parts'][key]
    assert r['rows']==102400 and r['root_incidents']==3178965
    finish24('continuous',dict(physical=r,word_interface=v,
        scope='Numeric input preparation and return. Gate-level joint scan with each original amplitude and bitwise phase checked at all nonzero x.'),
        ['gates, width and HMR for generation and return of the unweighted polynomial pair','coherent control and complete qualification'])
if __name__=='__main__':main()
