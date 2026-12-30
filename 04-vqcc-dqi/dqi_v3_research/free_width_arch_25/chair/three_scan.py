# SPDX-License-Identifier: Apache-2.0
"""Full phase including all secondary cases and the five new triple gaps.
The reference for an auxiliary case is accepted only when all 70 input moments
match. Nothing reaches the circuit as a control from the reference oracle.
"""
from triple import *
from orientation import invert_support,inv,j
from direct import seq as moments
def dense_opening(oracle,raw):
    cells,count,n,src=oracle
    seed=0xE23011
    coeff=np.random.default_rng(seed).integers(0,4096,(70,n),dtype=np.uint16)
    assert len(raw)==n
    s=g.ExactGateSim(pack(raw.T),n,0,840)
    # Lambda is the low bit, a nonzero binary functional on GF(4096).
    for j,c in enumerate(coeff):
        for k in range(12):s.z_ext(12*j+k,to_plane(mul(c,1<<k)&1))
    direct=np.zeros(n,np.int32)
    for x in range(1,4096):
        w=cells[x,:count[x]];idx=w>>12;amp=(w&4095).astype(np.int32)
        v=np.zeros(len(idx),np.int32)
        for c in coeff[::-1]:v=mul(x,v^c[idx])
        direct[idx]^=mul(amp,v)
    assert s.phase==to_plane(direct&1) and 0<s.phase.bit_count()<n
    s.check_clean()
    assert s.t_count()==s.next_mid==0 and s.v==pack(raw.T)
    return s.phase,dict(seed=seed,coefficient_sha=hashlib.sha256(coeff.tobytes()).hexdigest(),
        T=0,live_Q=840,ops=dict(s.ops),phase_ones=s.phase.bit_count(),failed=0)


def all_path(t,want,raw,roots,cap=882,solver=triple):
    with_scan=raw is not None
    scanner=scan_short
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
    charge('common',solver,d,False)
    no_scratch(s)
    charge('outlet',outlet,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T)
    scan_pending=(s.hmr_targets.copy(),s.hmr_paid.copy())
    for i,part in enumerate(total_pending):
        assert all(scan_pending[i][k]==v for k,v in part.items())
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if with_scan:phase,extra=scanner(s,midwire[:36],midwire[36:],raw,roots,cap-863)
    else:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0,closures=0)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==scan_pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',outlet,p,True)
    charge('undo_common',solver,d,True)
    assert not hasattr(s,'surviving_stop')
    no_scratch(s)
    charge('undo_inlet',inlet,d,True)
    assert (s.hmr_targets,s.hmr_paid)==total_pending
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
             HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(scan_pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
             forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
             failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra['closures'],flush=True)
    return rec








def extra_raw():
    cols=[]
    for name,item in P.raw_sources(True):
        if name!='weighted':cols.append(item[:,:70])
    for event in read25('further')['examples']:
        x=np.array(event['roots'],np.int32)[:,None]
        e=np.arange(1,len(x)+1,dtype=np.int32)[:,None]
        cols.append(moments(x,e).T)
    return np.vstack(cols).astype(np.int32)
def extend(oracle,d,extra):
    cells,count,n,src=oracle
    assert len(extra)==1337
    # The support is deduced from the output only for the secondary test oracle.
    # Reconstruct the corresponding measure independently from the raw series,
    # then compare all 70 moments. Uniqueness follows from Vandermonde.
    original=invert_support(d)
    f=j.series(original[::-1],extra.T,70)
    assert not f[35:].any()
    p=f[:35][::-1]
    derivative=original[1:].copy()
    derivative[1::2]=0
    check=zeros(70,len(extra));size=zeros(len(extra))
    more=np.empty((4096,cells.shape[1]+len(extra)),dtype=np.uint32)
    more[:,:cells.shape[1]]=cells
    h=hashlib.sha256()
    for x in range(1,4096):
        v=zeros(len(extra))
        for a in original[::-1]:v=mul(x,v)^a
        idx=np.flatnonzero(v==0);size[idx]+=1
        if len(idx):
            q=evaluate(derivative[:,idx],np.full(len(idx),x,np.int32))
            assert q.all()
            e=mul(evaluate(p[:,idx],np.full(len(idx),x,np.int32)),inv[mul(q,x)])
            assert e.all()
            more[x,count[x]:count[x]+len(idx)]=((idx+n)<<12)|e
            count[x]+=len(idx)
            for i in range(70):
                e=mul(x,e);check[i,idx]^=e
        h.update(int(count[x]).to_bytes(4,'little'));h.update(more[x,:count[x]].tobytes())
    eq(size,35-j.first(d));eq(check,extra.T)
    print('VERIFIED all extra moments',len(extra),int(size.sum()),flush=True)
    return (more,count,n+len(extra),h.hexdigest()),src
def fixture_set(q):
    [(name,a,b,_),(_,x,y,_)]=list(inputs(q))
    assert name=='other'
    src,dst=examples()
    xtra=np.vstack((a,src));ytra=np.vstack((b,dst))
    extra=extra_raw()
    orig,st=extend(reference(q),xtra[:,:36].T.astype(np.int32),extra)
    raw=j.data6()[j.COHORTS['weighted']][:,:70]
    if q:raw=raw[::79]
    assert len(raw)==len(x)
    return np.vstack((x,xtra)),np.vstack((y,ytra)),np.vstack((raw,extra)).astype(np.uint16),orig,st
def run(solver=triple,cap=882,name='three_scan'):
    q='--fast' in sys.argv
    geometry(cap-863)
    x,y,raw,oracle,support=fixture_set(q)
    if not q:
        prev=read25('opposite')['weighted']
        assert sha(x[:102400])==prev['input_sha'] and sha(y[:102400])==prev['output_sha'] and support==prev['support_sha']
    before,opening=dense_opening(oracle,raw)
    r=all_path(x,y,oracle,int(oracle[1].sum()),cap,solver)
    phase=before^r.pop('phase_bits')
    assert phase and phase.bit_count()<len(x)
    opening.update(combined_phase_sha=hashlib.sha256(phase.to_bytes((len(x)+7)//8,'little')).hexdigest(),
                  combined_phase_ones=phase.bit_count())
    assert r['peak_Q']==cap
    assert r['total_T']==r['forward_T']+r['return_T']+r['scan_T']
    finish(name,dict(physical=r,opening=opening,weighted_support=support,raw_sha=sha(raw),extra_rows=1337,
                 weighted=len(x)-1337,extra_series_checks=70*1337,independent_triples=5),
           scope='Reversed orientation. Physical DP through phase and back. Raw opening priced separately. Jumps >3 and raw-to-DP gate schedule are outside scope.')
if __name__=='__main__':run()
