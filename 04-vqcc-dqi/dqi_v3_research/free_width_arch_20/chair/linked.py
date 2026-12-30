# SPDX-License-Identifier: Apache-2.0
"""Single simulation through the phase with four extra LIVE qubits.
Adapted from R10/full_path, R11/joint_short and R13/twisted. Check the
four bits before and after each scan against the independent locator.
"""
from adjoint import *
from full_path import triangle,sqrt_words,make,clear,xorprod,inlet,order,no_scratch
from chart import ops as linear_ops
from pivot import bitpack
def compare(a,b):
    for k in ('rows','input_sha','output_sha','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs','phase_negative','phase_sha','scan_T','scan_ops','root_incidents'):
        assert a[k]==b[k],k
    for k,t in a['parts'].items():
        if k not in ('common','undo_common'):assert t==b['parts'][k]

def midcheck(s):
    assert s.live==856 and all(not s.v[i] for i in s.spare)
    assert len(set(s.surviving_stop))==4 and not s.spare.intersection(s.surviving_stop)
    assert [s.v[i] for i in s.surviving_stop]==s.expected_stop

def physical_outlet(s,w,back):
    d=w[:36];payload=w[36:]
    if back:sqrt_words(s,w)
    diag=d[35]
    u=make(s,diag,False)
    def last():
        for x,y in zip(d[2::2],payload[1:34:2]):xorprod(s,x,y,payload[-1])
    if not back:last()
    triangle(s,d[::-1][1:],payload[:34],1,back,(diag,u))
    if back:last()
    clear(s,diag,u,False)
    if not back:sqrt_words(s,w,True)
    midcheck(s)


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
        x=int(powers[t]);weight=M.mul(x,factor(x));assert weight
        def evaluate(row):
            for i in range(1,len(row)):axpy(s,row[i],row[0],int(powers[t*i%4095]))
        evaluate(d)
        for u in d[0]:s.x(u)
        q=d[0][0];stack=[]
        for u in d[0][1:]:
            a=s.alloc(1);s.ccx(q,u,a);stack.append((q,u,a));q=a
        evaluate(k)
        s.apply_linear(k[0],linear_ops(int(I[weight])))
        # At a locator root K_twisted(x)=q(x)^35*x*e(x). At other points the emitted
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
    with_scan=True;cap=889;source=combined;sink=back;solver=packed;scanner=scan856
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,cap-840,840)
    before=s.v.copy();parts={}
    def charge(key,op,*args):
        t=s.t_count();result=op(s,*args)
        parts[key]=s.t_count()-t
        return result
    begin=s.t_count()
    d,stash,rotation=source(s,regs)
    no_scratch(s)
    parts['synthesis']=s.t_count()-begin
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
    begin=s.t_count()
    sink(s,regs,stash)
    parts['undo_synthesis']=s.t_count()-begin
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
    check7()
    q='--fast' in sys.argv
    weighted='--weighted' in sys.argv
    if weighted:
        data,x=assemble(q);want=np.hstack((data[:,70:106],data[:,141:176]))
        oracle=reference(q);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+544
        x,want=x[-n:],want[-n:]
        tag='weighted';base='narrow_weighted'
    else:
        data,oracle,cases,x0,y0=construct(q)
        x,want=data[:,:70],data[:,70:]
        n=len(x);roots=int(oracle[1].sum())
        tag='linked';base='joint_narrow'
    print('PORT',tag,n,roots,flush=True)
    ans=connected(x,want,oracle,roots)
    assert ans['rows']==n and ans['peak_Q']==889
    if q:return
    control=read(R15/'receipts'/(base+'.json'))['VERIFIED']['physical']
    compare(ans,control)
    prev=read(R18/'receipts'/(tag+'.json'))['VERIFIED']['physical']
    compare(ans,prev)
    assert ans['parts']['common']==78342 and ans['parts']['undo_common']==79638
    assert ans['total_T']==137415+78342+79638
    assert prev['total_T']-ans['total_T']==14396
    print('VERIFIED matching reduction in full segment',14396,flush=True)
    assert ans['pending_at_entry']==2688 and ans['failed_payload_coefficients']==ans['failed_selectors']==0
    assert ans['failed_values']==ans['failed_phases']==ans['unclean_scratch']==0
    finish20(tag,dict(physical=ans,retained_stop_bits=4,
        scope='Initial four raw jet coefficients and 31 supplied later digits. The 4-bit stop lives across the whole readout.'))
if __name__=='__main__':main()
