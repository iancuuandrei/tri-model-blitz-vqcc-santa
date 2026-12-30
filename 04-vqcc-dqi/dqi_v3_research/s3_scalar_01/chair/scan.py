# SPDX-License-Identifier: Apache-2.0
"""A complete #76 S3 port with direct multiplication of the scan masks by
1/(x U(x)), 69 omitted points and 4026 probes. This is a gate-level test,
not the archive's FFT, random relabeling, or a charged competition score.
"""
from scalar import *
import dense_scan as ref
tr=lib('trace32',LAB/'source76/trace_plan.py','3ea7125a9397ba31d8af2aca180c7b828547ed3aab8bfebbd182a2eb16aa6e01')
assert digest(LAB/'source76/best_v6_perm.json')=='d8564cac0b60a4eb63c257741cafe5091741e966dc61ca1482ff05206a1db1a0'
def bits(a):
    while a:
        v=a&-a;yield v.bit_length()-1;a^=v
def to_plane(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def certificate():
    tables=P.build_76_tables()
    u=tables['U_eval']
    x=np.arange(4096,dtype=F.Z)
    gain=iv[mul(x,u)]
    assert np.all(mul(mul(x,u),gain)[1:]==1)
    # 69 public monomials are enough for the omitted coordinates.
    base=np.array(tr.FULL[1:70],dtype=F.Z)
    mat=zeros(69,69);mat[:,0]=base
    for j in range(1,69):mat[:,j]=mul(mat[:,j-1],base)
    eq(F.lin(F.invmat(mat),mat),np.eye(69,dtype=F.Z))
    return gain
def scan(s,d,k,oracle):
    cells,count,n,src=oracle
    assert n==s.n
    gains=certificate()
    form,lin=tr.chart();ops=g.cx_ops_for_rows(form)
    emits,closes,checks=tr.plan()
    assert len(tr.SCAN)==4026 and len(checks)==259
    # Deliberately use a nonzero phase probe at every point. Check all
    # 12 basis bits independently and execute one masked CCZ per point.
    seed=0x76A013
    masks=np.random.default_rng(seed).integers(1,4096,len(tr.SCAN),dtype=np.int32)
    oracle_phase=np.zeros(n,np.uint8);parity=np.array([i.bit_count()&1 for i in range(4096)],dtype=np.uint8)
    start=s.t_count();mid=s.next_mid;hits=0
    acc=s.alloc(14)
    for at,x in enumerate(tr.SCAN):
        def evaluate(row):
            a=x
            for i in range(1,len(row)):
                ref.axpy(s,row[i],row[0],a);a=tr.mul(a,x)
        evaluate(d);w=d[0]
        s.apply_linear(w,ops)
        def fix(j):
            for bit in bits(lin):s.cx(w[bit],acc[j])
        for j in bits(emits[at]):fix(j)
        slot=closes[at]
        if slot>=0:fix(slot)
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
        for j in bits(emits[at]):
            for a in products:s.cx(a,acc[j])
        q=products[0]
        for b in products[1:]+w[10:11]:
            a=s.alloc(1);s.ccx(q,b,a);stack.append((q,b,a,False));q=a
        gain=int(gains[x]);assert gain
        evaluate(k);s.apply_linear(k[0],ref.linear_ops(gain))
        data=cells[x,:count[x]];lanes=data>>12
        z=np.zeros(n,dtype=np.uint8);z[lanes]=1
        sel=s.v[q]&s.v[w[11]]
        assert sel==to_plane(z),(x,'selector')
        hits+=len(data)
        for b,u in enumerate(k[0]):
            z[lanes]=(data>>b)&1
            assert sel&s.v[u]==to_plane(z),(x,b,'payload')
        mask=int(masks[at])
        oracle_phase[lanes]^=parity[data&mask]
        ids=[k[0][i] for i in bits(mask)]
        for y in ids[1:]:s.cx(y,ids[0])
        s.ccz(q,w[11],ids[0])
        for y in reversed(ids[1:]):s.cx(y,ids[0])
        s.apply_linear(k[0],ref.linear_ops(int(iv[gain])));evaluate(k)
        for u,v,target,held in reversed(stack):
            m=s.hmr(target,release=not held);s.pay_cz(m[0],u,v);s.settle(m)
        for b in w:s.x(b)
        s.apply_linear(w,ops[::-1]);evaluate(d)
        assert s.live==865+14
    s.release(acc)
    phase=to_plane(oracle_phase)
    assert s.phase==phase and 0<phase.bit_count()<n
    assert s.t_count()-start==11*4026-259 and s.next_mid-mid==40260
    return dict(points=4026,omitted=69,closures=len(checks),pinned_spectators=13,
          T=s.t_count()-start,measurements=s.next_mid-mid,root_incidents=hits,total_incidents=int(count.sum()),
          support_sha=src,phase_ones=phase.bit_count(),phase_sha=sha(oracle_phase),mask_seed=seed,
          gains_sha=sha(gains),masks_sha=sha(masks),selector_lane_pairs=4026*n,basis_lane_pairs=4026*12*n,
          failed_selectors=0,failed_coefficients=0,failed_phase=0)
def execute(fast,prog=program):
    if fast:
        arr=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
        x=arr[:102400:79,:70].T.astype(np.int32)
        reasons,d,p,_,_=P.run_76_batch(x)
        assert not any(reasons)
        D,N=d.astype(F.Z),p.astype(F.Z)
        K,_,_=solve(D,N,Counter())
        src=np.vstack([D,N]).T;want=np.vstack([D,K]).T
    else:src,want=inputs(False)
    oracle=ref.reference(fast)
    n=len(src);w=[list(range(i,i+12)) for i in range(0,852,12)]
    bits=model.pack(src.T)
    ext=[bits[(13*j+7)%852]^bits[731-j] for j in range(13)]
    s=g.ExactGateSim(list(bits)+ext,n,24,865)
    fast30.enter(s)
    before=s.v.copy();f=prog(s,w,False)
    midd=w[:36]+model.order(w)[36:][::-1]
    model.equal(s,midd,want.T)
    assert s.v[852:865]==ext and not s.hmr_targets
    l=s.t_count();mid=s.next_mid
    print('VERIFIED before scan',n,l,s.peak,flush=True)
    scr=scan(s,midd[:36],midd[36:],oracle)
    assert s.v[852:865]==ext and not s.hmr_targets
    model.equal(s,midd,want.T)
    ph=s.phase;r=s.t_count();b=prog(s,w,True)
    fast30.leave(s)
    assert s.v==before and not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes==s.next_mid*n and s.phase==ph
    s.check_clean()
    v=dict(rows=n,forward=f,backward=b,scan=scr,peak_Q=s.peak,live=865,forward_T=l,return_T=s.t_count()-r,
           total_T=s.t_count(),S3_T=s.t_count()-scr['T'],ops=dict(s.ops),sign_lane_pairs=s.hmr_checked_lanes,
           hmr=s.next_mid,input_sha=sha(src),output_sha=sha(want),failed_values=0,failed_phases=0,unclean_scratch=0)
    print('VERIFIED connected',n,s.peak,v['S3_T'],scr['T'],v['total_T'],s.hmr_checked_lanes,flush=True)
    return v
if __name__=='__main__':
    quick='--fast' in sys.argv
    v=execute(quick)
    if not quick:
        q=read(ROOT/'receipts/scalar.json')['VERIFIED']
        assert v['S3_T']==q['total_T'] and v['input_sha']==q['source_sha'] and v['output_sha']==q['result_sha']
    save('scan',v,dict(scope='One nonzero mask per point, all selectors and all twelve payload bits on every lane. Linear 69-moment opening separate. No official run.'))
