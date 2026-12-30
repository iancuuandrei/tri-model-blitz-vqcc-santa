# SPDX-License-Identifier: Apache-2.0
"""Combine a 70-dimensional syndrome phase and a shorter physical scan.
Exact classical mask coordinates are generated independently of the input.
Uses #76's existing polynomial chart and fixed order. No order search.
"""
from continuous import *
from port import ref as reference16,m as basis24,output_words
import importlib.util
@cache
def geometry():
    path=LAB24/'source76'/'trace_plan.py'
    assert digest(path)=='3ea7125a9397ba31d8af2aca180c7b828547ed3aab8bfebbd182a2eb16aa6e01'
    assert digest(path.with_name('best_v6_perm.json'))=='d8564cac0b60a4eb63c257741cafe5091741e966dc61ca1482ff05206a1db1a0'
    spec=importlib.util.spec_from_file_location('dqi_static_checks',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    omitted=mod.FULL[1:71]
    scan=[x for x in mod.SCAN if x!=mod.FULL[70]]
    assert len(scan)==4025 and len(omitted)==70 and set(omitted).union(scan)==set(range(1,4096))
    v=np.empty((70,70),np.int32)
    for i,x in enumerate(omitted):
        y=x
        for j in range(70):v[i,j]=y;y=M.mul(y,x)
    eq(basis24.linear(basis24.gauss(v),v),np.eye(70,dtype=np.int32))
    forms,lin=mod.chart()
    ops=g.cx_ops_for_rows(forms)
    emits,closes,checks=mod.plan(tuple(scan),lanes=22)
    print('VERIFIED 70 independent coordinates and',len(checks),'relations at 22 accumulators',flush=True)
    return mod,scan,ops,lin,emits,closes,checks

def to_plane(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def gauge_phase(oracle,quick):
    cells,count,n,src=oracle
    seed=0xE23011
    coeff=np.random.default_rng(seed).integers(0,4096,(70,n),dtype=np.uint16)
    raw=basis24.j.data6()[basis24.j.COHORTS['weighted']][:,:70]
    if quick:raw=raw[::79]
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

def scan_short(s,d,k,oracle,roots):
    cells,count,n,src=oracle
    assert n==s.n and roots==count.sum()
    mod,order_pts,ops,lin,emits,closes,checks=geometry()
    seed=0xEC02115
    rng=np.random.default_rng(seed)
    size=(n+7)//8;basis=hashlib.sha256();phase_ref=np.zeros(n,dtype=np.uint8)
    start=s.t_count();mid=s.next_mid;hits=0
    def bits(p):return np.unpackbits(np.frombuffer(p.to_bytes(size,'little'),dtype=np.uint8),bitorder='little',count=n)
    acc=s.alloc(22)
    assert s.live==878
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
        evaluate(k);s.apply_linear(k[0],linear_ops(int(I[x])))
        data=cells[x,:count[x]];lanes=data>>12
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
        s.apply_linear(k[0],linear_ops(x));evaluate(k)
        for u,v,w0,held in reversed(stack):
            ms=s.hmr(w0,release=not held);s.pay_cz(ms[0],u,v);s.settle(ms)
        for b in w:s.x(b)
        s.apply_linear(w,ops[::-1]);evaluate(d)
        assert s.live==878
    s.release(acc)
    goal=to_plane(phase_ref)
    assert s.phase==goal and 0<goal.bit_count()<n
    assert s.t_count()-start==11*4025-len(checks)
    assert s.next_mid-mid==11*4025
    midcheck(s)
    return goal,dict(nonzero_points=4025,mask_family='70 public polynomial coefficients and 4025 independent residual masks',
        mask_seed=seed,mask_sha=basis.hexdigest(),support_sha=src,root_incidents=hits,total_incidences=roots,
        phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(goal.to_bytes(size,'little')).hexdigest(),
        phase_bits=goal,scan_T=s.t_count()-start,scan_masks=s.next_mid-mid,
        selector_lane_pairs=4025*n,payload_basis_lane_pairs=4025*12*n,
        omitted=70,accumulators=22,closures=len(checks),failed_selectors=0,failed_payload_coefficients=0)

def connected(t,want,raw,roots):
    with_scan=True;cap=889;solver=packed;scanner=scan_short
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
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra['closures'],flush=True)
    return rec




def fixture(q):
    # Reconstitute the checked DP and DK boundary independently from R13
    # and R10. Neither table provides a control to the measured program.
    src=LAB24/'free_width_arch_13'/'tmp'/'placed.bin'
    with src.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==read(LAB24/'free_width_arch_13'/'receipts'/'placed.json')['VERIFIED']['fixture']
    placed=np.memmap(src,dtype='<u2',mode='r',shape=(102944,180))
    t,p=reference16.dw.data()
    take=np.arange(0,102400,79 if q else 1)
    x=np.empty((len(take),71),dtype=np.uint16);y=np.empty_like(x)
    for i in range(0,len(take),4096):
        a=take[i:i+4096];j=a+678
        d=placed[544+a,70:106].T.astype(np.int32)
        scale=mul(d[35],I[t[j,35]]);eq(d,mul(t[j,:36].T,scale))
        numer=mul(p[j].T,scale)
        x[i:i+len(a)]=np.vstack((d,numer)).T
        y[i:i+len(a)]=np.vstack((d,output_words(d,numer))).T
    if not q:
        expected=read(ROOT24/'receipts'/'port.json')['VERIFIED']['cohorts']['weighted']['hashes']
        assert sha(x)==expected['DP'] and sha(y)==expected['DK']
    return x,y

def main():
    q='--fast' in sys.argv
    geometry()
    oracle=reference(q)
    before,raw=gauge_phase(oracle,q)
    x,y=fixture(q)
    r=connected(x,y,oracle,int(oracle[1].sum()))
    result=before^r.pop('phase_bits')
    assert result and result.bit_count()<len(x) and r['peak_Q']==889
    assert r['total_T']==221073-770-r['closures']
    raw['combined_phase_sha']=hashlib.sha256(result.to_bytes((len(x)+7)//8,'little')).hexdigest()
    raw['combined_phase_ones']=result.bit_count()
    if q:return
    finish24('gauge',dict(physical=r,gauge=raw,
        scope='Physical phase at the original 840 wires and physical phase from a separately supplied DP. Independent classical coordinates of the full mask space.'),
        ['quantum preparation and reversal of DP from the original moment wires','contest mask generation, classical accounting, full integration and qualification'])
if __name__=='__main__':main()
