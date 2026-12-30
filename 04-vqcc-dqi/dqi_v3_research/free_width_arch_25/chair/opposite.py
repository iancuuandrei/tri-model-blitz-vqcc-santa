# SPDX-License-Identifier: Apache-2.0
"""Opposite moment orientation. Use the same raw masks as R24 on original errors.
Uses R24 gauge.py for the scan, R10 full_path.py for boundaries and R11 for the solver.
All lane-dependent comparisons in this file are assertions in the external test harness.
"""
from inverted import ROOT25,P,binary,checksum,read25,finish
from gauge import *
from full_path import outlet,logs
import local_weave as lw
from functools import cache
from collections import Counter
@cache
def geometry(lanes):
    path=LAB24/'source76'/'trace_plan.py'
    assert digest(path)=='3ea7125a9397ba31d8af2aca180c7b828547ed3aab8bfebbd182a2eb16aa6e01'
    assert digest(path.with_name('best_v6_perm.json'))=='d8564cac0b60a4eb63c257741cafe5091741e966dc61ca1482ff05206a1db1a0'
    spec=importlib.util.spec_from_file_location('dqi_static_checks',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    omitted=mod.FULL[1:71]
    scan=[x for x in mod.SCAN if x!=mod.FULL[70]]
    assert len(scan)==4025 and len(omitted)==70 and set(omitted).union(scan)==set(range(1,4096))
    omitted=[int(I[x]) for x in omitted]
    v=np.empty((70,70),np.int32)
    for i,x in enumerate(omitted):
        y=x
        for j in range(70):v[i,j]=y;y=M.mul(y,x)
    eq(basis24.linear(basis24.gauss(v),v),np.eye(70,dtype=np.int32))
    forms,lin=mod.chart()
    ops=g.cx_ops_for_rows(forms)
    emits,closes,checks=mod.plan(tuple(scan),lanes=lanes)
    print('VERIFIED 70 independent coordinates and',len(checks),'relations at',lanes,'accumulators',flush=True)
    return mod,scan,ops,lin,emits,closes,checks


def scan_short(s,d,k,oracle,roots,lanes_count):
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
        gain=int(powers[(70*int(logs[x]))%4095])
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


def connected(t,want,raw,roots,narrow=False):
    with_scan=raw is not None
    cap=881 if narrow else 889
    solver=lw.solve_gates if narrow else lw.mw.solve_gates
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





def inputs(q):
    f=binary(q)
    if not q:
        meta=read25('inverted')
        assert checksum(f)==meta['file_digest']
        assert all(not a['long'] for a in meta['cohorts'].values())
        assert meta['cohorts']['weighted']['offset']==1332
    source=np.memmap(f,mode='r',dtype='<u2',shape=(1332+(1297 if q else 102400),106))
    for section in ('other','weighted'):
        r=source[:1332] if section=='other' else source[1332:]
        a=r[:,:71].copy();b=a.copy();changed=0
        for i in range(0,len(r),2048):
            incoming=r[i:i+2048].T.astype(np.int32)
            d,p,old=incoming[:36],incoming[36:71],incoming[71:]
            l=reference16.dw.encode(d,p,Counter())
            k=reference16.dw.apply(d,l)
            # K is unique only on the support. Compare modulo the unpadded polynomial.
            diff=k^old
            changed+=int(diff.any(0).sum())
            for h,idx in P.ref.indexed(first(d)):
                if h==35:continue
                assert not reference16.dw.rem(diff[:,idx],d[h:,idx]).any()
            b[i:i+len(d[0]),36:]=k.T
        if not q and section=='weighted':
            assert sha(a)==meta['cohorts']['weighted']['hashes']['DP']
        print('VERIFIED',section,len(a),'representatives changed outside support',changed,flush=True)
        yield section,a,b,changed
def main():
    q='--fast' in sys.argv
    narrow='--narrow' in sys.argv
    geometry(18 if narrow else 26)
    rep={}
    for section,x,y,changed in inputs(q):
        if section=='other':
            r=connected(x,y,None,0,narrow)
        else:
            oracle=reference(q)
            before,raw=gauge_phase(oracle,q)
            r=connected(x,y,oracle,int(oracle[1].sum()),narrow)
            result=before^r.pop('phase_bits')
            assert result and result.bit_count()<len(x)
            raw['combined_phase_sha']=hashlib.sha256(result.to_bytes((len(x)+7)//8,'little')).hexdigest()
            raw['combined_phase_ones']=result.bit_count()
            r['opening']=raw
        r['changed_representatives']=changed
        rep[section]=r
    v=rep['weighted']
    assert v['total_T']==rep['other']['total_T']+v['scan_T']
    assert v['peak_Q']==(881 if narrow else 889)
    finish('compact' if narrow else 'opposite',rep,
        scope='Physical from supplied transformed DP through the phase and back. Raw moments opening tested separately. Degree gaps above two unsupported.')
if __name__=='__main__':main()
