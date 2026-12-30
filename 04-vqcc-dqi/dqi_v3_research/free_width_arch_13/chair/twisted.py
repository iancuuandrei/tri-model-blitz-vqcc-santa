# SPDX-License-Identifier: Apache-2.0
"""A complete q-tape to scan circuit. Public q(x)^(-35) at the point, no
modular conversion of the numerator. Scans adapted from study 10.
"""
from first_column import *
from joint_short import program
def scan_twisted(s,d,k,probe,roots):
    # The four fixed mask families x^i are chosen as an independent phase
    # test: sum_{D(x)=0} x^i K_twisted(x)/q(x)^35 is exactly S_i. They are never used as
    # a shortcut by the circuit. Every nonzero point is always visited.
    n=s.n;mask,tr=trace_masks()
    lane=np.arange(n)%4
    planes=[int.from_bytes(np.packbits(lane==r,bitorder='little').tobytes(),'little') for r in range(4)]
    goal=int.from_bytes(np.packbits(tr[probe[np.arange(n),lane]],bitorder='little').tobytes(),'little')
    start=s.t_count();mid=s.next_mid;hits=0
    assert s.phase==0 and 0<goal.bit_count()<n
    for e in range(4095):
        v=int(I[factor(int(powers[e]))])
        scalars=[int(powers[e*j%4095]) for j in range(36)]
        def evaluate():
            for i in range(1,36):axpy(s,d[i],d[0],scalars[i])
        evaluate()
        for bit in d[0]:s.x(bit)
        q=d[0][0];stack=[]
        for bit in d[0][1:]:
            a=s.alloc(1);s.ccx(q,bit,a);stack.append((q,bit,a));q=a
        hits+=s.v[q].bit_count()
        for i,row in enumerate(k):
            # Controls depend only on public field constants and fixed masks.
            columns=[int(mask[M.mul(v,int(powers[e*(i+power)%4095]))]) for power in (0,11,45,69)]
            for j,u in enumerate(row):
                active=0
                for c,p in zip(columns,planes):
                    if c>>j&1:active|=p
                if active:s.cz(q,u,active)
        for u,v,w in reversed(stack):
            m=s.hmr(w);s.pay_cz(m[0],u,v);s.settle(m)
        for bit in d[0]:s.x(bit)
        evaluate()
    assert s.t_count()-start==s.next_mid-mid==45045
    assert hits==roots,(hits,roots)
    assert s.phase==goal,(s.phase^goal).bit_count()
    no_scratch(s)
    return goal,dict(nonzero_points=4095,mask_exponents=[0,11,45,69],root_incidents=hits,
                     phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(goal.to_bytes((n+7)//8,'little')).hexdigest(),
                     scan_T=s.t_count()-start,scan_masks=s.next_mid-mid)


def dense_twisted(s,d,k,oracle,roots):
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
    no_scratch(s)
    return goal,dict(nonzero_points=4095,mask_family='independent public bit masks, one per point, bit and lane',
                    mask_seed=seed,mask_sha=basis.hexdigest(),support_sha=src,root_incidents=hits,
                    phase_negative=goal.bit_count(),phase_sha=hashlib.sha256(bytes_plane(goal)).hexdigest(),
                    scan_T=s.t_count()-start,scan_masks=s.next_mid-mid,
                    selector_lane_pairs=4095*n,payload_basis_lane_pairs=4095*12*n,
                    failed_selectors=0,failed_payload_coefficients=0)


def verify(dense):
    check7();quick='--fast' in sys.argv
    data=fixture(quick)
    n=len(data);raw=data[:,:70];want=np.hstack((data[:,70:106],data[:,141:176]))
    roots=int((35-first(want[:,:36].T)).sum())
    opts=dict(source=synth,sink=undo,cap=877,solver=late)
    print('PORT',n,roots,dense,flush=True)
    if dense:
        oracle=reference(quick);count=oracle[2];roots=int(oracle[1].sum())
        assert n==count+544
        ans=program(raw[-count:],want[-count:],oracle,roots,True,scanner=dense_twisted,**opts)
    else:
        ans=program(raw,want,data[:,176:],roots,'--probe' not in sys.argv,scanner=scan_twisted,**opts)
    if quick:return
    q=read(ROOT13/'receipts'/'first_column.json')['VERIFIED']['physical']
    for k,j in [('synthesis','forward_T'),('undo_synthesis','return_T')]:assert ans['parts'][k]==q[j]
    r=read(ROOT12/'receipts'/'deferred_dense.json')['VERIFIED']['physical']
    for k,v in ans['parts'].items():
        if k not in ('synthesis','undo_synthesis'):assert v==r['parts'][k]
    if dense:
        for k in ('rows','phase_sha','phase_negative','root_incidents','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==r[k],k
    else:
        assert ans['input_sha']==q['input_sha'] and ans['rows']==102944
    assert ans['peak_Q']==877 and ans['pending_at_entry']==816+1632
    assert ans['total_T']==167569+q['forward_T']+q['return_T']
    finish13('twisted_dense' if dense else 'twisted',dict(physical=ans,
       local_drop_vs_R12_T=r['total_T']-ans['total_T'],cohorts=read(ROOT13/'receipts'/'placed.json')['VERIFIED']['cohorts'],
       scope='Starts with the placed tape for q^35. The phase includes the public reciprocal factor at every nonzero point.'),
       dict(build=False,new_score=None,net_saving=None,missing=['physical q-tape creation from raw moments','higher order q digits and exceptional terminal pivots','full contest controller and testing']))
if __name__=='__main__':verify(False)
