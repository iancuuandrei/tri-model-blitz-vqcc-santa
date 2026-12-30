# SPDX-License-Identifier: Apache-2.0
"""Group two homogeneous leading reductions when only Q mod q is needed.
All zero-leading branches are explicit. The kernel test receives its
operands in-place, without a claim on preparing those operands.
"""
from short import *
from digit import tensor
from pivot import g as gates,xorprod
from chart import pack,axpy
@cache
def powers():
    t=blank(2,38);t[0,0]=1
    for i in range(1,38):t[:,i:i+1]=shift(t[:,i-1:i],1)
    return t

def fold(f,g,k,stats=None,save=None):
    if k!=1:return short(f,g,k,stats)
    i=len(g);n=g.shape[-1]
    if not i:return blank(2,n)
    a=br.timesq(g)[::-1].copy()
    b=blank(i+2,n);b[:-1]=f[::-1]
    da=np.full(n,i+1,np.int32);db=da-1
    u=blank(2,n);u[0]=1;v=blank(2,n)
    if stats is not None:
        stats['Euclid_calls']+=n;stats['degree_reductions']+=2*i*n
        stats['retained_pairs']+=n;stats['paired']+=i*n
    for step_index in range(i):
        # The degree sum is odd. Order the two rows before each pair.
        swap=da<db
        a,b=change(a,b,swap);da,db=change(da,db,swap);u,v=change(u,v,swap)
        assert np.all((da>db)&(da>=2)&((a[0]!=0)|(b[0]!=0)))
        gap=da-db
        skip=b[0]==0
        second=skip&(b[1]==0)
        if stats is not None:
            stats['skip_one']+=int((skip&~second).sum())
            stats['skip_two']+=int(second.sum())
            stats['larger_gap']+=int((gap!=1).sum())
        # The first and second normalized factors of A += p B.
        k0=m.inv[b[0]]
        t=mul(a[0],k0)
        z=mul(a[1]^mul(t,b[1]),k0)
        h=mul(t,powers()[:,gap])^mul(z,powers()[:,gap-1])
        new=blank(i+2,n)
        new[:-2]=a[2:]^mul(b[2:],t)^mul(b[1:-1],z)
        if skip.any():
            sub=np.flatnonzero(skip&~second)
            deep=np.flatnonzero(second)
            if len(sub):
                assert np.all(db[sub]>=1)
                w=mul(a[0,sub],m.inv[b[1,sub]])
                h[:,sub]=mul(w,powers()[:,gap[sub]+1])
                new[:-1,sub]=a[1:,sub]
                new[:-2,sub]^=mul(b[2:,sub],w)
                b[:-1,sub]=b[1:,sub];b[-1,sub]=0
                db[sub]-=1;da[sub]+=1
            if len(deep):
                assert np.all(db[deep]>=2)
                new[:,deep]=a[:,deep];assert not h[:,deep].any()
                b[:-2,deep]=b[2:,deep];b[-2:,deep]=0
                db[deep]-=2;da[deep]+=2
        if save is not None:save(i,step_index,h,v,u)
        u^=ext(h,v);a=new;da=da-2
    assert (da+db==1).all()
    choose=da==0
    z=np.where(choose,a[0],b[0]);assert z.all()
    return mul(m.inv[z],np.where(choose,u,v))

def pair_gate(inputs):
    # The 72 input wires are three disjoint 24-bit words. The phase
    # uses both occupied controls and outputs. No extra wire or HMR.
    n=inputs.shape[-1];w=[list(range(12*i,12*(i+1))) for i in range(6)]
    t,v,u=[inputs[2*j:2*j+2] for j in range(3)]
    result=u^ext(t,v)
    init=pack(inputs)
    def trial(fused):
        s=gates.ExactGateSim(init,n,0,72)
        def apply():
            if fused:
                s.emit_bipartite(w[0]+w[1],w[2]+w[3],w[4]+w[5],tensor())
            else:
                # The two scalar multiplications by X*v and v.
                for j in range(2):xorprod(s,w[0],w[2+j],w[4+j])
                # Route the high product into both components without a copy.
                axpy(s,w[5],w[4],2048)
                xorprod(s,w[1],w[3],w[5])
                axpy(s,w[5],w[4],2048)
                xorprod(s,w[1],w[2],w[5])
        apply();pending=s.t_count()
        assert s.v==pack(np.vstack((t,v,result)))
        phase=0
        for i in range(24):
            p=(i*17+2)%48
            phase^=s.v[48+i]&init[p];s.cz(48+i,p,s.one)
        apply();assert s.phase==phase and s.v==init and pending*2==s.t_count()
        s.check_clean();assert s.next_mid==s.hmr_checked_lanes==0
        return dict(forward_T=pending,return_T=pending,peak_Q=s.peak,signs=s.hmr_checked_lanes,
                    failed=0,ops=dict(s.ops))
    direct,combined=trial(False),trial(True)
    assert direct['forward_T']==168 and combined['forward_T']==99
    return dict(separate=direct,combined=combined)

def main():
    q='--fast' in sys.argv
    refdoc=read(ROOT23/'receipts'/'short.json')['VERIFIED']
    out={};gate_data=[];table={}
    for name,src in raw_sources(q):
        if q and name in ('directed','synthetic'):src=src[::5]
        sig={k:hashlib.sha256() for k in ('raw','FG','restored','padding')}
        a=Counter();b=Counter()
        for start in range(0,len(src),4096):
            raw=src[start:start+4096,:70].T.astype(np.int32)
            sample=blank(6,len(raw[0]))
            # Get one real inner update for every row of the weighted set.
            # A row missing the chosen stage is explicitly counted.
            def receive(i,step,h,v,u):
                if i==17 and step==9:
                    if h.shape[1]==sample.shape[1]:
                        sample[:]=np.vstack((h,v,u))
            def test(f,g,k,stats):
                if name=='weighted' and len(g)==17 and k==1 and f.shape[-1]==sample.shape[-1]:
                    return fold(f,g,k,stats,receive)
                return fold(f,g,k,stats)
            base.residue=test
            f,g,used,log=base.forward(raw)
            if name=='weighted':gate_data.append(sample)
            base.residue=fold
            restored,pad,rlog=base.reverse(f,g)
            eq(raw,restored);eq(pad,35-used)
            a.update(log);b.update(rlog)
            for k,v in zip(sig,(raw,np.vstack((f,g)),restored,pad[None,:])):
                sig[k].update(m.j.canonical_bytes(v))
        marks={k:v.hexdigest() for k,v in sig.items()}
        other=refdoc['cohorts'][name]
        if not q:
            assert marks==other['hashes']
            for side,current in [('forward',a),('backward',b)]:
                prev=other[side]
                for key in prev:
                    assert current[key]==prev[key],(side,key)
        out[name]=dict(rows=len(src),forward=dict(a),backward=dict(b),hashes=marks,failed=0)
        print('VERIFIED',name,len(src),dict(a),flush=True)
    tape=np.hstack(gate_data)
    prop=pair_gate(tape)
    print('VERIFIED shear',prop,'nonempty',int(tape.any(0).sum()),flush=True)
    if q:return
    assert tape.shape==(6,102400) and tape.any(0).all()
    assert sum(x['rows'] for x in out.values())==103732
    finish23('folded',dict(cohorts=out,rows=103732,word_boundary_F=71,word_boundary_bits=852,
               representative=prop,gate_inputs=len(tape[0]),gate_sha=hashlib.sha256(m.j.canonical_bytes(tape)).hexdigest(),
               scope='Word program. One isolated reversible shear with supplied factors at step 9 of degree 17.'),
             ['coherent ordering, degree tests and factor generation','physical gate schedule and temporary storage',
             'cost and phase of all arithmetic and decisions','complete score and verification'])
if __name__=='__main__':main()
