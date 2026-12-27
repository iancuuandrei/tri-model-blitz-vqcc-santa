# SPDX-License-Identifier: Apache-2.0
"""Real Kickmix suffix of the multiplicative recurrence. No implementation
of the nonlinear prefix or final product-to-binary decoder is assumed here."""
from bkm import *
from gates import x as flip, cx, HEADER
SEL=(26,27,(7,22),1,0)
def suffix():
    p,end,rep,c,t=SEL
    js,cuts=schedule(p,end,rep,c)
    ops=[]
    rows=[]
    for i,(j,cut) in enumerate(zip(js,cuts)):
        j=int(j)
        if j<15:continue
        assert cut==1<<p
        d=p+1-j
        w=29-i
        assert w-1 in (d+1,d+2)
        if w-1==d+2:
            # +D for sign bit one. New bit d+1 = old bit d+1 XOR old bit d
            # XOR (1-sign). Keep sign as the next output bit.
            ops+=[cx(d,d+1),cx(w-1,d+1),flip(d+1)]
        ops+=[flip(d)]
        rows.append(dict(index=i,j=j,sign=w-1,magnitude_bit=d,width_before=w))
    return ops,rows
def prep(f):
    full=case(*SEL)
    a=list(full)
    a[2]=14
    return tuple(a),full
def find_witness(h,u,xs):
    # With k fixed, any F(prefix)+G(suffix,final remainder) yields zero
    # alternating sum on a Cartesian rectangle in (prefix,u) at the cut.
    # x comes sorted; collect a small neighborhood.
    by={}
    for i in range(len(xs)):
        key=int(h[i]);r=int(u[i])
        if key not in by and len(by)>512:break
        by.setdefault(key,{})[r]=int(xs[i])
    remaining=list(by)
    for i,v in enumerate(remaining):
        for w in reversed(remaining[i+1:]):
            common=by[v].keys()&by[w].keys()
            if len(common)<2:continue
            u0,u1=min(common),max(common)
            cases=[by[z][u] for z in (v,w) for u in (u0,u1)]
            theta,tol=reference(np.array(cases,I))
            delta=(int(theta[0])-int(theta[1])-int(theta[2])+int(theta[3]))&MASK
            delta=min(delta,2**64-delta)
            if delta>int(tol.sum()):
                return dict(prefix=[v,w],u=[u0,u1],xs=cases,target=theta.tolist(),tolerance=tol.tolist(),
                            mixed_difference=delta,total_allowed=int(tol.sum()),factor=delta/int(tol.sum()))
def reference_trace(xs):
    k,n=scale(xs)
    y=np.full_like(xs,3<<39)
    t=n*36
    h=np.zeros_like(n)
    js,cuts=schedule(26,27,(7,22),1)
    for i,(j,cut) in enumerate(zip(js,cuts)):
        j=int(j)
        b=(t<=cut).astype(I);s=2*b-1
        h=2*h+b
        y+=(s*y+(1<<(j-1)))>>j
        t+=(2*s*t+(t>>j)+(1<<(j-1)))>>j
        if i==13:hc,uc=h,t-(1<<26)
    return (y.astype(U)<<(13+k).astype(U)),h,t-(1<<26),hc,uc
def main():
    km=kickmix()
    ops,rows=suffix()
    # Encoded block input [u-1 (15), history(14), scale(4)], all little-endian.
    # The register declaration only fixes wire indices for this isolated test.
    # The two null Xs ensure the maximum named qubit is 32.
    text=HEADER+'X q32\nX q32\n'+'\n'.join(ops)+'\n'
    ckt=km.Circuit(text)
    inverse=km.Circuit('\n'.join(ops[::-1])+'\n')
    assert ckt.num_qubits==33 and ckt.operation_statistics().num_toffoli_like==0
    f=compile_func()
    cut,full=prep(f)
    seen=np.empty(N,U);q=km.array([km.q(i) for i in range(33)])
    shifts=np.arange(33,dtype=U)[:,None]
    info={};witness=None
    hashes=[hashlib.sha256() for _ in range(2)]
    s=km.Simulator(batch_size=8192,seed=134,counting_operations=True,debug_print=False)
    for xs in chunks(8192):
        k,NN=scale(xs)
        _,hc,uc=run(f,cut,xs)
        theta,hf,uf=run(f,full,xs)
        py=reference_trace(xs)
        for actual,ref in zip((theta,hf,uf,hc,uc),py): assert np.array_equal(actual,ref)
        assert np.all((uc-1>=-16384)&(uc-1<=16383))
        assert np.all((uf==0)|(uf==1))
        if witness is None and int(xs[0])>=(1<<20):witness=find_witness(hc,uc,xs)
        expected=(k.astype(U)<<29)|(hf.astype(U)<<1)|((uf.astype(I)-1)&1).astype(U)
        encoded=(k.astype(U)<<29)|(hc.astype(U)<<15)|((uc.astype(I)-1)&32767).astype(U)
        seen[int(xs[0])-1:int(xs[-1])]=expected
        if len(xs)!=8192:s=km.Simulator(batch_size=len(xs),seed=134,counting_operations=True,debug_print=False)
        s.clear_for_shot()
        state=((encoded[None,:]>>shifts)&1)!=0
        s.write_across_shots(q,state)
        s.do(ckt)
        assert np.array_equal(s.read_across_shots(q),((expected[None,:]>>shifts)&1)!=0)
        s.do(inverse)
        assert np.array_equal(s.read_across_shots(q),state)
        assert s.operation_statistics().num_toffoli_like==0
        for dig,v in zip(hashes,(encoded,expected)):dig.update(v.astype('<u8').tobytes())
        check(info,xs,theta,reference(xs))
    assert witness and info['fails']==0
    seen.sort(kind='quicksort')
    collisions=int((seen[1:]==seen[:-1]).sum())
    assert collisions==0
    data=dict(variant=SEL,method='full numerical recurrence, native suffix only, independent integer replay',
        prefix='numerical only',decoder='numerical only',Q=33,rows=rows,affine_kmx=ops,
        header_identity=['X q32','X q32'],ccx=0,steps=len(rows),kmx_sha256=hashlib.sha256(text.encode()).hexdigest(),
        collision_count=collisions,encoded_input_sha256=hashes[0].hexdigest(),output_sha256=hashes[1].hexdigest(),
        native_suffix_cases=N,native_mismatches=0,inverse_mismatches=0,numerical=info,additive_no_go=witness,
        module=km.__file__,module_sha256=digest(km.__file__))
    print(info,witness,len(rows),len(ops),collisions)
    save('suffix',data,['common.py','bkm.py','bkm.cpp','suffix.py','gates.py','bkm_more.json'])
if __name__=='__main__':main()

