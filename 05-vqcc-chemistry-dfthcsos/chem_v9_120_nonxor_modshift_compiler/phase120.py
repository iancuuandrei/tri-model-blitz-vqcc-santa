# SPDX-License-Identifier: Apache-2.0
"""Branch-resolved test of a uniform coherent superposition over all legal addresses.
The expected action on independent target states is computed directly in integers.
The oracle is compared with the same branch on every component. No statevector
approximation, tensor-network truncation, or independent-shot phase inference.
"""
from modshift_compile import *

def check_superposition(raw,x,y):
    # Every wire contains its Boolean amplitudes' labels on all address components.
    # A branch with outcome vector m has sign (-1)**dot(m, residual). The circuit
    # never classically controls X/CX/CCX, so outcomes change only this sign.
    A=len(x)
    nq,nb,ops=kc.decode_kmb(raw)
    result=play(A,nq,nb,ops,start(A,x,nq,nb,False))
    expected=start(A,y,nq,nb,False)
    assert result[0]==expected[0] and not any(result[1])
    kc.simulate_symbolic(ops,nq,nb,A,11,7,5,x,y)
    # Force just one measurement branch at a time for the phase audit. Removing
    # one address-dependent CZ must actually reduce the coherent overlap.
    for i,op in enumerate(ops):
        if op[0]!='CZ':continue
        state=play(A,nq,nb,ops[:i]+ops[i+1:],start(A,x,nq,nb,False))
        t=state[1][op[-1]].bit_count()
        if 0<t<A:
            assert state[0]==expected[0]
            return dict(sha256=sha(raw),A=A,hmr=nb,branch_overlap=1.0,phase_coefficients=A*nb,
                error_coefficients=0,deleted_CZ=[i,op],flipped_address_components=t,
                mutated_normalized_overlap=(A-2*t)/A)
    raise ValueError('no nonconstant conditional phase to perturb')

def test():
    rng=np.random.default_rng(705120)
    out={}
    for name in ('shared64','tag15','tag8','tag5'):
        path=ROOT/name
        with np.load(path/'tables.npz') as z:
            w=z['words']
            bases=z['bases']
            a=z['alpha']
        A=len(w)
        rows=[]
        for k in range(15):
            raw=(path/f'angle_k_{k}.kmb').read_bytes()
            x=rng.integers(0,128,(A,5),dtype='u1')
            prev,nxt=ends(bases,k)
            if name=='shared64':
                d0=prev^nxt
                if k==0:d0^=shift(prev,-a.astype('i4'),3)
                y=shift(shift(x,-a.astype('i4'),3)^d0,a,3)
            else:
                d0=prev^nxt
                assert (d0[:,0]&1).all()
                a0=a[k-1] if k else np.zeros_like(a[0])
                a1=a[k]
                if k%2:a0,a1=a1,a0
                t=(x[:,0]&1)[:,None]
                # Independent per-address selection. The tag is flipped by the core.
                h=np.arange(A)//16
                s=np.where(t,a1[h],a0[h]).astype(int)
                u=np.where(t,a0[h],a1[h]).astype(int)
                y=(((((x.astype(int)-16*s)&127)^d0)+16*u)&127).astype('u1')
            rows.append(check_superposition(raw,x,y))
            assert np.array_equal(nxt[:76],w[:76,5*k:5*k+5])
        out[name]=rows
        print(name,len(rows),sum(r['phase_coefficients'] for r in rows),peak(),flush=True)
    return out

def reject():
    A=1501
    one=np.zeros((94,5),dtype='u1')
    one[:,0]=1
    plus,_=alpha_layer(one,7,'+')
    minus,_=alpha_layer(one,7,'-')
    def circ(ops):return km.Circuit.from_file(io.BytesIO(kc.encode_kmb(ops+[('X',45),('X',45)])),format='kmb')
    good=circ([])
    bad=circ(plus)
    inv=circ(minus)
    rows=[]
    for i,n in enumerate([12]*5+[4]):
        try:c.recover_words_from_circuits([good]*14+[bad],num_vectors=A,num_angles=75,shots_per_address=n,seed=7120+i)
        except c.InvalidCircuits as err:
            msg=str(err)
            assert 'reverse ANGLE_14' in msg
        else:raise AssertionError('counterexample not detected')
        sim=km.Simulator(batch_size=A*n,debug_print=False,counting_operations=False,seed=17120+i)
        sim.use_same_registers_as(bad)
        layout=c.register_layout([good,bad,inv])
        addresses=((np.tile(np.arange(A),n)[None,:]>>np.arange(11)[:,None])&1).astype(bool)
        sim.write_across_shots(layout.selection,addresses)
        for g,expect in ((bad,1),(bad,2),(inv,1),(inv,0)):
            sim.do(g)
            c._check_state(sim,g,layout,addresses,'negative')
            for j,word in enumerate(layout.words):
                actual=(1<<np.arange(7))@sim.read_across_shots(word)
                assert np.all(actual==(expect if j==0 else 0))
        rows.append(dict(n=n,error=msg,official_seed=7120+i,native_seed=17120+i))
        del sim
    # Three unmodified-checker mutations. No invalid file is ever written.
    tests={}
    for tag,op in [('phase',('Z',0)),('dirty',('X',46)),('selection',('X',0)),('rotation',('Z_POW',0))]:
        prefix='\n'.join(str(good).splitlines())
        suffix=f'{op[0]} q{op[1]}' + (' 0.5' if tag=='rotation' else '')
        broken=km.Circuit(prefix+'\n'+suffix+'\n')
        try:c.recover_words_from_circuits([broken]+[good]*14,num_vectors=A,num_angles=75,shots_per_address=4,seed=1720)
        except c.InvalidCircuits as err:tests[tag]=str(err)
        else:raise AssertionError(tag)
    return dict(unequal_witness=rows,other_mutations=tests)
if __name__=='__main__':
    out=test()
    neg=reject()
    print(neg,peak())
    dump('phase.json',dict(coherent_tests=out,negative=neg,peak_bytes=peak(),peak_commit=peak_commit()))
