# SPDX-License-Identifier: Apache-2.0
from guard import *
import kmb77, kickmix as km
from dfthcsos.scoreinfra import circuits as c
assert Path(c.__file__).resolve()==official/'dfthcsos/scoreinfra/circuits.py'
assert Path(km.__file__).parent.resolve()==kmroot
def circuit(b):
    x=km.Circuit.from_file(io.BytesIO(b),format='kmb')
    buf=io.BytesIO()
    x.to_file(buf,format='kmb')
    assert buf.getvalue()==b and x.num_qubits<=128
    return x
def mutation_tests(x,A,seed,prefix):
    # Eleven actual corrupted Kickmix circuits, one per selection bit.
    # Run every valid address for these deterministic faults. Include phase and scratch.
    evidence=[]
    for j in range(13):
        suffix=(f'X q{j}' if j<11 else ('X q46' if j==11 else 'Z q0'))
        mutant=km.Circuit(str(x).rstrip()+'\n'+suffix+'\n')
        try:c.recover_words_from_circuits(prefix+[mutant],num_vectors=A,num_angles=5*(1+len(prefix)),shots_per_address=1,seed=seed+j)
        except c.InvalidCircuits as err:
            reason=str(err)
            assert reason.startswith('ANGLE_'+str(len(prefix))+': ') and ('selection register changed' if j<11 else 'workspace qubits' if j==11 else 'uncorrected phase') in reason,reason
            evidence.append(dict(mutation=suffix,seed=seed+j,reason=reason))
        else:raise AssertionError(suffix)
    return evidence
def run(name,b,k,A,price,model):
    seed=int(sha(b)[:16],16)
    x,y=endpoints(k,A)
    rec=kmb77.verify_kmb_bidirectional(b,A,11,7,5,x,y,False)
    assert rec['ccx']==price and rec['z_pow']==0
    candidate=circuit(b)
    prefix=[circuit(raw(i)) for i in range(k)]
    prefix_cost=sum(t['max_magic'] for t in c.circuit_costs(prefix)) if prefix else 0
    out,layout,both=c.recover_words_from_circuits(prefix+[candidate],num_vectors=A,num_angles=5*(k+1),shots_per_address=64,seed=seed)
    assert np.array_equal(out,words()[:A,:5*(k+1)]) and both==2*(price+prefix_cost)
    errors=dict(phase=0,selection=0,workspace=0,word=0)
    # Independent negative gate deletion tests use actual endpoints, both directions.
    nq,nb,ops=kmb77.decode_kmb(b,11,7,5)
    deleted=[]
    for opcode in ('CCX','CZ','CX'):
        idx=[i for i,op in enumerate(ops) if op[0]==opcode]
        for j in np.random.default_rng(seed).permutation(idx):
            j=int(j)
            broken=ops[:j]+ops[j+1:]
            try:kmb77.simulate_symbolic_bitsliced(broken,nq,nb,A,11,7,5,x,y)
            except AssertionError as e:
                deleted.append([j,ops[j],str(e)])
                if sum(t[1][0]==opcode for t in deleted)>=4:break
        assert sum(t[1][0]==opcode for t in deleted)>=4
    faults=mutation_tests(candidate,A,seed+1,prefix)
    rec.update(name=name,k=k,A=A,model=model,seed=seed,official_Circuit_roundtrip=True,official_prefix_ccx=prefix_cost,official_cost_both=both,errors=errors,shots_per_address=64,shots_each_direction=A*64,domain='B0..Bk on reachable forward and reverse endpoints',native_faults_rejected=len(faults),fault_shots_per_address=1,native_faults=faults,symbolic_deletions_rejected=len(deleted),deletions=deleted,peak_RSS_so_far=peak())
    del rec['mutations_total'],rec['mutations_rejected']
    p=Path('artifacts');p.mkdir(exist_ok=True)
    (p/(name+'.kmb')).write_bytes(b)
    save(p/(name+'.json'),rec)
    print(name,price,rec['nq'],both,peak(),flush=True)
    return rec
if __name__=='__main__':
    allc=[circuit(raw(k)) for k in range(15)]
    w=words()
    seed=155148
    got,layout,cost=c.recover_words_from_circuits(allc,num_vectors=1473,num_angles=75,shots_per_address=64,seed=seed)
    assert np.array_equal(got,w) and cost==7192
    print('baseline',cost,peak(),flush=True)
    with zipfile.ZipFile(zpath) as z:
        info=dict(zip_sha256=sha(zpath.read_bytes()),npz_sha256=sha(z.read('submission.npz')),words_sha256=sha(w.tobytes()),V=1473,seed=seed,shots_each_direction=1473*64,shots_per_address=64,errors=0,ccx_both=cost,loaders=c.circuit_costs(allc),kmb_sha256=[sha(raw(k)) for k in range(15)],kickmix_sha256=sha(Path(km.__file__).read_bytes()),circuits_sha256=sha(Path(c.__file__).read_bytes()),kmb77_sha256=sha(Path(kmb77.__file__).read_bytes()))
    np.save('angles.npy',got.astype('uint8'),allow_pickle=False)
    save('baseline.json',info)
    del allc
    run('inherited_B1',raw(1),1,1473,270,'original #148 cache89')


