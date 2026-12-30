# SPDX-License-Identifier: Apache-2.0
"""Rewrap #160 k10 fixtures and verify complete synthetic ANGLES trajectories."""
from cpu165 import *
import types,gc,time
S=ROOT.parent
A160=S/'chem_v10_160_cpu_gl11_dict_sub190m_breakthrough'
V136=S/'chem_v10_136_neon_l15_zero_carrier_b0_1588_compiler'
KICKMIX_DIR=Path(r'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km')
official_dir=S.parent/'data/official/verifiers'
sys.path[:0]=list(map(str,[KICKMIX_DIR,official_dir,V136]))
guard=types.ModuleType('guard136')
guard.WORK_DIR=ROOT
guard.peak_rss_bytes=lambda:memory()['peak_rss_bytes']
guard.sha256_bytes=sha
guard.setup_apache_paths=lambda:None
sys.modules['guard136']=guard
import verify136 as v
from dfthcsos.scoreinfra import circuits as official
from dfthcsos.verify import resource_costs,SpinFreeData_V1
assert Path(official.__file__).is_relative_to(official_dir)
assert Path(v.km.__file__).is_relative_to(KICKMIX_DIR)
dest=ROOT/'kmb'
dest.mkdir(exist_ok=True)
def source():
    proof=json.loads((A160/'proofs/k10_A1406.json').read_text())
    for d in proof['details']:
        name=d['key']
        raw=(A160/'kmb'/(name+'.kmb')).read_bytes()
        assert sha(raw)==d['sha256']
        nq,ops=v.decode_kmb(raw)
        pre=[('CX',j,i) for j,i in d['extra']['pre']]
        assert ops[:len(pre)]==pre and ops[-len(pre):]==pre[::-1]
        inner=ops[len(pre):-len(pre)]
        assert not any(10 in (o[1:-1] if o[0] in ('HMR','CZ','Z','NEG') else o[1:]) for o in inner)
        with np.load(A160/'fixtures'/(name+'.npz'),allow_pickle=False) as z:
            delta=z['prev'][:1024]^z['nxt'][:1024]
        yield name,d['sha256'],inner,delta
def one(r,b,c,mask):
    A=76+r*b
    ops=[('CX',10,i) for i in reversed(range(10)) if mask>>i&1]
    sel=np.arange(2048)
    for _,j,i in ops:sel^=((sel>>j)&1)<<i
    assert np.array_equal(np.sort(sel),np.arange(2048))
    ids=sel[:A]%1024
    assert np.array_equal(ids,np.minimum(np.arange(A),np.arange(A)^mask))
    assert min(ids[76:])>=76 and len(np.unique(ids))==1024
    assert np.all(np.diff(np.sort(ids[76:].reshape(r,b))))
    parts=[];deltas=[];sources=[]
    for i,(name,h,inner,delta) in enumerate(source()):
        raw=v.serialize_ops(ops+inner+ops[::-1])
        path=dest/f'A{A}_{i}.kmb'
        path.write_bytes(raw)
        assert v.decode_kmb(raw)[1]==ops+inner+ops[::-1]
        parts.append(path.read_bytes());deltas.append(delta)
        sources.append(dict(name=name,source_sha256=h,wrapped=path.name,wrapped_sha256=sha(raw)))
    out=dict(A=A,shape=[r,b,c],mask=mask,pre=ops,post=ops[::-1],wrapper_ccx=0,
             h1_h2_collisions=0,sources=sources)
    for kind,sequence in [('dense',[0]+[1]*14),('followers',[0,1,1,1,2]+[4]*10)]:
        # Repeated reversible transitions are deliberate. This is a circuit fixture, not a trained table.
        table=np.bitwise_xor.accumulate(np.stack([deltas[j] for j in sequence]),axis=0)
        dictionary=np.hstack(table)
        words=dictionary[ids]
        np.savez(dest/f'A{A}_{kind}.npz',words=dictionary,ids=ids,sequence=sequence)
        family=[parts[j] for j in sequence]
        res=v.verify_family_64shot(family,words,salt_prefix=f'165-{A}-{kind}',repeats=8)
        assert res['verified'] and sum(z['repeats'] for z in res['batches'])==64
        assert not any(res[k] for k in ('total_ccz_if','word_errors','phase_errors','scratch_errors','selection_errors','z_pow'))
        ccx=sum(row['ccx'] for row in res['records'])
        assert all(m['toffoli_both']==2*ccx for m in res['batches'])
        circs=[v._circuit_from_kmb_bytes(x) for x in family]
        resrc=resource_costs(types.SimpleNamespace(w=np.empty((r,b,c)),num_orbitals=76),circs,7,2*ccx)
        g=SpinFreeData_V1(N=76,R=r,B=b,C=c,chi=10,beta=7)
        nl=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
        assert resrc['angles_qubits']<=128 and nl==resrc['heuristic_toffoli'] and resrc['toffoli']==nl+2*ccx
        if r==14:assert nl==5554
        score=resrc['toffoli']*resrc['qubits']*46.94
        out[kind]=dict(sequence=sequence,exact_gather=True,ccx_pass=ccx,official=res,resources=resrc,
                       T_nl=nl,assumed_lambda_eff=46.94,projected_score=score)
        print(A,mask,kind,ccx,nl,resrc['qubits'],score,memory(),flush=True)
        del circs;gc.collect()
    return out
if __name__=='__main__':
    data=dict(scope='Synthetic car5 circuit fixtures. Scores PROJECTED only, no chemistry claim.',
              verifier=str(official.__file__),verifier_sha256=sha(Path(official.__file__).read_bytes()),
              kickmix=str(v.km.__file__),support_sha256=sha(Path(v.__file__).read_bytes()),layouts=[])
    for args in [(13,127,32,1856),(14,95,29,1464)]:
        data['layouts'].append(one(*args))
        data['memory']=memory()
        (ROOT/'kickmix_verify_gl_wrappers.json').write_text(json.dumps(data,indent=2)+'\n')

