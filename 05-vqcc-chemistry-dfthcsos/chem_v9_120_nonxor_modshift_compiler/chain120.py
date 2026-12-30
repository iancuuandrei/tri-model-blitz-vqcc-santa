# SPDX-License-Identifier: Apache-2.0
"""Unmodified local Google recovery and score routines. No full chemistry evaluation."""
from audit120 import *
from types import SimpleNamespace
import dfthcsos.verify as verify
SHAPES={1473:(11,127,37),1501:(15,95,29),1588:(24,63,24)}
ANCHOR=json.loads((P100/'verify_logs/salt0.json').read_text())
def inputs(A):
    return SimpleNamespace(num_orbitals=76,w=SimpleNamespace(shape=SHAPES[A]))
def resources(A,group,total):
    facts=verify.resource_costs(inputs(A),group,7,total)
    assert facts['angles_within_cap'] and facts['angles_qubits']<=128
    return facts,verify.score_from_metrics(ANCHOR['metrics'],facts)
def recover(label,paths,w):
    out=ROOT/label
    out.mkdir(exist_ok=True,parents=True)
    family=c.load_circuits(paths)
    assert c.recover_words_from_circuits is verify.recover_words_from_circuits
    A=len(w)
    static=c.circuit_costs(family)
    assert len(static)==15 and max(z['num_qubits'] for z in static)<=128
    checks=[]
    file_ids=[sha(Path(p).read_bytes()) for p in paths]
    if A==1473:
        p=P100/'release/submission.npz'
        edges=verify.load_tree_edges(p,None)
        fingerprint=c.submission_sha256(family,p,edges)
        old=c.submission_sha256(c.load_circuits(P100/'release'),p,edges)
        assert old==ANCHOR['submission_sha256']
    else:
        fingerprint=sha(b''.join(bytes.fromhex(h) for h in file_ids))
        old=None
    for i,n in enumerate([12]*5+[4]):
        salt=f'120-{label}-{i}'
        seed=c.initial_seed(fingerprint,salt)
        check=out/f'official_{i}.json'
        if check.exists():
            row=json.loads(check.read_text())
            assert row['seed']==seed and row['recovered_sha256']==digest(w) and row['shots_per_address']==n
        else:
            t=time.monotonic()
            actual,layout,total=c.recover_words_from_circuits(family,num_vectors=A,num_angles=75,shots_per_address=n,seed=seed)
            assert np.array_equal(actual,w) and layout.brot==7 and layout.batch_size==5
            assert total==2*sum(x['max_magic'] for x in static)
            row=dict(seed=seed,shots_per_address=n,shots=A*n,forward_reverse_CCX=total,
                     recovered_sha256=digest(actual),peak_bytes=peak(),peak_commit=peak_commit(),elapsed=time.monotonic()-t)
            dump(check,row)
        checks.append(row)
        print(label,i,row['forward_reverse_CCX'],peak(),peak_commit(),flush=True)
    assert sum(z['shots'] for z in checks)==A*64
    facts,score=resources(A,family,checks[0]['forward_reverse_CCX'])
    result=dict(label=label,verification='official recover_words_from_circuits, six independent complete family calls',
        shots_per_address=64,shots_each_direction=64*A,registers=dict(selection=11,word_bits=7,lanes=5),
        recovered_words_sha256=digest(w),paths=list(map(str,paths)),kmb_sha256=file_ids,static=static,chunks=checks,
        resources=facts,projected_score=score,score_assumption='Astra 100 archived metrics held fixed',
        original_submission_sha256=old,submission_sha256=fingerprint if A==1473 else None,
        synthetic_seed_material=fingerprint if A!=1473 else None,peak_bytes=peak(),peak_commit=peak_commit())
    dump(out/'chain.json',result)
    print(label,facts['angles_toffoli_per_pass'],score,flush=True)
def build():
    from matrix120 import core_fixture,alpha,compile_transition,shift,donor
    A=1501
    path=ROOT/'shared64'
    path.mkdir(exist_ok=True)
    a=alpha(A,3,'affine')
    bases=[]
    words=[]
    y=np.zeros((A,5),dtype='u1')
    B=y.copy()
    os.environ['COUNT_LIVE']='0'
    for k in range(15):
        p=path/f'angle_k_{k}.kmb'
        rec=p.with_suffix('.json')
        if rec.exists() and p.exists() and (path/f'batch_{k}.npy').exists():
            row=json.loads(rec.read_text())
            assert row['sha256']==sha(p.read_bytes()) and row['prev_sha256']==digest(y)
            B=np.load(path/f'batch_{k}.npy')
            y=shift(B,a,3)
            assert row['next_sha256']==digest(y)
        else:
            ops,u,v,src=core_fixture(A,64,16,offset=113*k)
            B=B^u^v
            x,y=y,shift(B,a,3)
            chain,detail=compile_transition(ops,a,a,3,first=k==0)
            raw=kc.encode_kmb(chain)
            row=save(p,raw,x,y,'conjugate',12300+k,source=src,components=detail,k=k)
            np.save(path/f'batch_{k}.npy',B)
            assert row['random_z_word_bit_errors']>0
        assert np.array_equal(B[:76],y[:76])
        bases.append(B)
        words.append(y)
    w=np.concatenate(words,axis=1)
    assert len(set(map(digest,words)))==15
    assert len(set(map(digest,[words[i]^words[i-1] if i else words[i] for i in range(15)])))==15
    np.savez(path/'tables.npz',words=w,bases=np.concatenate(bases,axis=1),alpha=a)
    print('built',peak(),peak_commit(),flush=True)
def replay(name):
    if name=='champion':
        recs=[json.loads(Path(f'champion/trace_{k}.json').read_text())['receipt'] for k in range(15)]
        paths=[ROOT/r['path'] for r in recs]
        assert all(sha(p.read_bytes())==r['sha256'] for p,r in zip(paths,recs))
        recover('champion',paths,champion())
    else:
        with np.load(ROOT/name/'tables.npz') as z:w=z['words']
        recover(name,[ROOT/name/f'angle_k_{k}.kmb' for k in range(15)],w)
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:replay(sys.argv[1])
