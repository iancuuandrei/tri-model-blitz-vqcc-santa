# SPDX-License-Identifier: Apache-2.0
from extra169 import *
def build():
    w=joined()
    orig,fac,_=load_candidate_input(Z)
    tree=fac['tree_edges']
    dead=compute_givens_deadmask(orig,tree)
    assert np.array_equal(dead,compute_givens_deadmask(w,tree)) and not ((w!=orig)&~dead).any()
    assert not np.any(((w^orig)^((w^orig)>>1))&32)
    def norm(w):
        u=dm.reconstruct_u_vectors(w.astype(float)/64.,tree)
        return u/np.linalg.norm(u,axis=1,keepdims=True)
    u=norm(w)
    diff=float(abs(u-norm(orig)).max())
    assert diff<1e-14
    fac['angle_words']=w
    fac['U']=u[76:].reshape(*fac['W'].shape[:2],76)
    root=Path('release')
    root.mkdir(exist_ok=True)
    sub=root/'submission.npz'
    np.savez(sub,**fac)
    np.save(root/'tree_edges.npy',tree)
    paths=[];rec=[]
    for k in range(15):
        cand=[]
        for p in Path('bench').glob(f'*_B{k}.json'):
            tags=np.load(p.with_suffix('.npz'))
            if not all(np.array_equal(a,b) for a,b in zip(pair(w,k),[tags['prev'],tags['nxt']])):continue
            v=json.loads(p.read_text())['verify']
            assert v['verified'] and v['sha256']==g.sha256_file(p.with_suffix('.kmb'))
            assert v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=11 and v['qubits']<=128 and not any(v[t] for t in ('z_pow','selection_errors','word_errors','scratch_errors','phase_errors'))
            cand.append((v['expected_one_way'],p.stem,v))
        val,nm,v=min(cand)
        print(k,val,nm,flush=True)
        dst=root/f'angle_k_{k}.kmb'
        dst.write_bytes((Path('bench')/(nm+'.kmb')).read_bytes())
        rec.append(dict(k=k,source=nm,verify=v))
        paths.append(dst)
    cost=sum(a['verify']['expected_one_way'] for a in rec)
    assert cost==3585
    sha=emit_deterministic_zip(Path('best.zip'),sub,root/'tree_edges.npy',paths)
    result=dict(original=g.sha256_file(Z),sha256=sha,changed=int((w!=orig).sum()),dead=int(dead.sum()),max_U_diff=diff,loaders=rec,cost=cost)
    g.safe_dump_json('candidate.json',result)
    print(sha,diff,result['changed'],flush=True)
    with zipfile.ZipFile('best.zip') as z:z.extractall('extracted')
    ver=run_official_windows_verifier_subprocess(Path('extracted').resolve(),shots_per_address=64,salt='v169-extracted-certification')
    g.safe_dump_json('official.json',ver)
    print(ver,flush=True)
    assert ver['status']=='PASS'
    Path('SHA256SUMS.txt').write_text(''.join(f'{g.sha256_file(p)}  {p.as_posix()}\n' for p in [Path('best.zip'),*sorted(Path('extracted').glob('*'))]))
if __name__=='__main__':build()
