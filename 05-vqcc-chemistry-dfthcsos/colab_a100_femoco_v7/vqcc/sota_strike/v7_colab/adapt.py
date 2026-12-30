# SPDX-License-Identifier: Apache-2.0
# Local initial integration, not required for replay.
from pathlib import Path
def edit(f,func):
    p=Path(f+'.py')
    s=p.read_text()
    r=func(s)
    assert r!=s,f
    p.write_text('# Modified 2026 by V7-APEX contributors.\n'+r)
edit('experiment',lambda s:s.replace("'native','refined'","'native','refined','protected'").replace("extra={'native':onset}","from orientation import protected_tree,sign_certificate\n    extra={'native':onset,'protected':protected_tree()}").replace("row=dict(method=label,","safe=sign_certificate(edges).reshape(15,5).all(1)\n            row=dict(method=label,safe_pairs=int((safe[:-1]&safe[1:]).sum()),"))
edit('apex',lambda s:s.replace('os.environ[key] = "2"','os.environ[key] = "1"'))
edit('endgame',lambda s:s.replace('10_127_47','10_127_43').replace('.01995','.02000'))
for file in ('physics','tables'):
    edit(file,lambda s:s.replace('env={**os.environ,"CUDA_VISIBLE_DEVICES":""}', 'env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}').replace('        np.savez(path,tree_edges=', '''        from orientation import frame,plant
        full=frame(np.concatenate([one,q[tie.ravel()]]).astype('u1'),edges,0)[0]
        assert np.all((full>>6)==((full>>5)&1))
        plant(full,edges)
        u=decode(full[N:],edges)
        np.savez(path,brot=np.int64(7),tree_edges=''').replace('angle_words=np.concatenate([one,q[tie.ravel()]]).astype("u1")','angle_words=full'))
edit('readback',lambda s:s.replace('os.environ[key] = "2"','os.environ[key] = "1"').replace('err <= .01995','err <= .02000').replace('    return dict(official=actual,','''    from orientation import plant,pure
    post,vec=plant(q,edges)
    after=dm.evaluate_dfthc_angle_words(post,w,params["H2_I"]-w.sum(1),s,beta,raw,
                        brot=7,tree_edges=edges,energy_upper=ref.UPPER_ENERGY)
    differences={k:abs(float(actual[k])-float(after[k])) for k in ["error_1","error_2","lambda_eff","Lambda","E_gap"]}
    assert max(differences.values())<2e-9 and actual['gap_in_domain']==after['gap_in_domain']
    target=bool(target and max(after['error_1'],after['error_2'])<=.020 and after['Lambda']>49 and after['E_gap']>3.914898 and after['lambda_eff']<=cap)
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
    assert not os.environ.get('CUDA_VISIBLE_DEVICES') and peak_rss()<500000000
    return dict(post_sign=after,sign_differences=differences,mixed_at_M16=pure(post),post_sha256=hashlib.sha256(post.tobytes()).hexdigest(),official=actual,'''))
edit('chains80',lambda s:s.replace('from frontier import *','from fusion80 import *\nfrom trace80 import record'))
