# SPDX-License-Identifier: Apache-2.0
"""Physical diagnostic for full word tables. Chemistry is a separate raw receipt."""
from compile47 import best,contract,ROOT,gc,np
from verify47 import serialize,chunks
from audit129 import check,verify
from base import sha,save,load,peak,circ
import gl11_ops as gl
import sys,shutil
from engines import leader
import stream121
def shear(z,k,r):
    rng=np.random.default_rng(13000+k)
    M,_=gl.sample_block_triangular(rng,allow_B=False)
    if r<=16:M[1:3,4:]=0
    # Leave the partially filled terminal bank pointwise fixed.
    a=len(z)//16*16
    c=int(gl.apply_affine_vec(M,0,np.array([a]))[0])^a
    perm=gl.apply_affine_vec(M,c,np.arange(len(z)))
    assert np.array_equal(np.sort(perm),np.arange(len(z)))
    data=np.empty_like(z)
    data[perm]=z
    return data,gl.synthesize_affine_ops(M,c)
def single(folder,k,x,y):
    z=x^y
    path=folder/f'angle_k_{k}.kmb'
    key=sha(z.tobytes())
    rec=folder/f'loader_{k}.json'
    if path.exists() and rec.exists() and load(rec)['delta']==key:
        check(path,x,y,True)
        return load(rec)
    m=contract(z);r=len(m[1]);L=m[-1]
    prices={};errors={};winner=None
    for use_gl in (False,True):
        v,ops=shear(z,k,r) if use_gl else (z,[])
        engines=['stream47'] if r<25 else ['stream47','leader112']
        if not use_gl and r>=25:engines.append('stream121')
        for engine in engines:
            name=engine+('_GL125' if use_gl else '')
            candidate=folder/f'trial_{k}.kmb'
            try:
                if engine=='stream47':em,info=best(v,'strict',124)
                elif engine=='stream121':em,info=stream121.leader(v,seed=121,speed=1,nseeds=1)
                else:em,info=leader(v,seed=112,speed=2,nseeds=1)
                raw=serialize(ops+list(em.ops)+ops[::-1],5)
                candidate.write_bytes(raw)
                alt=circ(candidate)
                assert alt.num_qubits<=128 and "Z_POW" not in str(alt)
                prices[name]=alt.operation_statistics().num_toffoli_like
                if winner is None or prices[name]<prices[winner]:
                    proof=check(candidate,x,y,True)
                    assert proof['ccx']==prices[name]
                    winner=name
                    path.write_bytes(raw)
                del em
            except (AssertionError,ValueError,TypeError,RuntimeError) as err:
                errors[name]=repr(err)
                prices.pop(name,None)
            finally:
                candidate.unlink(missing_ok=True)
                gc.collect()
    assert winner,errors
    result=dict(k=k,r=r,L=L,delta=key,prices=prices,selected=winner,ccx=prices[winner],failed=errors,peak=peak())
    save(rec,result)
    print(result,flush=True)
    return result
def main(name):
    src=ROOT/'exports'/f'{name}.npz'
    folder=ROOT/'compiled'/name
    folder.mkdir(exist_ok=True,parents=True)
    with np.load(src) as f:
        words=f['angle_words'].astype('u1')
        np.save(folder/'tree_edges.npy',f['tree_edges'])
    shutil.copyfile(src,folder/'submission.npz')
    meta=[single(folder,k,x,y) for k,x,y in chunks(words,5)]
    assert len(meta)==15
    verify(folder,words,True,meta)
if __name__=='__main__':
    if sys.argv[1]=='unit':
        name=sys.argv[2]; k0=int(sys.argv[3])
        with np.load(ROOT/'exports'/f'{name}.npz') as z:q=z['angle_words'].astype('u1')
        for k,x,y in chunks(q,5):
            if k==k0:single(ROOT/'compiled'/name,k,x,y)
    else:
        for name in sys.argv[1:]:main(name)

