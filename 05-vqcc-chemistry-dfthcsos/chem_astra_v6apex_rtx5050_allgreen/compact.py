# SPDX-License-Identifier: Apache-2.0
"""A fixed-size 3+8 decomposition for ordinary transitions only.
Select a 16-dimensional subspace of the measured nullspace. For each of
the 2,667 planes in seven binary dimensions, solve 32 scalar linear
conditions on its 30-bit output selector. Keep at most two selectors per
plane. Greedy independent pairs, eight restarts. No beam and no circuits.
"""
import numpy as np
from pathlib import Path
import sys,json,time
from schedule import (_gf2_nullspace,_gf2_solve_mat,plant_sign_gauge,compile_batch_61)
from scoreboard import mixed,pivots
from paired import bounded
from readback import HERE,digest
from orientation import controls,SEED
from physics import savejson
from working_set import peak_rss
def null30(rows):
    basis=[0]*30
    for v in rows:
        while v:
            k=v.bit_length()-1
            if basis[k]:v^=basis[k]
            else:
                basis[k]=v
                break
    out=[]
    for j in range(30):
        if basis[j]:continue
        v=1<<j
        for k in range(j+1,30):
            if (v&basis[k]).bit_count()%2:v|=1<<k
        out.append(v)
        if len(out)==2:break
    return out
def plane_basis(B,a):
    while a:
        i=a.bit_length()-1
        if B[i]:a^=B[i]
        else:
            B[i]=a
            return i
    return -1
def tensor(s,y):
    return sum(s<<(j*30) for j in range(7) if y>>j&1)
def fixed(d,seed):
    assert d.shape==(1473,30)
    width=len(pivots(mixed(d,16))[0])
    if width<30:return bounded(d)
    m=mixed(d,8)[:1472].reshape(184,8,30)[1:,1:].reshape(183,210)
    N=_gf2_nullspace(m)
    rng=np.random.default_rng(seed)
    bits=(np.arange(128,dtype='u1')[:,None]>>np.arange(7,dtype='u1'))&1
    for turn in range(4):
        perm=rng.permutation(len(N))[:16]
        D=N[perm].copy()
        for v in N[np.setdiff1d(np.arange(len(N)),perm)]:
            D^=v*rng.integers(2,size=(16,1),dtype='u1')
        masks=(D.reshape(16,7,30).transpose(1,0,2)@(1<<np.arange(30))).tolist()
        M=[]
        for i in range(128):
            a=[0]*16
            for j in range(7):
                if i>>j&1:a=[x^y for x,y in zip(a,masks[j])]
            M.append(a)
        options=[];planes=0
        for y in range(1,128):
            for z in range(y+1,128):
                if y^z<=z:continue
                planes+=1
                for s in null30(M[y]+M[z]):
                    options.append((s,y,z,tensor(s,y),tensor(s,z)))
        assert planes==2667 and len(options)<=5334
        for it in range(8):
            use=[];B=[0]*210
            for idx in rng.permutation(len(options)):
                s,y,z,x1,x2=options[idx]
                k=plane_basis(B,x1)
                if k<0:continue
                if plane_basis(B,x2)<0:
                    B[k]=0
                    continue
                use.append((s,y,z))
                if len(use)==97:break
            if len(use)<97:continue
            base=np.zeros((210,194),'u1')
            for j,(s,y,z) in enumerate(use):
                base[:,2*j:2*j+2]=(bits[[y,z],:,None]*((s>>np.arange(30))&1)).reshape(2,210).T
            assert not ((D@base)&1).any()
            U=_gf2_solve_mat(base,m.T)
            assert np.array_equal((base@U)&1,m.T)
            pack=lambda v:2*int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
            return [(s,y,z,pack(U[2*i]),pack(U[2*i+1])) for i,(s,y,z) in enumerate(use)],16
    return bounded(d)
def count(path,tries):
    v=json.loads(path.with_suffix('.widths.json').read_text())
    assert digest(path)==v['sha256']
    with np.load(path,allow_pickle=False) as z:
        q=z['angle_words'];tree=z['tree_edges']
    g=controls(len(q))
    assert g==v['gauge']
    a=plant_sign_gauge(q,tree,5,g)[0]
    rows=[]
    for k in range(15):
        if k in v['followers']:continue
        x=a[:,k*5:k*5+5].copy()
        if k:x^=a[:,k*5-5:k*5]
        d=((x[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(a),30)
        trials=[]
        for it in range(tries):
            seed=SEED+it*409
            data=fixed(d,seed+7919*k)
            print(k,it,'W',len(data[0]),flush=True)
            result=compile_batch_61(a,k,g,[],seed=seed,n_threads=1,pairs_cached=data)
            assert result['peak_width']<=128 and result['truth_replayed'] and result['phase_witnesses_replayed']
            trials.append(dict(result,attempt=it,seed=seed))
            print(k,it,'ccx',result['ccx'],flush=True)
        rows.append(min(trials,key=lambda item:item['ccx']))
    out=dict(sha256=digest(path),gauge=g,mode='ordinary-only count replay, 16 checks, fixed plane cap',
        trials=tries,followers_not_counted=v['followers'],batches=rows,total=sum(r['ccx'] for r in rows),
        peak_rss=peak_rss())
    savejson(path.with_suffix('.ordinary.json'),out)
    print(path.name,out['total'],out['peak_rss'],flush=True)
if __name__=='__main__':
    count((HERE/sys.argv[1]).resolve(),int(sys.argv[2]))
