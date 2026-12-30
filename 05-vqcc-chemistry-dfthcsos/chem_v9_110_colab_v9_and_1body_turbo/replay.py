# SPDX-License-Identifier: Apache-2.0
"""Replay packed chemistry with unmodified verifier. No external data or verifier patches."""
from guard import peak
import sys
from pathlib import Path
official_path=Path(__file__).resolve().parents[2]/'data/official/verifiers/dfthcsos/scoreinfra'
sys.path.insert(0,str(official_path))
import dfthc_math as dm
from common import sha
from pathlib import Path
from lambda_floor_polish import context,ROOT,read,full,pack,I,J,SCALE
from joint_tree_1body import banks,check,chart,fit,validate,layout
from schur_fast import derivatives,schur_numpy
from dual import check as dual_check
from lambda_floor_polish import factors
import numpy as np,sys,json
assert sha(dm.__file__)=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
assert sha(ROOT/'M.npy')==json.loads((ROOT/'inputs.json').read_text())['packed_sha256']
names=['60','100','15_95_29','24_63_24']
ne=113
upper=-22140.27335
base,g0=context()
with np.load(ROOT/'checkpoints/100.npz') as z:
    S=dm.symmetric_from_lower(z['Hsym_lower'],76).astype(float)
    beta=float(z['H1_I'])-.5*np.trace(S)
ecore=upper+ne*beta-g0
h=base+.5*ne*S-beta*np.eye(76)
def reference():
    file=Path('replay_tei.npy')
    if not file.exists():
        # Undo packed congruence and symmetry shift. Build a local scratch
        # mapping so the independent verifier can run under the RSS cap.
        M=np.load(ROOT/'M.npy',mmap_mode='r')
        arr=np.lib.format.open_memmap('replay_tmp.npy',mode='w+',dtype=float,shape=(76,)*4)
        diag=np.arange(76)
        for i in range(0,len(I),32):
            r=slice(i,i+32)
            x=full(M[r]/SCALE[r,None])
            x-=.5*(I[r]==J[r])[:,None,None]*S
            x[:,diag,diag]-=.5*S[I[r],J[r],None]
            arr[I[r],J[r]]=x
            arr[J[r],I[r]]=x
        arr.flush()
        del M,arr
        Path('replay_tmp.npy').replace(file)
    tei=np.load(file,mmap_mode='r')
    oei=h+.5*np.einsum('prrq->pq',tei)
    assert np.max(abs(oei-.5*np.einsum('prrq->pq',tei)-h))<1e-13
    return dict(tei=tei,oei=oei,ecore=ecore,electrons=ne)
def original(path):
    data,u,w,o,one=read(path)
    if one is not None:
        allu=dm.reconstruct_u_vectors(data['angle_words']/64,data['tree_edges'])
        assert np.max(abs(allu[76:]-u.reshape(-1,76)))<1e-12
        u=allu[76:].reshape(u.shape);one=allu[:76]
    return data,u,w,o,one
def args(u,w,o):
    x=dm.reconstruct_x(u/np.linalg.norm(u,axis=2,keepdims=True),w)
    x=np.tril(x)+np.tril(x,-1).swapaxes(2,3)
    return (h,S,beta,ne,o,x)
def replay(name,ref):
    scores={}
    for folder,label in [(ROOT/'checkpoints','before'),(Path('polish'),'after')]:
        path=folder/(name+'.npz')
        data,u,w,o,one=original(path)
        if one is not None:
            res=dm.evaluate_dfthc_angle_words(data['angle_words'],w,o,S,beta,ref,
                        tree_edges=data['tree_edges'],brot=7,energy_upper=upper)
        else:
            one=np.linalg.eigh(dm.build_h1_prime(*args(u,w,o)))[1].T
            res=dm.evaluate_dfthc_vectors(np.vstack((one,u.reshape(-1,76))),w,o,S,beta,ref,energy_upper=upper)
        assert res['gap_in_domain'] and res['E_gap']>3.914898
        rec=json.loads(Path('polish',name+'.json').read_text())['before' if label=='before' else 'offset_1']
        assert abs(rec['lambda_eff']-res['lambda_eff'])<1e-8
        res.update(sha256=sha(path),peak=peak())
        scores[label]=res
        print(name,label,res,flush=True)
    scores['reduction']=scores['before']['lambda_eff']-scores['after']['lambda_eff']
    assert scores['reduction']>=0 and abs(scores['before']['error_2']-scores['after']['error_2'])<1e-10
    return scores
def evaluate_one(data,u,w,x,path):
    with np.load(path) as z:
        q,e,o,car,lev=(z[k] for k in ('words','edges','native_offset','carrier','levels'))
    validate(e)
    audit=check(q,lev,car)
    assert np.array_equal(car,banks(76))
    rows=dm.reconstruct_u_vectors(q/64,e)
    rows=rows/np.linalg.norm(rows,axis=1,keepdims=True)
    inputs=(h,S,beta,ne,o,x)
    v=np.linalg.eigvalsh(dm.build_h1_prime(*inputs))
    e1=1000*dm.h1_thc_reconstruction_error(rows,*inputs)
    lam=abs(v).sum()+dm.lambda_h2(w,o)
    sos=ecore-ne*beta-(abs(v).sum()-v.sum())-.5*np.sum(o**2)
    gap=upper-sos
    eff=np.sqrt(gap*(2*lam-gap))
    exact=dm._exact_lambda_eff(v,w,o,beta,ecore,ne,upper)
    assert gap>3.914898 and abs(eff-exact)<1e-8
    rec=json.loads(path.with_suffix('.json').read_text())
    assert abs(e1-rec['e1_mHa'])<1e-7 and abs(eff-rec['lambda_eff'])<1e-8
    return dict(e1_mHa=float(e1),Lambda=float(lam),E_gap=float(gap),lambda_eff=float(eff),decimal=float(exact),
                sha256=sha(path),levels=lev.tolist(),relations=int(5*lev.sum()),rotated_pairs=len(rec.get('rotations',[])),**audit)
def recheck(name):
    data,u,w,o,one=original(Path('polish')/(name+'.npz'))
    dual=dual_check(np.load('polish/'+name+'_dual.npy'),factors(u,w),base,g0)
    d=dict(dual=dual,matched={},historical={})
    x=args(u,w,o)[-1]
    for path in sorted(Path('sweep').glob(name+'_*.npz')):
        key=path.stem[len(name)+1:]
        d['matched'][key]=evaluate_one(data,u,w,x,path)
    assert len(d['matched'])==24
    del x
    if name in ['60','100']:
        data,u,w,o,one=original(ROOT/'checkpoints'/(name+'.npz'))
        x=args(u,w,o)[-1]
        for k in (20,40,70):
            path=ROOT.parent.parent/'chem_v9_104_schur_residue_forge'/f'one_{name}_7_{k}.npz'
            d['historical'][k]=evaluate_one(data,u,w,x,path)
    print('one',name,peak(),flush=True)
    return d
def negative(name,ref):
    # Joint physical snap without refitting. Exact Schur pricing for each group.
    data,u,w,_,_=original(Path('polish')/(name+'.npz'))
    with np.load(Path('sweep')/(name+'_joint_mod2_40.npz')) as z:
        q,e,o,lev=(z[key] for key in ('words','edges','native_offset','levels'))
    car=banks(76+np.prod(w.shape[:2]))
    values=[]
    for group,g in zip(u,w):
        v,du=derivatives(group,e)
        values.append(schur_numpy(v,g,du).clip(min=0))
    x,_,mid=chart(u.reshape(-1,76),e,car[76:])
    two=fit(x,np.vstack(values),mid,lev)[0]
    table=np.vstack((q,two)).astype(np.uint8)
    audit=check(table,lev,car)
    out=Path('sweep')/('negative_'+name+'.npz')
    np.savez(out,angle_words=table,tree_edges=e,W=w,H2_I=o+w.sum(1),levels=lev,brot=7)
    result=dm.evaluate_dfthc_angle_words(table,w,o,S,beta,ref,tree_edges=e,brot=7,energy_upper=upper)
    print(name,'negative',result,peak(),flush=True)
    return dict(**result,**audit,sha256=sha(out))
if __name__=='__main__':
    for action in sys.argv[1:]:
        dest=Path(action+'.json')
        scores={}
        if action!='one':ref=reference()
        for name in names:
            scores[name]=recheck(name) if action=='one' else (negative(name,ref) if action=='negative' else replay(name,ref))
            dest.write_text(json.dumps(scores,indent=2,allow_nan=False))
