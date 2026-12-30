# SPDX-License-Identifier: Apache-2.0
from start import *
from prices import compute,read
from dfthcsos.verify import passes_accuracy
from mapping import address
sys.path.insert(0,str(w))
from sanity import run
from dfthcsos.scoreinfra import reference as ref,circuits as cir
from dfthcsos import verify as dfv
from raw156 import raw_check
import hashlib
def collect():
    run();compute()
    rec={};ev=np.load('chem/ev.npy')
    for p in sorted(Path('chem').glob('A_*.json')):
        k,r,b0,c0=map(int,p.stem.split('_')[1:])
        files=[p]+sorted(p.parent.glob('cont_'+p.stem[2:]+'_*.json'))
        q=files[-1]
        sub=read(q);design=sub['design']
        ids,ops=address(k,76+r*b0)
        idx=ids[76:].reshape(r,b0)
        assert not any(design['group_collisions']) and design['H1_count']==76
        with np.load(q.with_suffix('.npz')) as z:
            assert np.array_equal(idx,z['ix']) and np.array_equal(z['H'],ids[:76])
            assert max(abs((z['D']**2).sum(1)-1))<1e-10
        counts=np.zeros((k,k),bool)
        for group in idx:counts[np.ix_(group,group)]=True
        design['off_diagonal_pair_coverage']=float(np.triu(counts,k=1).sum()*2/(k*(k-1)))
        design['rank_floor_mHa']=float(1e3*np.linalg.norm(ev[:-min(r*c0,k)]))
        design['M_columns']=[int(ids[1<<i]) for i in range(11)]
        rec[p.stem]=dict(shape=[r,b0,c0],K=k,design=design,metrics=sub['metrics'],fit_file=str(q),checkpoint=g.sha256_file(q.with_suffix('.npz')),runs=[dict(name=i.stem,n_evals=len(read(i)['history']),metrics=read(i)['metrics']) for i in files])
    controls={};B={};C={};follow={}
    for p in sorted(Path('chem').glob('*.raw.json')):
        name=p.name[:-9];z=read(p)
        assert z['chemistry_pass']==passes_accuracy(z['metrics']) and g.sha256_file('chem/'+name+'.npz')==z['sha256']
        m=z['metrics'];table=controls if name.startswith('base') else B if name.startswith('B_') else C if name.startswith('C_') else follow
        result=dict(sha256=z['sha256'],raw=str(p),passed=z['chemistry_pass'],e1_mHa=1000*m['error_1'],e2_mHa=1000*m['error_2'],metrics=m)
        if table is not controls:
            x=read('chem/'+name+'.json')
            for k0 in ['error_1','error_2','lambda_eff']:assert abs(x['post'][k0]-m[k0])<1e-8
            if 'loss' in x:result.update(assignment_cost=x['loss'],Y_drift=x['Y_drift'])
        table[name]=result
    assert (len(controls),len(rec),len(B),len(C),len(follow))==(2,12,16,18,24)
    assert all(r['passed'] for r in controls.values())
    prev=w.parent/'chem_v10_158_cpu_waterfill_interleaved_planted_sub225m/chem_strike_v158.json'
    c156=old/'chem'
    paths=dict(raw_check=raw_check.__file__,verifier=dfv.__file__,circuits=cir.__file__,FCIDUMP=ref.PACKAGED_FCIDUMP,fixed=ref.PACKAGED_FIXED_SHIFTS,target=F/'M.npy',context=F/'context.npz',initial=c156/'relax_12_111_35.npz',previous158=prev)
    sources={k:dict(path=str(v),sha256=g.sha256_file(v)) for k,v in paths.items()}
    for n in ('37','35'):
        assert g.sha256_file(c156/f'base_11_127_{n}.npz')==controls[f'base_11_127_{n}']['sha256']
    obj=dict(sources=sources,versions=dict(A=rec,B=B,C=C,C_repaired=follow),raw_controls=controls,checks=read('checks.json'),best158=read(prev)['summary']['best'],raw_continuous=read('continuous_raw.json'),rank_references={k:read(f'chem/ref_{k}.json') for k in (256,512)},psd_floor_mHa={k:1e3*np.linalg.norm(ev[:-k]) for k in (128,256,512,768,1024)})
    g.safe_dump_json('chem_gl11_v160.json',obj)
    print('raw OK',len(follow),len(C),len(B),'passed',sum(r['passed'] for r in follow.values()),'peak',cap())
    for k0,tbl in [('B',B),('C',C),('refined',follow)]:
        print(k0,sorted([(max(v['e1_mHa'],v['e2_mHa']),k) for k,v in tbl.items()])[:3])
if __name__=='__main__':collect()


