# SPDX-License-Identifier: Apache-2.0
"""Package a verified directory. Refuse any discrepancy with the official digest."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import hashlib,json,math,sys
import numpy as np

HERE=Path(__file__).resolve().parent
OFF=HERE.parents[1]/'data'/'official'
BENCH=OFF/'verifiers'/'dfthcsos'
BASELINE=3355599588.3155365
PRIOR=2121827350.6162755
KEYS=('U','W','H2_I','H1_I','Hsym_lower','tree_edges')

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(folder,n):
    files=[folder/f'angle_k_{i}.kmb' for i in range(n)]+[folder/'submission.npz']
    assert set(folder.iterdir())==set(files)
    d=hashlib.sha256()
    for f in files[:-1]:
        d.update(f.read_bytes())
    with ZipFile(files[-1]) as archive:
        assert set(archive.namelist())=={k+'.npy' for k in KEYS}
        for k in KEYS:d.update(archive.read(k+'.npy'))
    return d.hexdigest(),files
def verify_receipt(folder,receipt,log):
    assert receipt['status']=='PASS'
    assert receipt['verified_shots']==3976*64
    canonical,files=digest(folder,receipt['num_circuits'])
    assert canonical==receipt['submission_sha256']
    assert log['angles_toffoli']==receipt['resources']['angles_toffoli']
    assert 2*sum(i['CCX'] for i in log['batches'])==log['angles_toffoli']
    assert all(i['gates'].get('Z_POW',0)==0 and i['qubits']<=128 for i in log['batches'])
    m=receipt['metrics']
    assert m['error_1']<=.02 and m['error_2']<=.02 and m['Lambda']>49 and 3.914898<m['E_gap']<2*m['Lambda']
    assert math.isclose(receipt['score'],m['lambda_eff']*receipt['toffoli_count']*receipt['num_qubits'],rel_tol=1.e-14)
    with np.load(folder/'submission.npz') as data:
        shape=list(data['W'].shape)
    return dict(shape=shape,score=receipt['score'],speedup_over_sample=BASELINE/receipt['score'],
                speedup_over_prior=PRIOR/receipt['score'],submission_sha256=canonical,
                file_sha256={f.name:sha(f) for f in files},oracle=log['strategy'],
                phase_repair=log.get('phase_repair','half_products_52'),official=receipt)
def pack(folder,files):
    path=HERE/'dfthcsos_cliff.zip'
    with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(files):
            info=ZipInfo('dfthcsos/'+name,(2026,12,25,0,0,0))
            info.compress_type=ZIP_DEFLATED
            z.writestr(info,(folder/name).read_bytes())
    with ZipFile(path) as z:
        assert not z.testzip()
        assert set(z.namelist())=={'dfthcsos/'+k for k in files}
        for k,v in files.items():
            assert hashlib.sha256(z.read('dfthcsos/'+k)).hexdigest()==v
    return dict(file=path.name,sha256=sha(path),size=path.stat().st_size)
def main():
    assert Path.cwd().resolve()==HERE
    refs=['verify.py','SCORING_README.md','FeMoCo76o113e.fixed_shifts.npz','FeMoCo76o113e.fcidump',
          'scoreinfra/circuits.py','scoreinfra/reference.py','scoreinfra/dfthc_math.py','scoreinfra/costs_prepare.py']
    inputs={k:sha(BENCH/k) for k in refs}
    inputs['kickmix.so']=sha(OFF/'kickmix'/'kickmix.so')
    assert inputs['verify.py']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    assert inputs['FeMoCo76o113e.fcidump']=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
    assert inputs['FeMoCo76o113e.fixed_shifts.npz']=='7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87'
    candidates=[]
    for c,receipt,log in [(26,'verified.json','submission_cliff_circuits.json'),(24,'verified24.json','candidate24_circuits.json')]:
        if c==24 and '--control-only' in sys.argv:continue
        rec=read(receipt)
        folders=[HERE/f'candidate{c}',HERE/'submission_cliff']
        match=next(f for f in folders if f.exists() and digest(f,rec['num_circuits'])[0]==rec['submission_sha256'])
        item=verify_receipt(match,rec,read(log))
        item['receipt']=receipt
        item['directory']=match.name
        item['route']=read(f'ready{c}.route.json')
        assert item['shape']==[65,60,c]
        candidates.append(item)
    win=min(candidates,key=lambda v:v['score'])
    assert digest(HERE/'submission_cliff',25)[0]==win['submission_sha256']
    archive=pack(HERE/'submission_cliff',win['file_sha256'])
    sweep=read('sweep.json')
    fits=[]
    for f in sorted(Path('fits').glob('*x*x*.json')):
        if f.stem.endswith('.continued'):continue
        r,b,c=map(int,f.stem.split('x'))
        cont=f.with_suffix('.continued.json')
        history=read(cont if cont.exists() else f)
        fits.append(dict(R=r,B=b,C=c,parameters=r*b*c,iterations=sum(row.get('iterations',0) for row in history),
                        initial_als_error_2=history[0]['error_2'],full_precision_error_2=history[-1]['error_2']))
    result=dict(system='FeMoCo76o113e',submission='submission_cliff',status='PASS',score=win['score'],
                requested_speedup_reached=win['speedup_over_sample']>=15,
                speedup_over_google_sample=win['speedup_over_sample'],
                score_reduction_percent_vs_prior=100*(1-win['score']/PRIOR),
                reference_scores={'google_sample_documented':BASELINE,'previous_local_verified':PRIOR},
                official=win['official'],archive=archive,input_sha256=inputs,
                shape_sweep={k:v for k,v in sweep.items() if k!='caps'},
                caps={k:{i:j for i,j in v.items() if i!='pareto'} for k,v in sweep['caps'].items()},
                spectral=read('rank_bounds.json')['tails'],compact_trials=fits,
                measurements=read('alternatives.json'),candidates=candidates,
                exclusions='No global nonexistence conclusion. The floating-point search is finite. Shape costs and estimated scores are conditional on finding an accurate fit.')
    Path('results_qubitcliff.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(win['shape'],win['score'],win['speedup_over_sample'],archive)
if __name__=='__main__':main()
