# SPDX-License-Identifier: Apache-2.0
"""Final artifact, search accounting and provenance audit. No device context or network."""
from working_set import limit_rss,peak_rss
limit_rss(180)
from pathlib import Path
import os,json,sys,hashlib,zipfile,io
import numpy as np
from report144 import h,load,dump,runs,allarms
from orientation import pure
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
def check():
 report=load('results.json')
 winner=load('official.json')
 assert winner['name']==report['winner']==load('receipts/best.json')['name']
 assert winner['status']=='PASS' and winner['score']<259119820.09587416
 assert len(report['arms'])==sum(map(len,runs.values()))==18
 assert all(r['status']!='pending' for r in report['arms'])
 assert report['chemistry_passes']==report['verified']
 out=[]
 for r in report['arms']:
    layout=allarms()[r['name']]
    a=Path('work')/r['shape']/r['name']
    cfg=load(a/'config.json')
    assert cfg['improve']==8 and cfg['quad']==7 and cfg['steps']==39 and cfg['rounds']==6
    assert cfg['batches']=={str(k):v for k,v in layout['batches'].items()}
    assert h(r['table'])==r['table_sha256']
    with np.load(r['table'],allow_pickle=False) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        assert w.shape==tuple(map(int,r['shape'].split('_'))) and q.shape==(76+w.shape[0]*w.shape[1],75)
        assert e.shape==(75,2) and q.max()<=127 and int(z['brot'])==7
        pure(q)
    energy=r['metrics']
    feasible=energy['gap_in_domain'] and 3.914898<energy['E_gap']<=2*energy['Lambda'] and energy['Lambda']>49 and max(energy['error_1'],energy['error_2'])<=.02
    assert feasible==r['chemistry_pass']
    stages={k:load('extensions/'+r['shape']+'_'+r['name']+'_'+k+'/best.json')['sha256'] for k in ('relax','regrow')}
    if feasible:
        for t in r['compiler_trials']:
            tag=t['name']
            folder=Path('compiled')/tag
            m=load(folder/'compile_manifest.json')
            v=load(t['receipt'])
            assert h(folder/'submission.npz')==r['table_sha256']
            assert v['status']=='PASS' and v['verified_shots']==len(q)*64 and v['num_circuits']==15
            assert v['num_qubits']==405 and v['resources']['angles_qubits']<=128
            assert v['score']==v['lambda_eff']*v['num_qubits']*v['toffoli_count'] or abs(v['score']-v['lambda_eff']*v['num_qubits']*v['toffoli_count'])<1e-6
            assert len(m['records'])==15 and all(f['verify']['mutations_rejected']>0 and f['verify']['verified'] and h(folder/f['kmb'])==f['verify']['sha256'] for f in m['records'])
            assert load('receipts/'+tag+'.native.json')['native_faults_rejected']==30
            assert load('receipts/'+tag+'.raw.json')['reference_reparsed']
    out.append(dict(shape=r['shape'],name=r['name'],stages=stages,sha256=r['table_sha256'],passes=feasible))
 with zipfile.ZipFile('best.zip') as ar:
    assert ar.testzip() is None and len(ar.namelist())==19
    assert {k:hashlib.sha256(ar.read(k)).hexdigest() for k in ar.namelist()}==load('receipts/best.json')['members']
    with zipfile.ZipFile(io.BytesIO(ar.read('submission.npz'))) as z:
        assert len(z.namelist())==8 and z.testzip() is None
        assert z.read('tree_edges.npy')==ar.read('tree_edges.npy')
    assert ar.read('submission.npz')==Path('lower.npz').read_bytes()
    assert all(ar.read(f'angle_k_{i}.kmb')==Path(f'angle_k_{i}.kmb').read_bytes() for i in range(15))
 assert h('best.zip')==report['zip_sha256']
 assert report['resources']['last_receipt'].endswith(', 0, 7910')
 dump('audit144.json',dict(status='PASS',arms=out,winning_score=winner['score'],zip_sha256=h('best.zip'),peak_rss=peak_rss()))
 print('PASS',len(out),'arms',sum(x['passes'] for x in out),'verified',winner['score'],h('best.zip'),peak_rss())
def pin():
 f=Path('SHA256SUMS.txt')
 files=sorted(p for p in Path('.').rglob('*') if p.is_file() and p!=f)
 f.write_text(''.join(f'{h(p)}  {p.as_posix()}\n' for p in files),encoding='utf8')
 for line in f.read_text().splitlines():
    digest,path=line.split('  ',1)
    assert h(path)==digest
 assert len(f.read_text().splitlines())==len(files)
 print('Pinned and checked',len(files),'files',h(f))
if __name__=='__main__':
 check()
 if '--pin' in sys.argv:pin()
