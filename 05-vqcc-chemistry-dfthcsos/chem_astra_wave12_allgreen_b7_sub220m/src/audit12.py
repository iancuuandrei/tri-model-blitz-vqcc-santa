# SPDX-License-Identifier: Apache-2.0
"""Inspect final ZIP members, metadata and local verification receipts."""
from pathlib import Path
import numpy as np,json,hashlib,zipfile,sys,struct,io
def sha(data):return hashlib.sha256(data).hexdigest()
def digest(path):return sha(path.read_bytes())
def inspect(path,name,official=True):
    path=Path(path);archive=path/(name+'.zip')
    comp=json.loads((path/(name+'.compile.json')).read_text())
    proof=json.loads((path/(name+'.proof.json')).read_text())
    members={};receipts=[]
    with zipfile.ZipFile(archive) as z:
        want=['submission.npz']+[f'angle_k_{i}.kmb' for i in range(len(proof['loaders']))]
        assert sorted(z.namelist())==sorted(want) and z.testzip() is None
        for key in want:
            data=z.read(key)
            assert data==(path/name/key).read_bytes()
            members[key]=sha(data)
        assert members['submission.npz']==proof['submission_npz_sha256']
        with np.load(io.BytesIO(z.read('submission.npz')),allow_pickle=False) as x:
            dtypes={k:v.dtype.str for k,v in x.items()}
            assert all(v==('<i8' if k=='tree_edges' else '<f8') for k,v in dtypes.items())
            assert all(np.isfinite(v).all() for v in x.values())
            q=x['angle_words'];E=x['tree_edges'];R,B,C=x['W'].shape;A=len(q)
            assert int(x['brot'])==7 and (A,75)==q.shape and A==76+R*B
            assert np.array_equal(q,np.rint(q)) and q.min()>=0 and q.max()<128
            V=np.zeros((A,76));V[:,0]=1.
            for k,(a,b) in enumerate(E):
                v=q[:,k]*np.pi/64
                V[:,b]=V[:,a]*np.sin(v);V[:,a]*=np.cos(v)
            assert abs(V[76:]-x['U'].reshape(-1,76)).max()<1.e-13
        for i,row in enumerate(proof['loaders']):
            key=f'angle_k_{i}.kmb'
            assert members[key]==row['sha256']==comp['loaders'][i]['sha256']
            version,nq,nb,_=struct.unpack_from('<IIII',z.read(key),16)
            assert version==2 and max(nq,nb)<=699049 and nq==row['qubits']<=128
            assert row['max_id']==max(nq,nb)-1 and nb==row['classical_bits']
            assert row['addresses']==A and row['phase_coefficients_zero'] and row['z_pow']==0
            assert row['workspace_clean'] and row['selection_restored']
            assert len(row['mutations_rejected'])==20
            if comp['mode']=='seq':assert row['forward'] and row['reverse']
            else:assert row['word_controls']==0 and row['arbitrary_word_bits']==comp['J']*7
        assert proof['ccx_per_pass']==comp['ccx']==sum(x['ccx'] for x in proof['loaders'])
    if official:
        folder=path/'receipts'/name
        for label in ('default','wave12-nine-A','wave12-nine-B'):
            file=folder/(label+'.json')
            r=json.loads(file.read_text())
            chk=json.loads((folder/(label+'.run.json')).read_text())
            assert chk['receipt_sha256']==digest(file) and chk['threads']==2 and chk['cores']==[0,1]
            assert chk['address_limit_KiB']==3145728 and chk['peak_rss_KiB']<3145728
            assert chk['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
            assert r['status']=='PASS' and r['verified_shots']==64*A
            assert r['resources']['angles_toffoli_per_pass']==comp['ccx']
            assert r['resources']['angles_qubits']==proof['width']
            assert r['num_circuits']==len(proof['loaders'])
            assert max(r['metrics']['error_1'],r['metrics']['error_2'])<=.01995 and r['metrics']['E_gap']>3.914900
            receipts.append(dict(salt=chk['salt'],seed=chk['derived_seed'],rss_KiB=chk['peak_rss_KiB'],score=r['score'],shots=r['verified_shots']))
        assert len({x['seed'] for x in receipts})==3 and len({x['score']for x in receipts})==1
        assert (folder/'before.sha256').read_bytes()==(folder/'after.sha256').read_bytes()
        assert (folder/'official-before.log').read_bytes()==(folder/'official-after.log').read_bytes()
        for line in (folder/'before.sha256').read_text().splitlines():
            h,k=line.split();assert h==members[k]
    return dict(shape=[R,B,C],A=A,J=comp['J'],mode=comp['mode'],ccx=comp['ccx'],width=proof['width'],dtypes=dtypes,
        max_id=max(p['max_id'] for p in proof['loaders']),mutations=proof['negative_rejections'],receipts=receipts,
        params=members['submission.npz'],members=members,zip=digest(archive),proof=digest(path/(name+'.proof.json')),
        compile=digest(path/(name+'.compile.json')))
if __name__=='__main__':
    for name in sys.argv[1:] or ['best','strict']:
        rec=inspect('.',name)
        print(name,rec,flush=True)
        Path(name+'.audit.json').write_text(json.dumps(rec,indent=2))
