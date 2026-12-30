# SPDX-License-Identifier: Apache-2.0
"""R9 compiler-only regression. No factorization, amplitudes, score or chemistry claim."""
from batch101 import *
from orientation import planted_shift
def main():
    checkenv()
    choice=json.loads((HERE/'selection9.json').read_text())
    root=HERE/'runs'/('probe9_'+choice['winner'])
    ledger=json.loads((root/'cpu.json').read_text())
    assert digest(root/'grid.npz')==ledger['rows'][-1]['grid_sha256']
    with np.load(root/'grid.npz') as use:
        q=np.vstack((planted_shift(76),use['q']))
        assert q.shape==(76+np.prod(use['w'].shape[:2]),75)
    pure(q)
    folder=HERE/'regression9'
    report=folder/'regression.json'
    if '--verify' in sys.argv:
        rows=json.loads(report.read_text())['rows']
    else:
        folder.mkdir(exist_ok=True)
        rows=[compile_packet(folder,q,k,None,'quick') for k in range(15)]
    n=0;bad=0;maxq=0
    for k,row in enumerate(rows):
        assert k==row['k'] and row['qhash']==hashlib.sha256(q.tobytes()).hexdigest()
        f=HERE/row['trace']
        assert f.resolve().is_relative_to(folder) and digest(f)==row['sha256']
        ops=json.loads(gzip.decompress(f.read_bytes()))
        x,y=col.ends(q,k)
        a=sym85.verify_trace(ops,x,y)
        b=sym87.replay(ops,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
        assert all(row[field]==a[field] for field in a) and row['secondary']==b
        assert a['ccx']==b['ccx'] and b['qubits']==a['nq']<=128
        assert a['checked']==b['checked']==2*len(q) and a['mutations']==a['killed']==6
        assert b['z_pow']==0 and not any(b['errors'].values()) and row['hmr_residual']==0
        n+=a['checked'];bad+=a['killed'];maxq=max(maxq,a['nq'])
    assert n==30*len(q) and bad==90
    rec=dict(purpose='compiler regression only',chemistry_claim=False,score=None,one_body='fixed gauge placeholders',source_grid=ledger['rows'][-1]['grid_sha256'],
             A=len(q),H16=(len(q)+15)//16,checked_per_decoder=n,mutations_rejected=bad,max_width=maxq,z_pow=0,phase_residual=0,scratch_residual=0,rows=rows)
    if '--verify' in sys.argv:assert all(json.loads(report.read_text())[k]==v for k,v in rec.items())
    else:savejson(report,dict(rec,process=cpu_info()))
    print('R9 domain test only',len(q),n,bad,maxq,flush=True)
if __name__=='__main__':main()
