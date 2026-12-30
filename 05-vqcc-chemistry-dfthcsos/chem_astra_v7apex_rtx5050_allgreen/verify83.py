# SPDX-License-Identifier: Apache-2.0
"""Independent recheck of the winning grid and the 15 emitted native traces."""
from common import *
from assemble83 import prove
from orientation import plant,pure,controls,G16
from certify import evaluate,widths
from readback import PINS
from cost80 import costs
from zipfile import ZipFile
from ledger83 import good
def verify(f):
    path=Path(f)
    pre=path.with_suffix('.pre.npz')
    receipt=json.loads(path.with_suffix('.official.json').read_text())
    assert sha(path)==receipt['archive_sha256'] and sha(pre)==receipt['pre_archive_sha256']
    raw=dict(np.load(pre,allow_pickle=False));post=dict(np.load(path,allow_pickle=False))
    for k in ('W','tree_edges','H1_I','H2_I','Hsym_lower'):assert np.array_equal(raw[k],post[k])
    q,u=plant(raw['angle_words'],raw['tree_edges'])
    assert pure(q)==[0]*5 and np.array_equal(q,post['angle_words'])
    assert np.max(abs(u[76:]-post['U'].reshape(-1,76)))<1.e-13
    rec=evaluate(pre)
    assert rec['gate'] and rec['input_sha256']==PINS and rec['post_sign']==receipt['official']
    rec2=evaluate(path)
    assert rec2['gate'] and rec2['official']==rec['post_sign']
    assert good(rec['official']) and good(rec['post_sign']) and good(rec2['official'])
    assert rec2['mixed_at_M16']==[0]*5
    info=json.loads(path.with_suffix('.widths.json').read_text())
    assert all(info[k]==v for k,v in widths(q,post['tree_edges']).items())
    meta=json.loads(path.with_suffix('.constraints.json').read_text())
    assert meta['sha256']==sha(path) and meta['gauge']==controls(len(q)) and meta['G16']==G16
    if meta['plans']:
        from chain import check as verify_parity
        verify_parity(q,meta['plans'])
    proof=prove(path)
    assert proof['lambda_eff']==rec2['official']['lambda_eff']
    model=costs(post['W'].shape,lam=proof['lambda_eff'])
    for k in ['Q','T_nl']:assert model[k]==proof[k]
    if path.name=='submission_best_v7.npz':
        with ZipFile('proof_best.zip') as archive:
            for name in archive.namelist():
                assert hashlib.sha256(archive.read(name)).hexdigest()==sha(name)
    report=dict(file=path.name,sha256=sha(path),pre=rec['official'],post=rec2['official'],
        Q=proof['Q'],T_nl=proof['T_nl'],ccx=proof['ccx_pass'],score=proof['model_score'],
        directions=proof['verified_address_directions'],max_loader_qubits=proof['max_loader_qubits'],
        mutations=proof['mutations_rejected'],HMR=sum(a['hmr'] for a in proof['loaders']),
        peak_rss=check(),passed=True)
    print(json.dumps(report),flush=True)
    return report
if __name__=='__main__':
    save('independent_recheck.json',verify(sys.argv[1] if len(sys.argv)>1 else 'submission_best_v7.npz'))
