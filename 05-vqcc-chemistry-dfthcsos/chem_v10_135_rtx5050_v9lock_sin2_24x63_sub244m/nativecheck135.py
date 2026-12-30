# SPDX-License-Identifier: Apache-2.0
"""Circuit-only check of the lowest-cost pure L15 diagnostic schedule.
No promotion, packaging or official score is inferred from this check.
"""
import os,json,gc,time
from pathlib import Path
os.environ['RSS136']='200000000'
import guard136 as guard
from verify136 import decode_kmb,prove_symbolic,verify_family_64shot,official
import numpy as np
def check():
    start=time.monotonic()
    family=min((json.loads(p.read_text()) for p in Path('receipts').glob('*.cost.json')),key=lambda z:z['pass_ccx'])
    name=family['name']
    rawrow=json.loads(Path('receipts',name+'.raw.json').read_text())
    path=Path('exports',name+'.npz')
    assert guard.sha256_file(path)==rawrow['sha256']==family['file_sha']
    with np.load(path) as z:q=z['angle_words']
    prev=np.zeros((len(q),5),'u1')
    blobs=[]
    faults=[]
    for j,d in enumerate(family['loaders']):
        nxt=q[:,5*j:5*j+5].copy()
        h=guard.sha256_bytes(prev.tobytes()+nxt.tobytes())
        assert h==d['endpoint_hash']
        kmb=Path('pricing',h+'.kmb').read_bytes()
        assert guard.sha256_bytes(kmb)==d['sha256']
        blobs.append(kmb)
        nq,ops=decode_kmb(kmb)
        prove_symbolic(ops,nq,prev,nxt,'sign')
        rejected=[]
        def reject(label,mutant,goal=nxt):
            try:prove_symbolic(mutant,nq,prev,goal,'sign')
            except (AssertionError,ValueError,IndexError):
                rejected.append(label)
                return True
            return False
        for tag,op in [('selection',('X',0)),('word',('X',11)),('scratch',('X',nq-1)),('phase',('Z',0,0)),('illegal_z_pow',('Z_POW',0,.5)),('public_hmr',('HMR',11,0))]:
            assert reject(tag,ops+[op])
        for kind in ['CCX','HMR','CZ']:
            places=[i for i,op in enumerate(ops) if op[0]==kind]
            assert places and any(reject('deleted_'+kind+'_'+str(i),ops[:i]+ops[i+1:]) for i in places[:8])
        bad=nxt.copy()
        bad[-1,-1]^=1
        assert reject('last_legal_row',ops,bad)
        faults.append(rejected)
        prev=nxt
        print(j,len(rejected),guard.peak_rss_bytes(),flush=True)
        del ops
        gc.collect()
    assert len(blobs)==15
    ver=verify_family_64shot(blobs,q,j=5,salt_prefix='DIAGNOSTIC135',repeats=16)
    assert ver['verified'] and ver['expected_one_way_pass']==ver['observed_mean_one_way_pass']==family['pass_ccx']
    assert ver['shots_per_addr_per_dir']==64 and ver['max_qubits']<=128 and ver['total_ccz_if']==ver['z_pow']==0
    assert all(ver[k]==0 for k in ['word_errors','scratch_errors','phase_errors','selection_errors'])
    resp=dict(name=name,chemistry_pass=rawrow['chemistry_pass'],file_sha256=family['file_sha'],diagnostic_only=True,
        symbolic_mutations=faults,rejected=sum(map(len,faults)),native=ver,peak_rss=guard.peak_rss_bytes(),
        seconds=time.monotonic()-start,official_circuits=guard.sha256_file(official.__file__))
    guard.safe_dump_json('receipts/native135.json',resp)
    print(name,ver['observed_mean_one_way_pass'],resp['rejected'],resp['peak_rss'],resp['seconds'])
if __name__=='__main__':check()

