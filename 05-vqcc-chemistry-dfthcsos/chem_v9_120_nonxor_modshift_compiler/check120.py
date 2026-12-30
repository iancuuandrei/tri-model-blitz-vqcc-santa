# SPDX-License-Identifier: Apache-2.0
"""Read-only integrity check. --chains repeats all six chunks per family."""
from chain120 import *
def check():
    for line in Path('SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        p=ROOT/name
        assert p.resolve().is_relative_to(ROOT) and sha(p.read_bytes())==h,name
    r=json.loads(Path('results.json').read_text(encoding='utf-8'))
    for src,h in r['source_sha256'].items():assert sha(Path(src).read_bytes())==h,src
    records=r['kmb_receipts']
    assert len(records)==len(list(ROOT.rglob('*.kmb')))
    for name,row in records.items():
        p=ROOT/name
        assert sha(p.read_bytes())==row['sha256']
        cc=c.read_circuit(p)
        layout=c.register_layout([cc])
        assert len(layout.selection)==11 and layout.brot==7 and layout.batch_size==5
        assert cc.num_qubits==row['Q']<=128
        assert cc.operation_statistics().num_toffoli_like==row['ccx']
        assert row['negative_tests_rejected']==len(row['mutations'])>=23
        assert row['shots_per_direction']==row['A']*64
        c._reject_rotations([cc])
        del cc
    print('File SHA, width, layout, native counts and receipts passed',len(records),peak(),flush=True)
    for name,ch in r['chains'].items():
        if name=='champion':
            path=ROOT/'champion/upgrade'
            w=champion()
        else:
            path=ROOT/name
            with np.load(path/'tables.npz') as z:w=z['words']
        assert digest(w)==ch['recovered_words_sha256']
        expected=ch['resources']['angles_toffoli']
        fam=c.load_circuits(path)
        assert [sha((path/f'angle_k_{k}.kmb').read_bytes()) for k in range(15)]==ch['kmb_sha256']
        assert 2*sum(v.operation_statistics().num_toffoli_like for v in fam)==expected
        if name=='champion':
            p=P100/'release/submission.npz'
            assert c.submission_sha256(fam,p,verify.load_tree_edges(p,None))==ch['submission_sha256']
        assert sum(z['shots_per_address'] for z in ch['chunks'])==64
        assert all(z['recovered_sha256']==digest(w) and z['forward_reverse_CCX']==expected for z in ch['chunks'])
        if '--chains' in sys.argv:
            for z in ch['chunks']:
                words,layout,n=c.recover_words_from_circuits(fam,num_vectors=len(w),num_angles=75,
                    shots_per_address=z['shots_per_address'],seed=z['seed'])
                assert n==expected and np.array_equal(words,w)
        rs,s=resources(len(w),fam,expected)
        assert rs==ch['resources'] and s==ch['projected_score']
        print(name,int(expected//2),s,peak(),flush=True)
        del fam
        gc.collect()
    u=r['profiles']['all_profiles']
    assert len(u)==680
    for target,front in r['profiles']['frontier'].items():
        p=front['maximum_pass']
        assert (6439+2*p)*405*ANCHOR['lambda_eff']<float(target)<=(6441+2*p)*405*ANCHOR['lambda_eff']
    print('PASS',peak(),peak_commit())
if __name__=='__main__':check()
