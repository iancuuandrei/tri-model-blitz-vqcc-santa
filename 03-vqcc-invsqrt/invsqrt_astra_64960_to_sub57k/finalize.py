# SPDX-License-Identifier: Apache-2.0
"""Build a digest-bound receipt over all computation and comparison artifacts."""
from release import *
import zipfile,hashlib
def read(name):return json.loads(get(name))
def main():
    out=ROOT/'output'
    status={k:read('output/'+k+'.json') for k in ['measurement_proof','domain','isolated','affine_proof','alloutcome','stages','vqk','build']}
    a=status['alloutcome'];v=status['vqk'];r=status['isolated'];s=status['stages']
    assert sha((ROOT/'source.zip').read_bytes())==r['source_sha256']
    assert s['expected_toffolis']==1549.5 and s['direct_t']==4
    assert a['peak_rss_kib']<2**21
    last=0
    for b in a['batches']:
        assert b['first_x']==last+1 and b['last_x']==last+b['n_rows']
        assert all(t['equivalent'] and not t['phase_differs'] and not t['state_differs'] and
                   not any(t['x_bad']) and not any(t['scratch_dirty']) for t in b['runs'])
        assert b['conditioned_targets']==a['conditioned_targets'] and not b['uncovered_targets']
        last=b['last_x']
    assert last==3133452
    measured={}
    for folder in ('norm1','s14proof','group2','pairs','lift3','experiment14','experiment14_single','output'):
        path=ROOT/folder
        test=read(folder+'/vqk.json')
        assert test['status']=='PASS' and test['num_qubits']==36 and test['failed_shots']==0
        assert test['verified_shots']==3133452 and test['run']['threads']==2
        assert test['circuit_sha256']==sha((path/'invsqrt.kmb').read_bytes())
        measured[folder]={k:test[k] for k in ('status','score','toffoli_count','rotation_count','t_count','circuit_sha256','min_margin_units')}
    with zipfile.ZipFile(ROOT/'source.zip') as ar:
        names=ar.namelist()
        assert 'LICENSE' in names and 'NOTICE' in names
        assert not any(n.lower().endswith(('.kmx','.kmb','.json','.npz','.zip','.dll','.exe')) for n in names)
        assert any(n.startswith('LICENSES/') for n in names)
        for k in names:
            assert sha(ar.read(k))==sha((Path(r['isolated'])/k).read_bytes())
    proof=status['measurement_proof']
    rel=['invsqrt.kmb','invsqrt.kmx','parent.kmx','affine_proof.json','measurement_proof.json','domain.json','vqk.json','alloutcome.json','stages.json','isolated.json']
    receipt=dict(source_sha256=r['source_sha256'],source_files=len(names),isolated_rebuild=r['identical'],
                 arithmetic_mean=s['expected_toffolis'],mean_score=s['expected_score'],
                 best_screen=v['score'],score_improvement_from_64960_44063=64960.44063-v['score'],
                 gap_to_first_gate=v['score']-62965.17,score_gates={str(t):v['score']<t for t in [62965.17,58597.44,57800]},
                 official_salts_run=0,kaggle_upload=False,prize_eligibility='not established',
                 qhdl=dict(verdict=a['verdict'],rows=last,shards=len(a['batches']),peak_rss_kib=a['peak_rss_kib'],
                           activation_targets=a['conditioned_targets'],uncovered=a['uncovered_targets']),
                 branch_proof=proof,exact_domain=status['domain'],screen_results=measured,
                 file_digests={'output/'+k:sha((out/k).read_bytes()) for k in rel})
    write('verification.json',json.dumps(receipt,indent=2)+'\n')
    print('Final',v['score'],a['verdict'],a['peak_rss_kib'],r['identical'],r['source_sha256'],flush=True)
    evidence()
if __name__=='__main__':main()
