# SPDX-License-Identifier: Apache-2.0
# Adaptation of #134 native_faults.py to the new submission and both schedules.
from core141 import *
from dfthcsos.scoreinfra import circuits as c
from verify140 import verify_family_64shot
import kickmix as km
def faults(d,score):
    paths=[root/d/f'angle_k_{i}.kmb' for i in range(15)]
    circuits=list(c.load_circuits(paths))
    q,e,w,o=load(root/'release/submission.npz')
    digest=c.submission_sha256(circuits,root/'release/submission.npz',e)
    assert digest==score['submission_or_family_sha256']
    def run(family,seed):
        return c.recover_words_from_circuits(family,num_vectors=len(q),num_angles=75,shots_per_address=1,seed=seed)
    clean,layout,cost=run(circuits,141000)
    assert np.array_equal(clean,q)
    gadget=[f'X q{i}' for i in range(11) if not ((1472>>i)&1)]
    gadget+=['CCX q0 q1 q46']+[f'CCX q{44+i} q{i} q{45+i}' for i in range(2,11)]
    rejected=[]
    for k,circuit in enumerate(circuits):
        assert 56<circuit.num_qubits<=128
        for label,gate,msg in [('selection','CX q55 q0','the selection register changed'),
                              ('phase','Z q55','uncorrected phase (measurement kickback)')]:
            suffix=gadget+[gate]+gadget[::-1]
            mutant=circuits.copy()
            mutant[k]=km.Circuit(str(circuit).rstrip()+'\n'+'\n'.join(suffix)+'\n')
            seed=141001+len(rejected)
            try:run(mutant,seed)
            except c.InvalidCircuits as err:
                assert str(err)==f'ANGLE_{k}: {msg}',str(err)
                rejected.append(dict(k=k,address=1472,fault=label,gate=gate,seed=seed,reason=str(err)))
            else:raise AssertionError((k,label))
    assert len(rejected)==30
    print('native faults rejected',d,len(rejected),gd.peak_rss_bytes(),flush=True)
    return dict(submission_sha256=digest,seed=141000,clean_word_errors=0,clean_ccx_both=cost,shots_per_address=1,
                native_faults_rejected=len(rejected),faults=rejected,peak=gd.peak_rss_bytes())
def main():
    sh=gd.sha256_file(km.__file__)
    assert sh=='cf84657d91fb53d7558872ac64969dd5ad88d0bf7fdd8ae5f7e00b8c95fdf4cc'
    for name,pin in json.loads((gd.DIR_134/'src/official.json').read_text()).items():
        assert gd.sha256_file(gd.VERIFIER_DIR/'dfthcsos'/name)==pin
    sub=root/'release/submission.npz'
    q=load(sub)[0]
    fam=json.loads(Path('family.json').read_text())['family']
    result=dict(kickmix=sh,release=faults('release',fam))
    gd.safe_dump_json('faults.json',result)
    alt=verify_family_64shot([(root/'race140'/f'angle_k_{k}.kmb').read_bytes() for k in range(15)],q,j=5,salt_prefix='141-alt',repeats=16,sub_npz=sub,tree_edges=root/'release/tree_edges.npy')
    gd.safe_dump_json('alternate.json',alt)
    result['race140']=faults('race140',alt)
    gd.safe_dump_json('faults.json',result)
if __name__=='__main__':main()
