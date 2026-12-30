# Modified #157. Use the local guard and a clean 64-shot replay.
# SPDX-License-Identifier: Apache-2.0
"""Astra 134. Inject two reversible faults at the last address in each loader.
External dependencies are the Apache-2.0 Windows Kickmix wheel and dfthcsos.
"""
from pathlib import Path
import sys, os, hashlib, json
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
# #139, variable-size terminal fault, local paths and run-specific hash pins.
os.environ["RSS136"]="175000000"
import guard_n4 as guard
guard.setup_apache_paths()
def peak():return guard.peak_rss_bytes()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(release,official,kmdir,log):
    log.parent.mkdir(exist_ok=True,parents=True)
    family=json.loads((SRC/'receipts'/(release.name+'.compiled.json')).read_text())['family']
    for name,pin in json.loads((SRC/'official_pins.json').read_text()).items():
        assert sha(official/name)==pin
    km_hash=sha(kmdir/'kickmix.cp313-win_amd64.pyd')
    assert km_hash=='cf84657d91fb53d7558872ac64969dd5ad88d0bf7fdd8ae5f7e00b8c95fdf4cc'
    sys.path[:0]=[str(kmdir),str(official.parent)]
    import kickmix as km
    import numpy as np
    from dfthcsos.scoreinfra import circuits as c
    assert sha(Path(km.__file__))==km_hash
    assert Path(c.__file__).resolve()==(official/'scoreinfra/circuits.py').resolve()
    # #157: local worker-only guard
    assert guard._K32.SetProcessWorkingSetSizeEx(guard._HPROC,guard.ct.c_size_t(1024*1024),guard.ct.c_size_t(219000000),guard.ct.c_ulong(4))
    circuits=list(c.load_circuits(release))
    assert len(circuits)==15
    with np.load(release/'submission.npz',allow_pickle=False) as z:
        words,edges=z['angle_words'],z['tree_edges']
    digest=c.submission_sha256(circuits,release/'submission.npz',edges)
    assert digest==family['submission_or_family_sha256']
    def run(family,seed):
        return c.recover_words_from_circuits(family,num_vectors=len(words),num_angles=75,shots_per_address=64 if seed==134000 else 1,seed=seed)
    clean,layout,cost=run(circuits,134000)
    assert np.array_equal(clean,words) and abs(cost-2*family['expected_one_way_pass'])<=2*family['total_ccz_if']+1e-8
    # Eleven selection bits. Wires 46..55 hold the ten partial conjunctions.
    # Reverse exactly after the fault, leaving only the requested syndrome.
    gadget=[f'X q{i}' for i in range(11) if not (((len(words)-1)>>i)&1)]
    gadget+=['CCX q0 q1 q46']+[f'CCX q{44+i} q{i} q{45+i}' for i in range(2,11)]
    rejected=[]
    for k,circuit in enumerate(circuits):
        assert 56<circuit.num_qubits<=128
        for label,gate,msg in [('selection','CX q55 q0','the selection register changed'),
                              ('phase','Z q55','uncorrected phase (measurement kickback)')]:
            suffix=gadget+[gate]+gadget[::-1]
            mutant=circuits.copy()
            mutant[k]=km.Circuit(str(circuit).rstrip()+'\n'+'\n'.join(suffix)+'\n')
            seed=134001+len(rejected)
            try:
                run(mutant,seed)
            except c.InvalidCircuits as err:
                assert str(err)==f'ANGLE_{k}: {msg}',str(err)
                rejected.append(dict(k=k,address=(len(words)-1),fault=label,gate=gate,seed=seed,reason=str(err)))
            else:raise AssertionError((k,label))
        print(k,'native terminal selection + phase faults rejected',flush=True)
    assert len(rejected)==30
    log.write_text(json.dumps(dict(status='PASS',device='Windows CPU',native_kickmix_sha256=km_hash,
        circuits_py_sha256=sha(official/'scoreinfra/circuits.py'),submission_sha256=digest,
        loader_sha256={f'angle_k_{k}.kmb':sha(release/f'angle_k_{k}.kmb') for k in range(15)},
        clean_shots_per_address=64,clean_seed=134000,clean_word_errors=0,clean_ccx_both=cost,shots_per_address=1,
        native_faults_rejected=len(rejected),faults=rejected,resources=peak()),indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    for tag in sys.argv[1:]:
        main(SRC/'compiled'/tag,guard.VERIFIER_DIR/'dfthcsos',guard.KICKMIX_DIR,SRC/'receipts'/(tag+'.native.json'))






