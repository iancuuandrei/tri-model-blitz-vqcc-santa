# SPDX-License-Identifier: Apache-2.0
"""Fresh raw FCIDUMP replay and re-verification of all 15 symbolic traces."""
from receipt92 import *
from verify95 import validate,read
import shutil,hashlib
def main():
    checkenv()
    path=(HERE/sys.argv[1]).resolve()
    assert path.is_relative_to(HERE/'runs')
    cpu=read(path.with_suffix('.cpu.json'))
    proof=read((HERE/sys.argv[2]).resolve()) if len(sys.argv)>2 else read(path.parent/'proof/proof.json')
    assert cpu['sha256']==digest(path)
    q=np.load(path,allow_pickle=False)['angle_words']
    recheck=validate(q,proof)
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    raw=ref.load_reference(ref.check_fcidump())
    inputs=raw,ref.load_fixed_shifts()
    rec=table(path,inputs)
    assert rec['sha256']==cpu['sha256'] and rec['official']==cpu['official'] and rec['passes']==cpu['passes']
    assert cpu['process']['pid']!=os.getpid()
    res=rec['resources'];walk=res['T_nl']+2*recheck['ccx']
    assert walk==proof['walk'] and res['Q']==405 and res['T_nl']==6439
    score=res['Q']*rec['official']['lambda_eff']*walk if rec['passes'] else None
    best=score is not None and score<267477822.73
    label='best' if best else ('control' if rec['passes'] else 'closest')
    if best:
        chosen=HERE/'best_submission.npz'
        shutil.copyfile(path,chosen)
        assert digest(chosen)==digest(path)
        rec['export']=chosen.name
    rec.update(reference_reparsed=True,original_receipt_sha256=digest(path.with_suffix('.cpu.json')),
               metrics_equal_exactly=True,raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),raw_script_sha256=digest(__file__),
               proof_readback=recheck,projected_score=score,walk=walk,status_tag='VERIFIED')
    savejson(HERE/f'independent_{label}.json',rec)
    savejson(HERE/f'proof_{label}.json',proof)
    print(label,rec['official'],rec['passes'],score,recheck,rec['process'])
if __name__=='__main__':main()
