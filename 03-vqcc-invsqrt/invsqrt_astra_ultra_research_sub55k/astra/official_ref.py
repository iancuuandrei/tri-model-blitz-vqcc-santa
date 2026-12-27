"""Cross-check only the official reference helper, without issuing a verdict."""
from common import *
import importlib.util
def main():
    km=kickmix()
    path=pathlib.Path(os.environ.get('INVSQRT_VERIFIER',r'D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\invsqrt\verify_submission_invsqrt.py'))
    spec=importlib.util.spec_from_file_location('verifier_invsqrt_agreement',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    params=mod.ProblemSpecInvSqrt.for_n_p(10)
    assert params.max_x==N and params.width==22 and params.precision_bits==24
    hashes=[hashlib.sha256(),hashlib.sha256()]
    for x in chunks(65536):
        for a,b,h in zip(mod.reference_values(params,x.astype(U)),reference(x),hashes):
            assert np.array_equal(a,b)
            h.update(a.astype('<u8').tobytes())
    gate=json.loads(pathlib.Path('replay.json').read_text())
    d=json.loads(pathlib.Path('native.json').read_text())
    eps=math.pi*gate['margin_units']/2**64/d['statistics']['arbitrary']
    total=gate['operation_counts']['CCX']+gate['operation_counts']['CSWAP']
    price=d['Q']*(total+mod.rotation_t_count(eps)*d['statistics']['arbitrary']/4)
    assert price==d['pricing']['score']
    rec=dict(count=N,reference_mismatches=0,target_le_u64=hashes[0].hexdigest(),tol_le_u64=hashes[1].hexdigest(),
        file=str(path),sha256=digest(path),formula_score=price,verifier_called=False,helpers=['reference_values','rotation_t_count'])
    print(rec)
    save('official_ref',rec,['common.py','official_ref.py','native.json','replay.json'])
if __name__=='__main__':main()
