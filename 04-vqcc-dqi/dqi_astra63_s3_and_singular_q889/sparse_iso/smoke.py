# SPDX-License-Identifier: Apache-2.0
"""Independent native smoke sample, using official sampling with a fixed seed."""
import pathlib,sys,os,struct,json,subprocess
from provision import sha
import numpy as np
from pathlib import Path
def main():
    root=Path(__file__).resolve().parent
    os.chdir(root)
    sys.path.insert(0,str(Path(os.environ["OFFICIAL"])/'verifiers'))
    from dqi import verify_submission_dqi as official
    import kickmix as km
    spec=official.ProblemSpecDQI.benchmark_instance()
    assert sha(Path(official.__file__))=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    stat=json.loads(Path('stack/lowering.json').read_text())
    path=Path(stat['selected'])
    assert sha(path)==stat['sha256']
    info=json.loads(path.with_suffix('.resources.json').read_text())
    work=Path('receipts')/stat['sha256'][:16]
    work.mkdir(exist_ok=True,parents=True)
    file=Path('tmp/fixed-weights.bin')
    fields=official.FieldTables(km.GF2Field(12))
    rng=np.random.default_rng(12894317)
    with file.open('wb') as f:
        f.write(b'DQIB'+struct.pack('<4I',256*18,spec.n,spec.m,spec.degree))
        for weight in range(18,36):
            probs=np.zeros(36)
            probs[weight]=1
            syn,mbuc,ph=official.sample_shots(spec,fields,rng,256,probs)
            rec=np.empty((256,(spec.n+spec.m)*2+1),np.uint8)
            rec[:,:140]=np.ascontiguousarray(syn,dtype='<u2').view(np.uint8)
            rec[:,140:-1]=np.ascontiguousarray(mbuc,dtype='<u2').view(np.uint8)
            rec[:,-1]=ph.astype(np.uint8)
            f.write(rec.tobytes())
    exe=Path(sys.argv[1]).resolve()
    p=subprocess.run([str(exe),'verify',str(path),str(file)],capture_output=True,text=True)
    print(p.stderr,p.stdout,flush=True)
    p.check_returncode()
    r=json.loads(p.stdout)
    r.update(circuit_sha256=stat['sha256'],kmbsim_source_sha256=sha(Path('kmbsim.cpp')),executable_sha256=sha(exe),input_sha256=sha(file),seed=12894317,weights=list(range(18,36)),shots_per_weight=256,stderr=p.stderr)
    (work/'kmbsim.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r['num_qubits']==889 and r['static_toffoli']==info['static_T'] and r['shots']==4608
    assert r['phase_errors']==r['value_errors']==0
if __name__=='__main__':main()
