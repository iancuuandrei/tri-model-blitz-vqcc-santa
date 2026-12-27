# SPDX-License-Identifier: Apache-2.0
"""Native C++ independent state and sign check. One or more 256-shot batches per draw."""
import hashlib,sys,subprocess,json
from pathlib import Path
from validate import SALTS,sha
def main(path,receipts,batches=1,exe='kmbsim.exe'):
    receipts.mkdir(exist_ok=True,parents=True)
    identity=json.loads(path.with_suffix('.resources.json').read_text())['sha256']
    assert sha(path)==identity
    for i,salt in enumerate(SALTS):
        data=Path(f'tmp/smoke{batches}_{i}.bin')
        subprocess.run([sys.executable,'-B','gen_inputs.py',str(data),'--circuit-sha',identity,'--salt',salt,'--batches',str(batches)],check=True)
        with (receipts/f'kmbsim-{i}.log').open('w') as err:
            s=subprocess.run([str(Path('tmp',exe).resolve()),'verify',str(path),str(data)],stdout=subprocess.PIPE,stderr=err,check=True,text=True)
        v=json.loads(s.stdout.splitlines()[0])
        v.update(salt=salt,circuit_sha256=identity,inputs_sha256=sha(data),tier='kmbsim native')
        print(v,flush=True)
        (receipts/f'kmbsim-{i}.json').write_text(json.dumps(v,indent=2))
        assert v['shots']==256*batches and not (v['value_errors']+v['phase_errors'])
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 1)
