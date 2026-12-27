# SPDX-License-Identifier: Apache-2.0
"""Complete the selected table from the locally generated fresh127.npz."""
from finishfit import polish
from quantize import run
from extend import extend
from gate import make
from pathlib import Path
import hashlib,json
def main():
    polish()
    run('polished2',8,'seed8','std')
    extend('seed8','wide133',133)
    result=make('wide133','best')
    assert result['guarded'] and result['lambda_eff']<47.5
    paths=['reference.npz','density.npy','fresh186.npz','fresh155.npz','fresh139.npz',
           'fresh127.npz','polished.npz','polished2.npz','seed8.npz','wide133.npz','best/submission.npz']
    hashes={}
    for file in paths:
        h=hashlib.sha256()
        with open(file,'rb') as stream:
            while chunk:=stream.read(2**20):h.update(chunk)
        hashes[file]=h.hexdigest()
    Path('trained.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('GENERATED',hashes,flush=True)
    if Path('expected.json').exists():
        expected=json.loads(Path('expected.json').read_text())
        for name,value in hashes.items():
            if expected['training'][name]!=value:raise RuntimeError('Replay mismatch: '+name)
if __name__=='__main__':main()
