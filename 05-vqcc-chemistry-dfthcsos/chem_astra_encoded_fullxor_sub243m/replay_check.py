# SPDX-License-Identifier: Apache-2.0
"""Serialize the regenerated plans to memory and compare every KMB to the admitted archive."""
import io,hashlib,json,zipfile
from pathlib import Path
import numpy as np
from emit import emit,prove
import kickmix as km
def run():
    data=Path('regenerated/factor.npz').read_bytes()
    words=np.load(io.BytesIO(data))['angle_words']
    delta=words.reshape(len(words),15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    matches={}
    with zipfile.ZipFile('best.zip') as archive:
        assert data==archive.read('dfthcsos/submission.npz')
        matches['submission.npz']=hashlib.sha256(data).hexdigest()
        for k,expected in enumerate(delta):
            name=f'angle_k_{k}'
            generated=emit(Path('regenerated')/(name+'.plan'))
            buf=io.BytesIO()
            generated.to_file(buf,format='kmb')
            raw=buf.getvalue()
            assert raw==archive.read('dfthcsos/'+name+'.kmb')
            matches[name+'.kmb']=hashlib.sha256(raw).hexdigest()
            print(k,prove(km.Circuit.from_file(io.BytesIO(raw),format='kmb'),expected)['ccx'],flush=True)
    assert matches==json.loads(Path('best.receipt.json').read_text())['sha256']
    Path('regeneration.json').write_text(json.dumps(dict(all_16_members_byte_identical=True,members=matches),indent=2)+'\n')
if __name__=='__main__':run()
