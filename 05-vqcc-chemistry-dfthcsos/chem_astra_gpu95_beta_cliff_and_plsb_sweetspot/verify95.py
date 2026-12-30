# SPDX-License-Identifier: Apache-2.0
"""Reopen compressed operations using the table rather than generator internals."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
import hashlib,gzip,os,json,sys
from pathlib import Path
import numpy as np
from columns93 import ends
import sym85,sym87
from states import digest
HERE=Path(__file__).parent.resolve()
def read(p):return json.loads(Path(p).read_text())
def validate(q,record):
    assert q.shape==(1473,75) and q.dtype==np.uint8
    assert record['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
    rows=record['rows']
    assert [v['k'] for v in rows]==list(range(15))
    checked=ccx=killed=0;peak=0
    for row in rows:
        k=row['k'];f=(HERE/row['trace']).resolve()
        assert f.is_relative_to(HERE) and digest(f)==row['sha256']
        ops=json.loads(gzip.decompress(f.read_bytes()))
        x,y=ends(q,k)
        a=sym85.verify_trace(ops,x,y)
        b=sym87.replay(ops,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
        assert all(row[j]==v for j,v in a.items())
        assert a['ccx']==b['ccx'] and a['nq']==b['qubits']<=128
        assert a['checked']==b['checked']==2946 and a['killed']==a['mutations']==6
        assert b['z_pow']==row['z_pow']==row['hmr_residual']==0 and not any(b['errors'].values())
        assert not any(v[0].startswith('Z_POW') for v in ops)
        ccx+=a['ccx'];checked+=a['checked'];killed+=a['killed'];peak=max(peak,a['nq'])
    assert record['ccx']==ccx and record['max_nq']==peak
    assert checked==record['checked']==44190 and killed==record['killed']==90 and peak<=128
    return dict(word_sha256=record['word_sha256'],ccx=ccx,max_nq=peak,checked=checked,killed=killed,z_pow=0,hmr_residual=0,peak_host_bytes=peak_rss())
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    for arg in sys.argv[1:]:
        f=Path(arg).resolve()
        if f.is_dir():
            q=np.load(f/'fixture.npy',allow_pickle=False);p=f/'proof.json'
        else:
            q=np.load(f,allow_pickle=False)['angle_words'];p=f.parent/'proof/proof.json'
            if f.name=='best_submission.npz':p=f.parent/'proof_best.json'
        out=validate(q,read(p))
        print(f,out,flush=True)
if __name__=='__main__':main()
