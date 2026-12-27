# SPDX-License-Identifier: Apache-2.0
"""Recreate the deterministic chemistry ZIP and check all bytes against the first run."""
import json,sys
from pathlib import Path
from archive import bundle,sha
def check(folder='best'):
    spec=json.loads(Path('expected.json').read_text())
    assert len(spec['members'])==16
    p=Path(folder)
    names=['submission.npz']+[f'angle_k_{i}.kmb' for i in range(15)]
    observed={n:sha(p/n) for n in names}
    bad=[n for n in names if observed[n]!=spec['members'][n]]
    if bad:raise ValueError('Different submission files: '+', '.join(bad))
    out=Path(folder+'.zip')
    bundle(out,[('dfthcsos/'+n,p/n) for n in names])
    report={'payload_equal':True,'members':observed,'sha256':sha(out),'zip_equal':sha(out)==spec['best_zip']}
    Path('repeat-zip.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['zip_equal'],'Recompression differs. Check Python and zlib versions.'
    print('16 identical files, exact ZIP',report['sha256'])
if __name__=='__main__':check(*sys.argv[1:])
