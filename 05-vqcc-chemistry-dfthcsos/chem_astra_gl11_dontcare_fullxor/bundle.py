# SPDX-License-Identifier: Apache-2.0
"""Make an allowlisted source-only distribution. Inputs are numerical arrays only."""
import sys,zipfile,os
from archive import write_zip,sha,dump
from pathlib import Path
import numpy as np
def create():
    files='''ablation.py all38.py alternate47.py archive.py bundle.py chem.py compiler.py discover.py emit.py finish.py
    fixture.py generic.py joint.py kmb.py linear.py material.py narrow.py native.py pad.py planes.py relation.py scan.py
    solve143.py stratified.py support38.py symmetry.py triangular.py verify_all.py
    cuts.cc discover_47_spaces.cc finish.cc masked.cc narrow.cc pad.cc rank_completion.cc relation.cc solve_47_walsh.cc
    subalgebra.cc exacttail.inc tower.inc verify.sh official.sha256 LICENSE NOTICE.upstream provenance.json.upstream
    guarded.npz boost.npz fixture.npz'''.split()
    files+= [s for s in ('METHOD.md','NOTICE','README.md','audit.py','gl_demo.py','refine.py') if Path(s).exists()]
    for p in files:
        assert Path(p).name==p and Path(p).is_file()
        if p.endswith('.npz'):
            with np.load(p,allow_pickle=False) as data:
                assert set(data.files)<=set('angle_words tree_edges U V W H1_I H2_I Hsym_lower err2'.split())
                assert all(data[x].dtype.kind in 'iuf' for x in data.files)
    write_zip('source.zip',[(f,f) for f in sorted(files)])
    dump('source-inventory.json',dict(archive=sha('source.zip'),files={f:sha(f)for f in sorted(files)}))
    print(len(files),'source archive',sha('source.zip'))
    if len(sys.argv)>1:
        dest=Path(sys.argv[1]);dest.mkdir()
        with zipfile.ZipFile('source.zip') as f:f.extractall(dest)
        assert sorted(p.name for p in dest.iterdir())==sorted(files)
        assert all(sha(dest/f)==sha(f)for f in files)
if __name__=='__main__':create()
