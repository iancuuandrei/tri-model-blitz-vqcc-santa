# SPDX-License-Identifier: Apache-2.0
"""Build a source-only distribution from a specific allowlist."""
import zipfile,sys,json,hashlib
from pathlib import Path
src=Path(__file__).parent.resolve()
local='''seed.py solve.py train.py accelerate.py expand.py hierarchy.py longfit.py charts.py quantize.py whiten.py trial.py metrics.py onefit.py retune.py rebuild.py pack.py'''.split()
m27='''LICENSE NOTICE NOTICE.astra NOTICE.fade NOTICE.previous raw.py density.py dual.py initialize.py fit.py shrink.py angular.py angles.py topology.py batch.py progressive.py polish.py rank.py evaluate.py gate.py refine.py one.cc onebody.py dead.py bound.py'''.split()
compiler='''LICENSE NOTICE NOTICE.upstream native.py official.sha256 archive.py kmb.py emit.py checkmutations.py ablation.py generic.py discover.py material.py linear.py planes.py support38.py pad.py finish.py relation.py cuts.cc discover_47_spaces.cc solve_47_walsh.cc relation.cc finish.cc pad.cc subalgebra.cc exacttail.inc tower.inc coldbuild.py'''.split()
local+=['secondary.py','complete.py','prepare.py','floor.py','blockfloor.py','invariance.py','receipt.py','LICENSE','NOTICE','README.md']
compiler+=['certify.sh']
def pack(path,extra=()):
    files=[*local,*['math27/'+n for n in m27],*['compiler/'+n for n in compiler],*extra]
    with zipfile.ZipFile(path,'w') as f:
        for name in sorted(files):
            assert name.endswith(('.md','.sha256','.py','.sh','.cc','.inc')) or Path(name).name.startswith(('NOTICE','LICENSE')),name
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            f.writestr(info,(src/name).read_bytes())
    with zipfile.ZipFile(path) as f:
        assert len(f.namelist())==len(set(files)) and f.testzip() is None
        print('source',len(files),hashlib.sha256(Path(path).read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':pack(sys.argv[1],sys.argv[2:])
