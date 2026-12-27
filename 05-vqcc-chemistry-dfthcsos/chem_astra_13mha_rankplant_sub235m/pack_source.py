# SPDX-License-Identifier: Apache-2.0
"""Package only source, licenses and instructions. Never include a fitted input."""
from archive import bundle,sha
from pathlib import Path
import sys,zipfile
files="""REBUILD.md LICENSE NOTICE NOTICE.astra rebuild.ps1 raw.py angles.py dual.py rank.py fit.py regular.py qat.py one.cc onebody.py evaluate.py measure.py positive.py positive_train.py chains.py experiment.py joint.py refit.py serialize.py wide.py solver/group.py solver/emit.py solver/fast_meet.cc prove.py prove512.cc validate.py archive.py compile.sh env.sh admit.sh""".split()
if __name__=='__main__':
    dest=Path('source.zip')
    bundle(dest,[(q,Path(q)) for q in files])
    print('source.zip',sha(dest),len(files),flush=True)
    if len(sys.argv)>1:
        out=Path(sys.argv[1])
        out.mkdir()
        with zipfile.ZipFile(dest) as z:z.extractall(out)
        assert all((out/f).read_bytes()==Path(f).read_bytes() for f in files)
