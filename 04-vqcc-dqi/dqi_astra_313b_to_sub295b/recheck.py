# SPDX-License-Identifier: Apache-2.0
"""Expand the release inside the designated workspace for a second build."""
from pathlib import Path
import zipfile,json,os,sys,shutil,hashlib
from prepare import sha,ROOT,PROJECT
dest=ROOT/'repro'
proj=dest/PROJECT.name
target=proj/'sota_strike'/ROOT.name
if '--check' not in sys.argv:
    if dest.exists():raise FileExistsError(dest)
    with zipfile.ZipFile(ROOT/'source.zip') as z:
        assert not any(Path(s).suffix in {'.kmb','.kmx','.dll','.so','.exe','.pkl'} or '..'in Path(s).parts or Path(s).is_absolute() for s in z.namelist())
        z.extractall(dest)
    for name in ('kickmix/kickmix.so','verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/__init__.py'):
        x=proj/'data/official'/name
        x.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(PROJECT/'data/official'/name,x)
    print(target)
else:
    result={}
    for s in ('fusion/full.kmb','fusion/local/retained.kmb','fusion/local/merged.kmb','fusion/local/packed.kmb','dqi.kmb'):
        a,b=sha(ROOT/s),sha(target/s)
        result[s]=dict(source_build=a,release_rebuild=b,identical=a==b)
    result['source_archive_sha256']=sha(ROOT/'source.zip')
    (ROOT/'receipts/rebuild.json').write_text(json.dumps(result,indent=2))
    print(result)
    assert all(v['identical']for v in result.values() if isinstance(v,dict))
