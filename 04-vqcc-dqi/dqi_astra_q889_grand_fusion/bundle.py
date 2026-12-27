# SPDX-License-Identifier: Apache-2.0
"""Make a circuit-free, portable source kit and a separate evidence archive."""
from pathlib import Path
import hashlib, json, zipfile
from prepare import ROOT,REPOS,SOURCE,KIT,PAIR,PROJECT,JET,sha
common=PROJECT.parent
skip={'ja_terms.py','jb_terms.py'}
scripts=[p.name for p in ROOT.glob('*.py')]+['env.sh','rebuild.sh','gf64_layout.json','tower_terms.json','scoring.json']
def zipfiles(path,files):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(set(files)):
            assert f.is_file() and f.resolve().is_relative_to(common),f
            assert f.suffix not in {'.kmb','.kmx','.npz','.so','.whl','.exe','.pyc','.pkl'}
            assert f.name not in skip
            z.write(f,f.relative_to(common).as_posix())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        print(path.name,len(z.namelist()),path.stat().st_size,sha(path))
def sources():
    files=[ROOT/x for x in scripts]+list((ROOT/'notices').glob('*'))
    files.extend([ROOT/'METHOD.md',ROOT/'NOTICE',ROOT/'LICENSE',ROOT/'provenance.json',ROOT/'receipts/reference.archived.json'])
    for name in ('manwithacat-voodoo','acceleratorer-vqcc','manwithacat-tools','google-vqcc-compilers'):
        root=REPOS/name
        for doc in ('LICENSE','NOTICE'):
            if (root/doc).is_file():files.append(root/doc)
    files.extend(REPOS/'google-vqcc-compilers/src'/f for f in ('cirq_gf2_tower.py','register_allocator.py'))
    files.extend((REPOS/'manwithacat-tools/scripts').glob('*.py'))
    files.extend([REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12'/f for f in ['dqi_source.zip','NOTICE','SOURCE.md']])
    files.extend(SOURCE/f for f in ('NOTICE','LICENSE','CREDITS.md','UPSTREAM.md'))
    files.extend((JET/'source_zip',JET/'frozen_entry.py',JET/'sources.json'))
    files.extend((KIT/'tools/dqi_public_cut18/kit.json',KIT/'tools/dqi_public_cut18/notebook/retain.py'))
    files.extend([PAIR/'LICENSE',PAIR/'NOTICE'])
    for d in ['runs','src','tools/dqi_pair_v12']:
        for p in (KIT/d).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.json','.dat') and p.name not in skip:files.append(p)
    zipfiles(ROOT/'source.zip',files)
def evidence():
    files=[ROOT/x for x in ('README.md','METHOD.md','NOTICE','LICENSE','provenance.json','pair_test.json','widths.csv','widths.json','scoring.json','selection.json','results.json','resources.html','SHA256SUMS.txt')]
    files.extend((ROOT/'receipts').rglob('*.json'))
    files.extend((ROOT/'notices').glob('*'))
    for part in ('fusion','fusion/post_0_8','fusion/width_merged','fusion/width_final','macros'):
        files.extend(p for p in (ROOT/part).glob('*') if p.is_file() and p.suffix in ('.json','.csv'))
    zipfiles(ROOT/'evidence.zip',files)
if __name__=='__main__':
    import sys
    if '--evidence' in sys.argv:evidence()
    else:sources()
