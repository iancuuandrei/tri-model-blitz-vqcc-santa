# SPDX-License-Identifier: Apache-2.0
"""Make a circuit-free, portable source kit and a separate evidence archive."""
from pathlib import Path
import hashlib, json, zipfile
from prepare import ROOT,REPOS,SOURCE,KIT,PAIR,PROJECT,JET,sha
common=PROJECT.parent
skip={'ja_terms.py','jb_terms.py'}
scripts=['prepare.py','instrumentation.py','source_cache.py','post.py','coupled.py','env.sh','test_post.py','test_pair.py','validate.py',
         'process_build.py','prescreen.py','get_engine.py','provenance.py','meter.py','compare.py','costs.py','bundle.py','rebuild.sh','chart.py','reuse.py','report.py','sweep_early.py','expected.py','cross_draw.py','finalize.py']
def zipfiles(path,files):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(set(files)):
            assert f.is_file() and f.resolve().is_relative_to(common)
            assert f.suffix not in {'.kmb','.kmx','.npz','.so','.whl','.exe','.pyc','.pkl'}
            assert f.name not in skip
            z.write(f,f.relative_to(common).as_posix())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        print(path.name,len(z.namelist()),path.stat().st_size,sha(path))
def sources():
    files=[ROOT/x for x in scripts]+list((ROOT/'notices').glob('*'))
    files.extend([ROOT/'METHOD.md',ROOT/'REBUILD.md',ROOT/'NOTICE',ROOT/'LICENSE',ROOT/'provenance.json',ROOT/'receipts/archived_controls.json'])
    for name in ('manwithacat-voodoo','acceleratorer-vqcc','manwithacat-tools','google-vqcc-compilers','manwithacat-kickmix-engine','jakedamico-vqcc'):
        root=REPOS/name
        for doc in ('LICENSE','NOTICE'):
            if (root/doc).is_file():files.append(root/doc)
    files.extend((REPOS/'google-vqcc-compilers/src').glob('*.py'))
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
    files=[ROOT/x for x in ['METHOD.md','NOTICE','LICENSE','provenance.json','pair_test.json','test_post.log','gate_limits.csv','google_controls.json','scoring.json','tower_terms.json']]
    for name in ['README.md','REBUILD.md','results.json','resources.html','SHA256SUMS.txt']:
        if (ROOT/name).exists():files.append(ROOT/name)
    for name in ['hybrid','early']:
        path=ROOT/name
        files.extend(p for p in path.glob('*') if p.is_file() and p.suffix in ('.json','.log','.done','.qed'))
        for d in path.glob('post_*'):
            if d.is_dir():files.extend(p for p in d.iterdir() if p.suffix in ('.qed','.json','.csv'))
    files.extend((ROOT/'receipts').rglob('*.json'))
    files.extend((ROOT/'receipts').rglob('*.csv'))
    files.extend((ROOT/'qhdl').glob('*.json'))
    files.extend((ROOT/'notices').glob('*'))
    zipfiles(ROOT/'evidence.zip',files)
if __name__=='__main__':
    import sys
    if '--evidence' in sys.argv:evidence()
    else:sources()
