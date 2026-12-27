# SPDX-License-Identifier: Apache-2.0
"""Run the unmodified qhdl.py against the supplied, pinned control as a read-only input."""
import os, json, hashlib, subprocess, sys
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parent/'dqi_astra_google_tools_hybrid'
audit=out/'audit'
qt=out.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'
source=base/'dqi.kmb'
with source.open('rb') as f: identity=hashlib.file_digest(f,'sha256').hexdigest()
info=json.loads((base/'hybrid/post_0_8/merged.resources.json').read_text())
assert identity==info['sha256']=='5cfa785fdfe86aefbd1ea0d0b4310b8e3ea6dfedd7120559998bc906c7e68ff8'
# Provide stage offsets as a workbench cache, including both all-classical edges.
cache=audit/'_diff/regions'
cache.mkdir(parents=True,exist_ok=True)
(cache/(identity[:12]+'.json')).write_text(json.dumps(dict(tag_regions=[dict(path='hybrid/'+r['stage'],depth=0,start=r['start'],end=r['stop']) for r in info['stages']])))
os.environ.update(QHDL_WORK=str(audit),QHDL_OUTPUTS=str(audit),QHDL_OFFICIAL_ROOT=str(out.parents[1]/'data/official'),
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR=str(audit),TEMP=str(audit),TMP=str(audit))
for verb,args in [('census',['--proof','local','--sampled','0','--all']),('retain',['--task','dqi','--out',str(audit/'products'),'--all']),('measure-out',['--task','dqi','--dry-run','--all']),('measure-first',['--all'])]:
    if len(sys.argv)>1 and verb not in sys.argv[1:]: continue
    with (audit/(verb+'.txt')).open('wb') as log:
        print(verb,flush=True)
        run=subprocess.run([sys.executable,'-I','-B','-X','utf8',str(qt/'qhdl.py'),verb,'-c',str(source)]+args,stdout=log,stderr=subprocess.STDOUT,cwd=out)
    print(verb,run.returncode,(audit/(verb+'.txt')).read_text(encoding='utf8',errors='replace')[:560],flush=True)
