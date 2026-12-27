# SPDX-License-Identifier: Apache-2.0
"""Audit source-package inventory and array-level evidence, without any gate inputs."""
from pathlib import Path
import hashlib,io,json,sys,zipfile,subprocess
from prepare import sha,ROOT,REPOS,SOURCE,KIT,PAIR,PROJECT,JET

def record():
    repos={}
    for name in ('acceleratorer-vqcc','manwithacat-voodoo','manwithacat-tools','google-vqcc-compilers','manwithacat-kickmix-engine'):
        repos[name]=subprocess.check_output(['git','--no-optional-locks','-C',str(REPOS/name),'rev-parse','HEAD'],text=True).strip()
    inputs={}
    host=PROJECT/'data/official'
    cfg=json.loads((ROOT/'fusion/input.json').read_text())
    for k,d in cfg['host_inputs'].items():assert sha(host/k)==d
    for p in (REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12/dqi_source.zip',JET/'source_zip',SOURCE/'LICENSE',SOURCE/'NOTICE',REPOS/'acceleratorer-vqcc/src/dqi/pro_q2_897/exp/inverse19_joint/layout.json',ROOT.parent/'dqi_neon_clean_q890/kernels/neon_kernels.py',ROOT.parent/'dqi_astra_google_tools_hybrid/prepare.py',ROOT.parent/'dqi_astra_google_tools_hybrid/post.py',ROOT.parent/'dqi_astra_bilinear_rank/README.md',ROOT.parent/'dqi_astra_bilinear_rank/emit.py',PROJECT/'dqi_arena/island_astra_gen3_zeroforney/reference.official.json'):
        inputs[p.relative_to(PROJECT.parent).as_posix()]=sha(p)
    assert sha(ROOT/'gf64_layout.json')==sha(REPOS/'acceleratorer-vqcc/src/dqi/pro_q2_897/exp/inverse19_joint/layout.json')
    gen={p.name:sha(p)for p in ROOT.iterdir()if p.is_file()and (p.suffix=='.py' or p.name in ('NOTICE','LICENSE','env.sh','rebuild.sh','gf64_layout.json','tower_terms.json','scoring.json','METHOD.md'))}
    rec=dict(repo_commits=repos,pinned_inputs=inputs,compiler_files=gen,host_sha256=cfg['host_inputs'],external_wheel_sha256=sha(next((ROOT/'engine').glob('*.whl'))))
    (ROOT/'provenance.json').write_text(json.dumps(rec,indent=2,sort_keys=True))

def check():
    total=[0]
    prefixes={}
    def audit(z,level):
        assert z.testzip() is None
        for n in z.namelist():
            assert not n.startswith(('/','\\')) and '..' not in Path(n).parts
            assert Path(n).suffix.lower() not in ('.kmx','.kmb','.kmb2','.so','.exe','.npz','.whl','.pyc','.dll','.pkl')
            assert Path(n).name not in {'ja_terms.py','jb_terms.py'}
            if n.endswith('/'):continue
            raw=z.read(n)
            if level==0 and n.endswith('.py') and Path(n).parent.name==ROOT.name:
                compile(raw,n,'exec')
                prefixes[Path(n).name]=hashlib.sha256(raw).hexdigest()
            if zipfile.is_zipfile(io.BytesIO(raw)):
                with zipfile.ZipFile(io.BytesIO(raw)) as inner:audit(inner,level+1)
            total[0]+=1
    with zipfile.ZipFile(ROOT/'source.zip') as z:audit(z,0)
    manifest=json.loads((ROOT/'provenance.json').read_text())
    assert {k:v for k,v in manifest['compiler_files'].items() if k.endswith('.py')}==prefixes
    result=dict(files_including_nested=total[0],entry_points=len(prefixes),sha256=sha(ROOT/'source.zip'),forbidden_files=0)
    (ROOT/'receipts/source-audit.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':(check if '--check' in sys.argv else record)()
