# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
def edit(path,*pairs):
    p=Path(path)
    text=p.read_text()
    for before,after in pairs:
        assert before in text,(path,before)
        text=text.replace(before,after)
    p.write_text(text,newline='\n')
def cut(path,left,right,body):
    p=Path(path);s=p.read_text()
    p.write_text(s[:s.index(left)]+body+s[s.index(right,s.index(left)):],newline='\n')
edit('post.py',("REPOS=ROOT.parents[2]/'00-alphaevolve-arena/research/sota_repos'","REPOS=ROOT/'vendor'"),("str(ROOT.parents[1]/'data/official')","os.getenv('VQCC_OFFICIAL',str(ROOT.parents[1]/'data/official'))"))
edit('instrumentation.py',("base.parents[2]/'00-alphaevolve-arena/research/sota_repos/","base/'vendor/"))
edit('prepare.py',("REPOS=PROJECT.parent/'00-alphaevolve-arena/research/sota_repos'","REPOS=ROOT/'vendor'"),("host=PROJECT/'data/official'","host=Path(os.environ.get('VQCC_OFFICIAL',PROJECT/'data/official')).resolve()"),("str(here.parents[2]/'data/official')","os.environ.get('VQCC_OFFICIAL',str(here.parents[2]/'data/official'))"))
cut('prepare.py','def unpack(','def prepare(','''def checked_sources():
    for k,h in json.loads((ROOT/'vendor_hashes.json').read_text()).items():
        assert k.startswith("vendor/") and sha(ROOT/k)==h,k
''')
cut('prepare.py','    # The Voodoo','    deny={','''    checked_sources()
    archive=REPOS/'syed'
    shutil.copytree(archive,out/'conf_build')
    native=out/'conf_build/dqi_source/src/pro1_controller_bundle/1_task'
    for k,sub in [('kickmix/kickmix.so','official/kickmix.so'),('verifiers/dqi/verify_submission_dqi.py','verifiers/dqi/verify_submission_dqi.py')]:
        (native/sub).parent.mkdir(exist_ok=True,parents=True)
        (native/sub).symlink_to(host/k)
    frozen=out/'fixed_input'
    shutil.copytree(REPOS/'jet',frozen)
''')
cut('source_cache.py','    pack=','    assert len(data)',"""    data={p:p.read_bytes() for p in (root/'controller_work').rglob('*') if p.is_file()}
""")
edit('test_v2_strikes.py',("Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b')","Path(__file__).resolve().parent"))
edit('validate.py',("VER=PROJECT/'data/official/verifiers/dqi/verify_submission_dqi.py'","HOST=Path(os.getenv('VQCC_OFFICIAL',PROJECT/'data/official')).resolve()\nVER=HOST/'verifiers/dqi/verify_submission_dqi.py'"),("KM=PROJECT/'data/official/kickmix/kickmix.so'","KM=HOST/'kickmix/kickmix.so'"),("SALTS=['','fusion-proof-A','fusion-proof-B']","SALTS=['','fusion-proof-A','fusion-proof-B','polarized-D','polarized-E']"),('1<=a.threads<=3','a.threads==2'),('        import dqi_fast_rank as rank',''),('rank.r_of_k(errs,official)','official.repetition_overhead(official.clopper_pearson_upper_bound(errs,102400))'),('default=1)','default=2)'))

