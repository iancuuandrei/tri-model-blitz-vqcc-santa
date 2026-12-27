# SPDX-License-Identifier: Apache-2.0
"""Unpack our release and test preparation up to the native subprocess boundary.

Windows lacks sched_getaffinity. That one metadata field in the source-driver
log is marked empty here. We stop before launching native Kickmix. This test
does not simulate a shot or represent a second full tape generation.
"""
from pathlib import Path
import tempfile,subprocess,sys,zipfile,os,shutil,json
from prepare import sha,ROOT,PROJECT
def main():
    with tempfile.TemporaryDirectory(prefix='kit-',dir=ROOT/'tmp') as td:
        dest=Path(td)
        with zipfile.ZipFile(ROOT/'source.zip') as archive:archive.extractall(dest)
        new=dest/ROOT.relative_to(PROJECT.parent)
        shadow=new.parents[1]
        for item in ('kickmix/kickmix.so','verifiers/dqi/verify_submission_dqi.py'):
            p=shadow/'data/official'/item
            p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(PROJECT/'data/official'/item,p)
        def run(*a):
            subprocess.run([sys.executable,'-B',*a],cwd=new,check=True)
        run('prepare.py','fusion','--early')
        run('bootstrap.py','fusion')
        run('-c',"""import os,runpy,subprocess,sys
from pathlib import Path
if not hasattr(os,'sched_getaffinity'):os.sched_getaffinity=lambda pid: []
def boundary(argv,*a,**kw):
    assert argv[-1]=='fullnp' and Path(argv[3]).name=='component.py',argv
    print('Reached native source emission boundary',flush=True)
    return 0
subprocess.call=boundary
runpy.run_path(str(Path('fusion/run.py').resolve()),run_name='__main__')
""")
        driver=(new/'fusion/code/component.py').read_text(encoding='utf-8')
        compile(driver,'source-kit-component','exec')
        assert 'fusion_core.install(V7, CE, inst, a.out)' in driver
        assert 'atexit.register(scalar_events.install(' in driver
        assert 'atexit.register(held_scalar_handoffs.install(' not in driver
        ext=(new/'fusion/code/confluent_ext.py').read_text()
        assert 'ALIGNED = (6, 7, 8, 9' in ext and 'USE_JA = True' not in ext
        for d in ['code','fixed_input','conf_build']:
            assert not any(p.suffix in ('.kmx','.kmb','.npz') for p in (new/'fusion'/d).rglob('*'))
        # Exercise the external-source versions of post-compiler dependencies.
        (new/'tmp').mkdir(exist_ok=True)
        run('test_post.py')
        (ROOT/'receipts/kit-check.json').write_text(json.dumps(dict(source_sha256=sha(ROOT/'source.zip'),prepared=True,post_fixture=True,full_second_emission=False),indent=2))
if __name__=='__main__':main()
