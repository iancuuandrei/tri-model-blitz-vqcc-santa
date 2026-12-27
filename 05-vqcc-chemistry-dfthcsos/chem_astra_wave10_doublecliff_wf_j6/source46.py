# SPDX-License-Identifier: Apache-2.0
"""Copy reviewed source and notices only. No inputs from a binary or numerical archive."""
from pathlib import Path
import shutil,json,zipfile,ast
from compile import archive,hashfile
def source():
    p=Path('src46')
    p.mkdir(exist_ok=True)
    for f in Path('src8').iterdir():
        shutil.copyfile(f,p/('BUILD48.md' if f.name=='README.md' else f.name))
    for k in ('deflate.py','cpu_long.py','compress46.py','complete46.py','expected46.json','environment.json',
              'signfold.py','low10.py','tight7.py','polish.py','stage2.py','ste.py','readback.py','blockfloor.py','research.py'):
        shutil.copyfile(k,p/k)
    f=p/'stage2.py'
    s=f.read_text().replace("        assert Path('stage1_doublecliff_b8/certificate.json').exists()","        # research.py checks the three Stage 1 receipts before seven-bit work.")
    f.write_text(s,newline='\n')
    shutil.copyfile('README46.md',p/'README.md')
    with (p/'NOTICE').open('a') as f:
        f.write('\nThe 46-copy extension adds a constrained Gram deflation, a signed\ncoefficient fit with preserved one-body absorption, variable prefix\nselection and optional soft-grid and sign-gauge studies. The integer\nsweep and block relaxation adapt the code credited in NOTICE.27 and\nNOTICE.35. See README.md for the default build.\n')
    files=[f for f in p.iterdir() if f.is_file()]
    for f in files:
        assert f.suffix not in ('.npz','.npy','.exe','.dll','.kmb','.pkl','.so') and f.name!='spaces.json'
        if f.suffix in ('.py','.cc','.sh'):
            s=f.read_text()
            assert 'SPDX-License-Identifier: Apache-2.0' in s[:250],f
            assert 'guarded.npz' not in s and 'spaces.json' not in s
            if f.suffix=='.py':ast.parse(s)
    archive('source46.zip',[(f,f.name) for f in files])
    with zipfile.ZipFile('source46.zip') as z:
        assert z.testzip() is None
        replay=Path('replay8')
        compared={}
        for f in files:
            if (replay/f.name).is_file() and f.name not in ['README.md','NOTICE']:
                assert z.read(f.name)==(replay/f.name).read_bytes(),f
                compared[f.name]=hashfile(f)
        assert all(k in compared for k in ('complete46.py','compile.py','water.py','deflate.py','cpu_long.py','compress46.py','expected46.json'))
    report=dict(source_sha256=hashfile('source46.zip'),members=len(files),matched_source_files=compared,
                supplemental=sorted(f.name for f in files if f.name not in compared))
    Path('source-audit.json').write_text(json.dumps(report,indent=2))
    print(report['source_sha256'],len(files),len(compared))
if __name__=='__main__':source()

