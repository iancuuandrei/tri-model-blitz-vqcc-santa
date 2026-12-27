# SPDX-License-Identifier: Apache-2.0
"""Verify the copied archives and seal separate experimental and admitted records."""
from admit import *
import numpy as np
from pathlib import Path
import tempfile

def verify_members(path,folder):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        members={'submission.npz'}|{f'angle_k_{k}.kmb' for k in range(13)}
        assert set(z.namelist())==members and len(z.namelist())==len(members)
        assert all(z.read(name)==(Path(folder)/name).read_bytes() for name in members)
def checked(src,dest):
    dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(src,dest)
    assert hashfile(src)==hashfile(dest)
def subset(folder,files):
    for f in files:checked(f,folder/f)
def validate_manifest(p):
    for row in (p/'SHA256SUMS.txt').read_text().splitlines():
        sha,name=row.split('  ',1)
        assert hashfile(p/name)==sha,name
def seal():
    R=Path('release')
    R.mkdir(exist_ok=True)
    a=Path('stage1_doublecliff_b8');b=Path('stage2_b7')
    b.mkdir(exist_ok=True)
    # First family remains available independently after the 46-copy promotion.
    admit('h3strict','source8.zip',a/'initial48')
    admit('strict46','source46.zip',a/'rank46')
    cert=read(a/'rank46/certificate.json')
    assert cert['score']<read(a/'initial48/certificate.json')['score']
    assert read('replay8/rebuild.json')['differences']==[] and read('replay8/rebuild46.json')['differences']==[]
    for name in ['h3strict','strict46']:
        assert hashfile(name+'.zip')==hashfile('replay8/'+name+'.zip')
        assert read(name+'.proof.json')==read('replay8/'+name+'.proof.json')
        verify_members(name+'.zip',name)
    assert read('source-audit.json')['source_sha256']==hashfile('source46.zip')
    admit('strict46','source46.zip',a)
    checked('METHOD.md',a/'METHOD.md')
    for f in ('best.zip','source.zip','METHOD.md'):checked(a/f,R/f)
    for f in ('source.zip','METHOD.md'):checked(a/f,b/f)
    diag=a/'tenbit_diagnostics'
    diag.mkdir(exist_ok=True)
    (diag/'README.md').write_text('# Ten-bit chemistry failures\n\nThe four compiled experiments demonstrate the full-XOR contract. All four fail the chemical gate. They have no certified score. Only the eight-bit, 11-address-bit families in the parent folder were certified.\n')
    for tag in ('ten46','ten37','low46','low37'):
        proof=read(tag+'.proof.json')
        assert proof['negative_rejections']==260 and proof['width']<=128 and len(proof['loaders'])==13
        assert all(x['arbitrary_word_bits']==48 and x['addresses']==1021 for x in proof['loaders'])
        verify_members(tag+'.zip',tag)
        checked(tag+'.zip',diag/(tag+'-FAILED_CHEMISTRY.zip'))
        for ext in ('.compile.json','.proof.json'):checked(tag+ext,diag/(tag+ext))
    manifest(diag)
    direct=read('final-metrics.json')
    assert direct['strict46/submission']['strict_metrics'] and direct['h3strict/submission']['strict_metrics']
    assert not any(direct[k]['strict_metrics'] for k in ('q7tight-measured','q7best-measured','q66try-measured','seven8-measured','lowcenter-measured'))
    for tag in ['q7tight','q7best','q7try','q7free']:
        checked(tag+'-measured.npz',b/'FAILED_CHEMISTRY'/(tag+'-measured.npz'))
    (b/'README.md').write_text('# Seven-bit diagnostics only\n\nNo 7-bit chart met both accuracy gates, so this folder has no loader family, submission ZIP, or official score. The four measured NPZs were generated here from the official Hamiltonian. They are research outputs. The shared source archive contains the full raw build and the optional seven-bit experiment. See README.md in source.zip.\n')
    (b/'results.json').write_text(json.dumps({k:v for k,v in direct.items() if v['brot']==7 or k=='b7seed'},indent=2))
    E=Path('evidence')
    E.mkdir(exist_ok=True)
    subset(E,['METHOD.md','official.sha256','environment.json','provenance.json','source-audit.json','shapes.json','initial-metrics.json','final-metrics.json'])
    for name in ('h3strict','strict46'):
        for f in (Path('receipts')/name).iterdir():checked(f,E/f)
        for suffix in ('.compile.json','.proof.json','.official.log','.official.err'):
            f=name+suffix;checked(f,E/'certified'/f)
    for tag in ('h3a','h3a-measured','h3a-deflate','h3a-v46','p186','p155','p139','p133','p133long0','p133long1','p129','p129long','signed46-gauge','signed46.compile','signed46.proof'):
        f=tag+'.json';checked(f,E/'certified'/f)
    for tag in ('ten46','ten37','low46','low37'):
        for suffix in ('.compile.json','.proof.json'):
            f=tag+suffix;checked(f,E/'tenbit'/f)
    for glob in ('seven*.json','c1*.json','c208.json','q66*.json','lowcenter*.json'):
        for f in Path('.').glob(glob):checked(f,E/'tenbit'/f)
    for glob in ('q7*.json','b7*.json'):
        for f in Path('.').glob(glob):checked(f,E/'sevenbit'/f)
    for f in ('base9.json','base9-measured.json','chain9.json','pair9.json','h4b.json'):checked(f,E/'screen'/f)
    for tag in ('rebuild.json','rebuild46.json','run.log','run.err','extend.log','extend.err','final46.log','final46.err','expected.json','expected46.json','h3strict.proof.json','strict46.proof.json'):
        checked('replay8/'+tag,E/'clean-rebuild'/tag)
    for d,name in [(a/'initial48','bank48'),(a/'rank46','rank46')]:
        for f in ('certificate.json','SHA256SUMS.txt'):checked(d/f,E/'certified'/name/f)
    for tag in ('cold7','grid7','finish7','cone9','cone7','tight','raw','density','grid9','finish-base','b7cont','gridstage2','q7final','free7','freefinish','polishfree','tight7','floor7','floor8','tightfloor','metrics8','finalmetrics','deflate','wlong','h3compile','h3finish','h3proof','compress46','signfold','w129','w129b','h4b','ten46check','ten37check','ten37run','ten46run','low10','tenlow'):
        for ext in ('.log','.err'):
            f=Path(tag+ext)
            if f.exists():checked(f,E/'logs'/f.name)
    (E/'README.md').write_text('# Evidence index\n\nThe release is strict46. The earlier admitted family is h3strict. Use receipts/ for the original JSON, peak KiB, affinity, seeds and before/after hashes. The certified/ folder contains the serialized-circuit proofs, mutation results, counted gates and coefficient search. The signed46 comparison is a symbolic test only. The clean-rebuild/ folder contains the two byte comparisons and replay logs.\n\nThe tenbit/ and sevenbit/ folders are accuracy diagnostics. Read final-metrics.json for official math readbacks. An empty brot on a continuous row denotes exact eigenvectors, not a scored submission. The logs/w129.err assertion is the discarded early parity run. The corrected run is w129b for the selected three-check table. Resource lines marked reserved refer to the PyTorch allocator in that process.\n')
    manifest(E)
    archive(R/'evidence.zip',[(f,f.relative_to(E).as_posix())for f in E.rglob('*')if f.is_file()])
    checked(R/'evidence.zip',a/'evidence.zip')
    archive(b/'evidence.zip',[(f,f.relative_to(E).as_posix()) for f in E.rglob('*') if f.is_file() and (f.parent.name=='sevenbit' or f.name in ['environment.json','official.sha256','final-metrics.json','shapes.json','provenance.json','b7cont.log','gridstage2.log','q7final.log','free7.log','freefinish.log','polishfree.log','tight7.log','tightfloor.log','floor7.log'])])
    for p in (a,b,R):manifest(p)
    for p in (a,b,R,a/'initial48',a/'rank46',diag,E):validate_manifest(p)
    verify_members(R/'best.zip','replay8/strict46')
    for name in ['source.zip','evidence.zip']:
        with zipfile.ZipFile(R/name) as z:
            assert z.testzip() is None
            assert len(z.namelist())==len(set(z.namelist()))
            assert all(not n.startswith('/') and '..' not in n.split('/') for n in z.namelist())
            print(name,len(z.namelist()))
    with zipfile.ZipFile(R/'source.zip') as z:
        assert {'NOTICE','LICENSE','README.md','complete46.py','rebuild.py','research.py'}<=set(z.namelist())
        assert not any(n.endswith(('.npz','.npy','.pkl','.exe','.dll','.kmb','spaces.json'))for n in z.namelist())
        for n in z.namelist():
            if n.endswith(('.py','.cc','.sh')):assert b'SPDX-License-Identifier: Apache-2.0' in z.read(n)[:250]
    print('Release verified',cert)
    print((R/'SHA256SUMS.txt').read_text())
if __name__=='__main__':seal()
