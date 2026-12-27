# SPDX-License-Identifier: Apache-2.0
"""Create a deterministic code-only archive and extract it without any caches."""
from pathlib import Path
import zipfile,hashlib,sys,json,shutil
root=Path(__file__).resolve().parent
src=root/'source'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def members():
    keys='''README.md METHOD.md LICENSE NOTICE activation.py affine_erase.py angles.py audit_rows.py binary.py bm.py bounded.py branches.py build.py check.sh class_opt.py clifford.py comparison.py core.py domain.py endpoint.py find_support.py folded.py formulae.py fourbank.py front.py h1.py hsearch.py lanes.py ledger.py logic.py numeric.py oracle.py polynomial.py prefix.py program.py projectsearch.py proof_rewrites.py rankfit.py rare.py rebuild.py reproduce.ps1 residue.py router.py scale.py screen.cpp screen.py searchfit.py shears.py stream.py verify_logic.py w23.py expected.sha256'''.split()
    keys.extend(p.relative_to(src).as_posix() for folder in ('LICENSES','vendor') for p in (src/folder).rglob('*') if p.is_file())
    return sorted(keys)
def write(p,content):
    p.write_text(content,encoding='utf8',newline='\n')
def pack():
    build=src/'output'
    keys=members()
    write(src/'expected.sha256',''.join(f'{sha(build/n)}  output/{n}\n' for n in ('invsqrt.kmb','invsqrt.kmx','parent.kmx')))
    write(src/'MANIFEST.sha256',''.join(f'{sha(src/n)}  {n}\n' for n in keys))
    keys.append('MANIFEST.sha256')
    target=root/'source.zip'
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in sorted(keys):
            p=src/n
            assert p.suffix.lower() not in {'.kmb','.kmx','.json','.pyd','.so','.dll','.exe','.npz','.pyc'}
            assert p.resolve().is_relative_to(src)
            info=zipfile.ZipInfo(n,(2026,12,26,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if n.endswith('.sh') else 0o100644)<<16
            z.writestr(info,p.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    write(root/'source.zip.sha256',sha(target)+'  source.zip\n')
    dest=root/'clean'
    assert not dest.exists()
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and sorted(z.namelist())==sorted(keys)
        z.extractall(dest)
    print(len(keys),sha(target))
def check():
    out=src/'output'
    new=root/'clean'/'output'
    diff={}
    for n in ('parent.kmx','invsqrt.kmx','invsqrt.kmb','build.json','stages.json','comparison.json','row_audit.json'):
        a,b=out/n,new/n
        assert a.read_bytes()==b.read_bytes(),n
        diff[n]=sha(a)
    for n in ('invsqrt.kmb','invsqrt.kmx','parent.kmx','build.json'):
        assert (src/'alternative'/n).read_bytes()==(root/'clean'/'alternative'/n).read_bytes()
    with zipfile.ZipFile(root/'source.zip') as z:
        assert not z.testzip()
        assert all((root/'clean'/n).read_bytes()==z.read(n) for n in z.namelist())
        doc=dict(zip_sha256=sha(root/'source.zip'),members=len(z.namelist()),verified_files=diff,alternative_byte_equal=True,
            alternative_sha256=sha(src/'alternative'/'invsqrt.kmb'),byte_identical=True)
    write(root/'rebuild_receipt.json',json.dumps(doc,indent=2)+'\n')
    print(doc)
if __name__=='__main__': {'pack':pack,'check':check}[sys.argv[1]]()
