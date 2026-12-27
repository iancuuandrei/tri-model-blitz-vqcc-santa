# SPDX-License-Identifier: Apache-2.0
"""Create a deterministic, circuit-free source archive and an inventory."""
import hashlib,io,json,sys,zipfile
from pathlib import Path
src=Path('release')
helper=['test_scope.sh','allocation_test.py','wire_validation.py']
def admitted(p):
    rel=p.relative_to(src)
    if not p.is_file() or '__pycache__' in rel.parts:return False
    if len(rel.parts)==1:return p.name not in helper and p.suffix not in ('.log','.pyc')
    if rel.parts[0]=='stack':return rel.parts[1] in ('code','fixed_input')
    return rel.parts[0] in ('vendor','notices')
def sha(b):return hashlib.sha256(b).hexdigest()
def write(z,name,data):
    zi=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
    zi.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
    z.writestr(zi,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
def check(z):
    count=0
    for name in z.namelist():
        assert not name.startswith('/') and '..' not in Path(name).parts
        assert not name.lower().endswith(('.kmb','.kmx','.dll','.pyd','.exe','.npz','.so','.pyc')),name
        if name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(z.read(name))) as sub:count+=check(sub)
        count+=int(not name.endswith('/'))
    return count
def main():
    files=sorted(p for p in src.rglob('*') if admitted(p))
    inv={}
    with zipfile.ZipFile('source.zip','w') as z:
        for p in files:
            name=p.relative_to(src).as_posix()
            raw=p.read_bytes()
            if p.suffix=='.py' and len(p.relative_to(src).parts)==1:compile(raw,name,'exec')
            inv[name]=sha(raw);write(z,name,raw)
        write(z,'SOURCES.sha256',''.join(f'{v}  {n}\n' for n,v in inv.items()).encode())
    with zipfile.ZipFile('source.zip') as z:
        count=check(z)
        assert not z.testzip()
        assert 'LICENSE' in inv and 'NOTICE' in inv and 'sat_prove_polarized_gf16_r5.py' in inv
        for n,v in inv.items():assert sha(z.read(n))==v
        print(len(inv),'source files,',count,'including nested files. Archive SHA-256',sha(Path('source.zip').read_bytes()))
        if len(sys.argv)>1:
            out=Path(sys.argv[1]);out.mkdir(exist_ok=False);z.extractall(out)
if __name__=='__main__':main()
