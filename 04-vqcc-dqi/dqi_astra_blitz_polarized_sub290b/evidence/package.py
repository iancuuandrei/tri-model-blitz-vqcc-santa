# SPDX-License-Identifier: Apache-2.0
"""Package the source, excluding all build directories and generated gate IR."""
import hashlib,io,zipfile,sys,json
from pathlib import Path
root=Path(__file__).resolve().parent
src=root/'release'
d=src/'04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap'
def safe_zip(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for i in z.infolist():
            assert not str(i.filename).startswith('/') and '..' not in Path(i.filename).parts
            assert Path(i.filename).suffix not in ('.kmx','.kmb','.exe','.dll','.so','.pyc'),i.filename
            if i.filename.endswith('.zip') or i.filename.endswith('/source_zip'):safe_zip(z.read(i))
def sha(b):return hashlib.sha256(b).hexdigest()
def package(dest):
    names=['NOTICE','LICENSE','build.ps1','README.md','expected.sha256','METHOD.md','package.py']
    files=[src/x for x in names if (src/x).is_file()]
    files+=list((src/'00-alphaevolve-arena').rglob('*'))+[x for x in d.iterdir() if x.is_file() and x.suffix not in ('.log','.kmb','.kmx')]
    files+=list((d/'notices').rglob('*'))
    files+=[x for x in (src/'research').rglob('*') if x.suffix in ('.py','.cpp','.json','.jsonl','.md','.txt')]
    files=sorted(set(x for x in files if x.is_file()))
    index=[]
    def add(z,name,data):
        t=zipfile.ZipInfo(name,date_time=(2026,12,26,0,0,0))
        t.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
        z.writestr(t,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    with zipfile.ZipFile(dest,'w') as z:
        for p in files:
            n=p.relative_to(src).as_posix()
            b=p.read_bytes()
            assert p.suffix not in ('.kmx','.kmb','.pyc','.exe','.dll','.so')
            index.append(f'{sha(b)}  {n}\n')
            add(z,n,b)
        add(z,'SOURCE_SHA256.txt',''.join(index).encode())
    data=dest.read_bytes()
    safe_zip(data)
    print(dest,len(files),len(data),sha(data),flush=True)
if __name__=='__main__':package(root/(sys.argv[1] if len(sys.argv)>1 else 'source.zip'))
