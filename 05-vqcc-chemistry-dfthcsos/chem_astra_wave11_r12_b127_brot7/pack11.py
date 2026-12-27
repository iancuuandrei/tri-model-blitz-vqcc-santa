# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import zipfile,hashlib,sys,json
root=Path(__file__).resolve().parent
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pack(path,files):
    with zipfile.ZipFile(path,'w') as z:
        for name,p in sorted(files.items()):
            record=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            record.create_system=3;record.external_attr=0o100644<<16
            buf=p if isinstance(p,bytes) else p.read_bytes()
            z.writestr(record,buf,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(path) as z:assert z.testzip() is None
    print(path,sha(path),len(files),flush=True)
def source():
    d=Path('src');comp=Path('compiler')
    names='adaptive angles angular boost build11 chemical codefit common compressed continuation copyfit deep13 density dual evaluate finish fit fresh frontier gate initialize integrated local measure moves normalize offset onebody orthant parity rank raw rebuild refine shrink solve sweep topology verify_inputs weights whiten'.split()
    files=[d/(f+'.py')for f in names]+[d/f for f in ('one.cc','official.sha256','official.sh','chemical.sh','LICENSE')]+list(d.glob('NOTICE*'))
    files+=[p for p in comp.iterdir() if p.suffix in ('.cc','.py') or p.name.startswith('NOTICE') or p.name=='LICENSE']
    out={p.as_posix():p for p in files}
    out.update({'README.md':Path('README.md'),'LICENSE':d/'LICENSE','NOTICE':Path('NOTICE'),'expected.json':Path('work/built.json')})
    for n,p in out.items():
        if n.endswith(('.py','.cc','.sh')):assert b'SPDX-License-Identifier: Apache-2.0' in p.read_bytes()[:256],n
    pack('release/source.zip',out)
if __name__=='__main__':source()
