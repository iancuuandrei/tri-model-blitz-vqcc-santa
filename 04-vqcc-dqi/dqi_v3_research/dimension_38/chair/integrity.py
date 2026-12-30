# SPDX-License-Identifier: Apache-2.0
"""Only --seal creates a manifest. Default is read-only and verifies both rounds."""
from helpers import *
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def listed():
    paths=set()
    for folder in (root,chair,com,root/'review',root/'deep',root/'choose',root/'bound',root/'fast'):
        paths.update(p for p in folder.iterdir() if p.is_file()and p.suffix.lower() in ('.md','.py','.cpp','.hpp','.h','.inc','.txt','.json'))
    for pat in ('*.json','*.jsonl','*.html','*.txt','oldB_38100.*','oldA_38601.*','sameB_*','pickB_*','cert_*','feedback*','wider.tsv','pilot/*/*'):
        paths.update(p for p in res.glob(pat) if p.is_file())
    return sorted(paths,key=lambda p:p.relative_to(root).as_posix())
def verify(p,m):
    seen=set()
    for line in m.read_text(encoding='utf-8-sig').splitlines():
        if not line:continue
        sha256,rel=line.split(None,1)
        file=(p/rel).resolve(strict=True)
        assert file.is_relative_to(p)and file not in seen and file.suffix.lower()!='.kmb'
        assert digest(file)==sha256,rel
        seen.add(file)
    return seen
def main():
    before=verify(old,old/'PROOFS.sha256')
    assert len(before)==139
    m=root/'EVIDENCE.sha256'
    if '--seal'in sys.argv:
        assert (root/'RESULTS.md').exists()and(res/'frontier.json').exists()
        with m.open('x',encoding='utf-8',newline='\n')as f:
            for p in listed():f.write(digest(p)+'  '+p.relative_to(root).as_posix()+'\n')
    seen=verify(root,m)
    print('VERIFIED R37',len(before),'R38',len(seen),'sha256',digest(m))
if __name__=='__main__':main()
