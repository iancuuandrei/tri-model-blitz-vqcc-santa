# SPDX-License-Identifier: Apache-2.0
"""Make DrvFS temporary buffers anonymous only after mmap succeeds."""
from archive36 import *
def changes(c):
    assert c.count('        char file[4096];')==1
    c=c.replace('        char file[4096];\n','')
    c=c.replace('    int fd=open(dir,','    char file[4096]={};\n    int fd=open(dir,')
    c=c.replace('        if(fd>=0 && unlink(file)) {close(fd);std::abort();}\n','')
    c=c.replace('if(ftruncate(fd,n)) { close(fd);','if(ftruncate(fd,n)) { close(fd); if(file[0]) unlink(file);')
    c=c.replace('file"); close(fd); throw','file"); close(fd); if(file[0]) unlink(file); throw')
    c=c.replace('    close(fd);\n    if(p==MAP_FAILED)', '    close(fd);\n    if(file[0] && unlink(file))std::abort();\n    if(p==MAP_FAILED)')
    assert c.count('if(file[0] && unlink(file))')==1
    return c
def main():
    src=ROOT/'source36.zip';dst=ROOT/'source36b.zip'
    assert sha(src)=='e5b2e9ffc4a55a07f80eef7cc84e5fdfa0ef932bc8d5643aa30ad83ffcdc049e'
    assert not dst.exists()
    with zipfile.ZipFile(src) as z:
        mods={n:changes(z.read(n).decode()).encode()for n in ('arena76.cpp','paged_new.cpp')}
        mods['NOTICE']=z.read('NOTICE')+b'R36b. Workspace-local DrvFS buffers are unlinked after mapping. Unchanged gate algorithm.\n'
        members=[n for n in z.namelist() if n!='SOURCES.sha256']
        digest=lambda k:hashlib.sha256(mods.get(k,z.read(k))).hexdigest()
        mods['SOURCES.sha256']=''.join(digest(n)+'  '+n+'\n'for n in members).encode()
        folders=[ROOT/f for f in ('candidate','rebuild')]
        for p in folders:
            assert not (p/'stack/full.kmb').exists() and not (p/'dqi.kmb').exists()
            assert 'Failed to allocate' in (p/'build36.log').read_text(encoding='utf-8-sig')
            for n in mods:assert (p/n).read_bytes()==z.read(n)
        with zipfile.ZipFile(dst,'x',zipfile.ZIP_DEFLATED) as out:
            for n in z.namelist():
                buf=mods.get(n,z.read(n))
                out.writestr(zipfile.ZipInfo(n,(2026,12,29,0,0,0)),buf,compress_type=zipfile.ZIP_DEFLATED)
        for p in folders:
            for n,buf in mods.items():(p/n).write_bytes(buf)
    print('VERIFIED',sha(dst))
if __name__=='__main__':main()
