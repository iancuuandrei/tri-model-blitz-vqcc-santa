# SPDX-License-Identifier: Apache-2.0
"""Isolated controller audit from the pinned #76 archive. No serialized circuit."""
from pathlib import Path
import hashlib,sys,zipfile,os,shutil,json,re
root=Path(__file__).resolve().parents[1]
src=root.parent.parent/'dqi_astra76_grandfusion_q889'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def patch(p,old,new):
    s=p.read_text(encoding='utf-8')
    assert s.count(old)==1,(p,old)
    p.write_text(s.replace(old,new),encoding='utf-8',newline='\n')
def prepare(folder):
    assert re.fullmatch('check[0-9]+',folder)
    dst=root/'tmp'/folder
    arc=src/'source.zip'
    assert sha(arc)=='bd68529feedb8bac9805ccf1291addd5bb4111ac7cad10e72ec4189ec2ebb969'
    with zipfile.ZipFile(arc)as z:
        names=z.namelist()
        assert 'stack/code/component.py' in names and all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in names)
        dst.mkdir(exist_ok=False)
        z.extractall(dst)
    mod='sweep76.py'
    shutil.copyfile(root/'s3'/mod,dst/mod)
    shutil.copyfile(root/'s3'/'joint76.py',dst/'joint76.py')
    file=dst/'stack/code/component.py'
    s=file.read_text();assert s.count('c = b.finish_circuit()')==1
    s=s[:s.index('c = b.finish_circuit()')]
    assert 'to_file('not in s
    s+="""
assert b.num_allocated_qubits==840
assert max(z['peak'] for z in b.stages)==889
assert [sum(q[3] for q in log) for reverse,log in wave3.r40audit]==[15,21]
print('RAW_LEDGER40',len(b.charges),wave3.r40audit,flush=True)
(a.out/'summary40.json').write_text(json.dumps(dict(width=889,raw_T=len(b.charges),waves=wave3.r40audit,stages=b.stages),indent=2))
"""
    file.write_text('# Modified #76 for R40. Audit only. See NOTICE.\n'+s,encoding='utf-8',newline='\n')
    patch(dst/'polarized_gf16_kernels.py','    install_converter_hooks(f)\n    install_extractor_hooks(ce)','''    install_converter_hooks(f)
    # R40 independent sweep verification. No change to the binding of the other stages.
    import sweep76
    global r40audit
    r40audit=[]
    sweep76.install(f,sys.modules[__name__],audit=lambda reverse,log:r40audit.append((bool(reverse),[list(k)+[v]for k,v in sorted(log.items())])))
    install_extractor_hooks(ce)'''.replace('import sweep76','import sweep76, sys'))
    patch(dst/'run76.sh','high=380M; max=400M','high=330M; max=364M')
    patch(dst/'run76.sh','RAYON_NUM_THREADS=2','RAYON_NUM_THREADS=1')
    patch(dst/'run76.sh','CPUQuota=200%','CPUQuota=100%')
    patch(dst/'arena76.cpp','    int fd=open("/var/tmp",O_TMPFILE|O_RDWR|O_CLOEXEC,0600);',r'''    // R40. Scratch inside the isolated working directory only.
    char name[4096];
    auto dir=std::getenv("TMPDIR");
    if(!dir || std::snprintf(name,sizeof(name),"%s/r40.XXXXXX",dir)>=int(sizeof(name)))return nullptr;
    int fd=mkstemp(name);
    if(fd>=0){
        int no=ftruncate(fd,n);
        if(unlink(name)!=0||no!=0){close(fd);return nullptr;}
    }''')
    patch(dst/'arena76.cpp','    if(ftruncate(fd,n)) { close(fd); return nullptr; }','    // Sized before unlink on DrvFS.')
    with (dst/'NOTICE').open('ab') as t:t.write(b'\nDQI R40, 30 December 2026. Nonserializing audit. Changed arena76.cpp, run76.sh, stack/code/component.py, polarized_gf16_kernels.py. Added sweep76.py and joint76.py (Apache-2.0).\n')
    manifest=dst/'SOURCES.sha256'
    files=[line.split('  ',1)[1]for line in manifest.read_text().splitlines()]+[mod,'joint76.py']
    manifest.write_text(''.join(f'{sha(dst/name)}  {name}\n'for name in files),encoding='utf-8',newline='\n')
    print(folder,len(names),sha(dst/mod),sha(manifest),flush=True)
if __name__=='__main__':prepare(sys.argv[1])
