# SPDX-License-Identifier: Apache-2.0
"""Create gated source variant from pinned #76 and the qualified sweep."""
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
def read(p):return json.loads(p.read_text(encoding="utf-8"))
gate=read(root/'results/weighted40.json')['VERIFIED_isolated']
assert gate['test_rows']>=100000 and gate['inputs']['exceptional']==gate['errors']==0
assert gate['all_mask_coeffs']==88473600 and gate['old']-gate['new']==gate['saving']==977 and gate['peak']==889
dry=root/'tmp/check02'
audit=read(dry/'stack/summary40.json')
assert audit['width']==889 and audit['raw_T']==326113-977
assert [sum(q[3] for q in log) for reverse,log in audit['waves']]==[15,21]
for mod in ['sweep76.py','joint76.py']:
    assert sha(root/'s3'/mod)==sha(dry/mod)==gate['code'][mod]
arc=src/'source.zip'
assert sha(arc)=='bd68529feedb8bac9805ccf1291addd5bb4111ac7cad10e72ec4189ec2ebb969'
dst=root/'candidate'
with zipfile.ZipFile(arc) as z:
    names=z.namelist()
    assert len(set(names))==len(names) and all(not Path(k).is_absolute() and '..' not in Path(k).parts and Path(k).suffix.lower() not in ('.kmx','.kmb') for k in names)
    dst.mkdir(exist_ok=False)
    z.extractall(dst)
for k in ['arena76.cpp','polarized_gf16_kernels.py','sweep76.py','joint76.py']:
    shutil.copyfile(dry/k,dst/k)
patch(dst/'stack/code/component.py','c = b.finish_circuit()','''# R40. Stop prior to serialization if coverage, width or charges have drifted.
assert b.num_allocated_qubits==840 and max(z['peak'] for z in b.stages)==889
assert [sum(q[3] for q in log) for reverse,log in wave3.r40audit]==[15,21]
assert len(b.charges)==325136
(a.out/'summary40.json').write_text(json.dumps(dict(width=889,raw_T=len(b.charges),waves=wave3.r40audit,stages=b.stages),indent=2))
c = b.finish_circuit()''')
patch(dst/'resources55.py','converter=42194','converter=41969')
patch(dst/'resources55.py','converter_return=47038','converter_return=46286')
patch(dst/'run76.sh','high=1968M; max=2048M;','high=2944M; max=3072M; elif [[ "$1" == native ]]; then high=944M; max=1024M;')
patch(dst/'run76.sh','high=380M; max=400M','high=330M; max=364M')
patch(dst/'validate.py',"'2147483648' if a.kind=='official' else '419430400'","'3221225472' if a.kind=='official' else '1073741824'")
patch(dst/'arena76.cpp','namespace {','''#ifdef CLI76
#define FILE_LIMIT40 (768ULL<<20)
#else
#define FILE_LIMIT40 (64ULL<<20)
#endif
namespace {''')
p=dst/'arena76.cpp'
s=p.read_text()
assert s.count('n>=(64ULL<<20)')==2
p.write_text(s.replace('n>=(64ULL<<20)','n>=FILE_LIMIT40'),encoding='utf-8',newline='\n')
p=dst/'paged_new.cpp'
patch(p,'512ULL << 20','768ULL << 20')
s=p.read_text()
s=s[:s.index('    // A private,')]+'''    // R40. Size a private temporary file before unlink on DrvFS.
    char name[4096];
    auto dir=std::getenv("TMPDIR");
    if(!dir || std::snprintf(name,sizeof(name),"%s/new40.XXXXXX",dir)>=int(sizeof(name)))throw std::bad_alloc();
    int fd=mkstemp(name);
    if(fd<0) throw std::bad_alloc();
    int no=ftruncate(fd,n);
    if(unlink(name)!=0 || no!=0){close(fd);throw std::bad_alloc();}
'''+s[s.index('    void* p=mmap'):]
p.write_text(s,encoding='utf-8',newline='\n')
edits=['stack/code/component.py','resources55.py','run76.sh','validate.py','arena76.cpp','paged_new.cpp','polarized_gf16_kernels.py']
for k in edits:
    p=dst/k
    s=p.read_text(encoding='utf-8')
    i=s.index('\n')+1 if s.startswith('#!') else 0
    p.write_text(s[:i]+('//'if k.endswith('.cpp')else '#')+' Modified for DQI R40 on 2026-12-30. See NOTICE.\n'+s[i:],encoding='utf-8',newline='\n')
with (dst/'NOTICE').open('ab') as t:t.write(('\nDQI R40, 30 December 2026. Modified '+', '.join(edits)+'. Added sweep76.py and joint76.py (Apache-2.0). Paired S3 evaluations, joint polarized correction, resource assertions and memory scopes. No change to external verifier or engine.\n').encode())
manifest=dst/'SOURCES.sha256'
files=[line.split('  ',1)[1]for line in manifest.read_text().splitlines()]+['sweep76.py','joint76.py']
manifest.write_text(''.join(f'{sha(dst/name)}  {name}\n'for name in files),encoding='utf-8',newline='\n')
print('R40 source prepared',len(files),sha(manifest))
