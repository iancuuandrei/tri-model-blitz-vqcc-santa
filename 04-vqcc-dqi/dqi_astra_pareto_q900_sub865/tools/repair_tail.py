# SPDX-License-Identifier: Apache-2.0
"""Extend the confluent extractor to earlier tails, retain previous candidate separately."""
from pathlib import Path
import sys,os,zipfile,hashlib,time,subprocess,json
from verify_portable import cap
from package import add,check
base=Path(__file__).resolve().parents[1]
w=base/'fix'; src=w/'src';e=w/'evidence';rel=w/'release'
old=base/'release/source.zip'
def js(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(b):return hashlib.sha256(b).hexdigest()
def save(p,r):
    with p.open('x') as out:json.dump(r,out,indent=2)
def source(expect=''):
    assert sha(old)==js(base/'evidence/portable-archive.json')['sha256']
    with zipfile.ZipFile(old) as z:
        f={k:z.read(k) for k in z.namelist() if k!='SHA256SUMS'}
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,n=line.split('  ',1);assert digest(f[n])==h
    def patch(path,a,b):
        data=f[path].decode()
        assert data.count(a)==1,(path,a)
        f[path]=data.replace(a,b).encode()
    file='stack/code/confluent_ext.py'
    patch(file,'JMIN = 17','JMIN = 13  # Extend checks to slots 13 and 15 for early termination.')
    patch(file,'SKIP_SLOT17 = True   # no tail test at slot 17 (t = 17 is already a declared failure: key fails at t = 17 by design)','SKIP_SLOT17 = False  # Historical marker. The active cutoff is Ext.FIRST_TEST.')
    patch(file,'FIRST_TEST = 17   # first-slot tail tests at 19, 21, .., 33 (t = 17 is a declared failure)','FIRST_TEST = JMIN  # Odd slots 13 through 31.')
    patch(file,'RIPPLE_SLOTS = tuple(range(31, 14, -2))','RIPPLE_SLOTS = tuple(range(31, Ext.FIRST_TEST - 3, -2))\nassert RIPPLE_SLOTS[-1] == Ext.FIRST_TEST - 2')
    patch('build.ps1',js(base/'evidence/prescreen.json')['circuit_sha256'],expect)
    patch('REBUILD.md','The compiler uses the original exceptional-pivot and low-weight conventions.', 'The extractor tests for termination at odd slots 13 through 31. The reverse head swaps continue through slot 11, and the previous-flag logic cancels their measurement phases. This adds coverage for earlier termination, including a weight-14 regression in the prior 17-slot build. The inherited exceptional-pivot conventions and the cutoff below weight 14 still limit coverage.')
    f['NOTICE']+=b'\nEarly termination support, December 26 2026. Apache-2.0.\nThe active confluent extractor starts tail protection at slot 13.\nIts paired head ripple starts at slot 31 and ends at slot 11.\n'
    f['SHA256SUMS']=''.join(f'{digest(f[n])}  {n}\n' for n in sorted(f)).encode()
    return f
def writepkg(f,p,dest):
    with zipfile.ZipFile(p,'x') as z:
        for name,value in sorted(f.items()):add(z,name,value)
    with zipfile.ZipFile(p) as z:
        assert not z.testzip()
        total=check(z)
        assert all(z.read(k)==v for k,v in f.items())
        dest.mkdir(exist_ok=False)
        z.extractall(dest)
        return dict(sha256=sha(p),members=len(f),files_including_nested=total,bytes=p.stat().st_size,base_source=sha(old))
def build():
    w.mkdir(exist_ok=False)
    for folder in (e,w/'tmp',rel,w/'tools'):folder.mkdir()
    f=source()
    proof=writepkg(f,w/'first-build.zip',src)
    save(e/'first-archive.json',proof)
    km=base/'tmp/local_builder'
    assert sha(km/'kickmix.cp313-win_amd64.pyd')==js(base/'evidence/rebuild.json')['native_builder_sha256']
    stats=cap()
    start=time.monotonic()
    env=dict(os.environ,PYTHONNOUSERSITE='1',PYTHONHASHSEED='0',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONPATH',None)
    with (e/'build.log').open('xb') as f:
        proc=subprocess.Popen(['pwsh.exe','-NoProfile','-File',src/'build.ps1','-Python',sys.executable,'-Kickmix',km],
                              cwd=src,env=env,stdout=f,stderr=subprocess.STDOUT)
        print('Native tail build',proc.pid,stats(),flush=True)
        status=proc.wait()
    summary=dict(seconds=time.monotonic()-start,**stats())
    print('Tail build status',status,summary,flush=True)
    if status:
        print((e/'build.log').read_text(encoding='utf-8',errors='replace')[-2500:]);raise SystemExit(status)
    save(e/'first-build.json',summary)
def freeze():
    key=js(src/'stack/lowering.json')
    name=src/key['selected'];meta=js(name.with_suffix('.resources.json'))
    assert sha(name)==meta['sha256']==key['sha256']
    print('New circuit',meta['Q'],meta['static_T'],meta['sha256'],flush=True)
    f=source(meta['sha256'])
    for k,data in f.items():
        if k not in ('SHA256SUMS','build.ps1'):assert data==(src/k).read_bytes(),k
    info=writepkg(f,rel/'source.zip',rel/'offline')
    info['expected_kmb']=meta['sha256']
    save(e/'portable-archive.json',info)
    print(info)
if __name__=='__main__':
    if sys.argv[1:]==['start']:build();freeze()
    elif sys.argv[1:]==['freeze']:freeze()
    else:raise SystemExit('Specify start or freeze.')

