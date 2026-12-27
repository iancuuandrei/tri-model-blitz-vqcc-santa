# SPDX-License-Identifier: Apache-2.0
"""Create deterministic source and evidence archives. Rebuild in a new empty directory."""
from pathlib import Path
import zipfile,json,os,hashlib,subprocess,sys,tempfile
root=Path(__file__).resolve().parent
os.chdir(root)
targets=['q35','q34','d35']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pack(name,files):
    with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in sorted(set(map(Path,files))):
            if not path.is_file():raise ValueError(path)
            a=zipfile.ZipInfo(path.as_posix(),(2026,12,26,0,0,0))
            a.compress_type=zipfile.ZIP_DEFLATED
            a.external_attr=(0o100755 if path.suffix=='.sh' else 0o100644)<<16
            z.writestr(a,path.read_bytes())
    print(name,sha(name),flush=True)
def source():
    expected={f'{name}/invsqrt.{fmt}':sha(f'{name}/invsqrt.{fmt}') for name in targets for fmt in ['kmx','kmb']}
    Path('expected.json').write_text(json.dumps(expected,indent=2)+'\n',newline='\n')
    files='BUILD.md LICENSE NOTICE expected.json check_hashes.py build.py binary.py verify.sh front.py bank.py core.py model.py modelscale.py lift.py mainstage.py endpoint.py program.py scale.py rare.py logic.py prefix.py certificate.py audit.py branches.py'.split()
    files+=list(Path('vendor').glob('*.py'))+list(Path('vendor').glob('*.json'))+list(Path('LICENSES').glob('*'))
    files+=['analysis/head6.json','analysis/head5.json','analysis/wrap.json']
    for name in targets:
        tag=json.loads((Path(name)/'build.json').read_text())['variant']
        files+=['analysis/plan'+tag+'.json']
    assert all(Path(p).suffix not in {'.kmb','.kmx','.dll','.pyd','.so','.exe'} for p in files)
    pack('source.zip',files)
    d=Path(tempfile.mkdtemp(prefix='rebuild-',dir=root/'tmp'))
    with zipfile.ZipFile('source.zip') as ar:
        ar.extractall(d)
    env=dict(os.environ,PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    subprocess.run([sys.executable,'-I','-c',"import sys,os,runpy;sys.path.insert(0,os.getcwd());runpy.run_path('build.py',run_name='__main__')"],cwd=d,env=env,check=True)
    subprocess.run([sys.executable,'-I','check_hashes.py'],cwd=d,env=env,check=True)
    results=dict(source_sha256=sha('source.zip'),rebuilt_from_archive=True,byte_identical={})
    for item in expected:
        same=Path(item).read_bytes()==(d/item).read_bytes()
        assert same,item
        results['byte_identical'][item]=same
    Path('rebuild.json').write_text(json.dumps(results,indent=2)+'\n',newline='\n')

def evidence():
    files='README.md BUILD.md LICENSE NOTICE expected.json rebuild.json results.json analysis/residuals.json analysis/direct5_price.json'.split()
    for name in targets:
        files += [f'{name}/{file}' for file in ['invsqrt.kmx','invsqrt.kmb','vqk.json','build.json','measurement_proof.json','angle_certificate.json','angle_proof_check.json','domain.json']]
    pack('evidence.zip',files)
    extra='angles.py heads.py sieve.cpp sieve.py predict.py search.py tuner.py arch.py decode.py price5.py reduce.py refit.py qopt.py directclip.py adjust.py fastproof.py fastproof.cpp report.py package.py'.split()
    extra+=list(Path('analysis').glob('*.json'))
    pack('research.zip',extra)
    files+=['source.zip','research.zip','evidence.zip']
    Path('SHA256SUMS').write_text(''.join(f'{sha(p)}  {p}\n' for p in sorted(files)),newline='\n')
    for line in Path('SHA256SUMS').read_text().splitlines():
        h,p=line.split('  ');assert sha(p)==h
if __name__=='__main__':
    if 'source' in sys.argv:source()
    if 'evidence' in sys.argv:evidence()
