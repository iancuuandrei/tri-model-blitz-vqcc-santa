# SPDX-License-Identifier: Apache-2.0
"""Independent builds from a frozen base. Variants don't write to the source reference."""
import sys,os,subprocess,shutil,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'engine'
sys.path.insert(0,str(BASE))
from audit_cost import count
from binary import encode
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def assemble(name,changes):
    dst=ROOT/name
    if dst.exists():raise FileExistsError(dst)
    dst.mkdir();(dst/'tmp').mkdir()
    for path in sorted(BASE.rglob('*')):
        r=path.relative_to(BASE)
        if r.parts[0] in ('tmp','output','__pycache__') or path.is_dir() or path.suffix=='.log':continue
        origin=changes.get(r.as_posix(),path)
        q=dst/r;q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(origin,q)
    for k,f in changes.items():
        p=dst/k
        if not p.exists():p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,p)
    return dst
def build(dst):
    env=os.environ.copy()
    for c in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[c]='1'
    for tool in ('build','ledger'):
        run=subprocess.run([sys.executable,'-B',tool+'.py'],cwd=dst,env=env,capture_output=True)
        (dst/(tool+'.log')).write_bytes(run.stdout+run.stderr)
        if run.returncode:
            print((run.stdout+run.stderr).decode('utf8','replace')[-1600:])
            run.check_returncode()
    folder=dst/'output'
    f=folder/'invsqrt.kmx';bin=folder/'invsqrt.kmb'
    assert encode(f.read_text())==bin.read_bytes()
    audit=count(f)
    d=json.loads((folder/'stages.json').read_bytes())
    assert d['kmb_sha256']==sha(bin) and audit['expected']==d['expected_toffolis']
    print(dst.name,audit['expected'],d['expected_score'],sha(bin),flush=True)
    (folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return d
def skip():
    agent=ROOT.parent/'neon58_skip'
    files=['front.py','vendor/invsqrt_fc_narrow.py']
    dst=assemble('skip',{file:agent/file for file in files})
    doc=build(dst)
    assert doc['kmb_sha256']=='df43e6992f94bb2a46a7192a71eaf728d7d7718096f69abb35ed99cf1b36e06a'
if __name__=='__main__':skip()
