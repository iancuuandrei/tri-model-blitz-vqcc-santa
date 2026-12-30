# SPDX-License-Identifier: Apache-2.0
"""Closed key13 variant retaining a scale predicate only on the outward path."""
from pathlib import Path
import os, sys, shutil, subprocess, hashlib, difflib, json
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
HERE=Path(__file__).resolve().parent
SRC=Path(os.environ.get('KEY13',r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13'))
QHDL=Path(os.environ.get('QHDL_SCRIPTS',r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts'))
os.environ['QHDL_SCRIPTS']=str(QHDL)
D=HERE/'candidate'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
expected='27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737'

def prepare():
    assert sha(SRC/'output/invsqrt.kmb')==expected and D.resolve().parent==HERE
    D.mkdir(exist_ok=True)
    (D/'tmp').mkdir(exist_ok=True)
    (D/'output').mkdir(exist_ok=True)
    diff=[]
    for f in [*SRC.glob('*.py'),*SRC.glob('vendor/*.py'),SRC/'LICENSE',SRC/'NOTICE',*SRC.glob('LICENSES/*')]:
        copy=D/f.relative_to(SRC)
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(f,copy)
    def change(name,edits):
        path=D/name
        orig=s=path.read_text(encoding='utf-8')
        for a,b in edits:
            assert s.count(a)==1,(name,a)
            s=s.replace(a,b)
        path.write_text(s,encoding='utf-8',newline='\n')
        diff.extend(difflib.unified_diff(orig.splitlines(True),s.splitlines(True),'a/'+name,'b/'+name))
    change('vendor/norm_root.py',[
        ('    c.and_erase(f3, f0, P[9])','''    # Forward only. P[9] now equals [4<=x<=15]. Preserve it through DIV1.
    c.rare = c.free[0]
    assert c.rare == 35
    c.reclaim([c.rare])
    c.swap(P[9], c.rare)
    c.free_([P[9]])'''),
        ('    pool = c.free.copy()','''    # Reverse starts with this wire clean. Restore the original reverse bank.
    c.free_([c.rare])
    c.free.insert(0, c.free.pop())
    pool = c.free.copy()'''),
        ('    c.free[:] = expected','''    c.free[:] = expected
    c.reclaim([c.rare])
    assert c.rare not in c.free''')])
    change('vendor/invsqrt_fc_arith.py',[
        ('    carries = [(cin, "in")]\n    for i in range(n - 1):','''    # CENTRE's final addend bit pair is 1,0. Inject carry=OR(b,c)
    # into the top target without the former ninth temporary AND wire.
    direct = c.tags[-1][1] == "CENTRE"
    if direct:
        assert n==11 and src[-2:]==[ONE,None]
    carries = [(cin, "in")]
    for i in range(n - 1 - int(direct)):'''),
        ('        carries.append((t, kind))\n    for i in range(n - 1, -1, -1):\n        _sum_into(c, src[i], carries[i][0], tgt[i])','''        carries.append((t, kind))
    if direct:
        b,d,z=tgt[-2],carries[-1][0],tgt[-1]
        assert isinstance(d,int)
        c.cx(b,z)
        c.cx(d,z)
        c.ccx(b,d,z)
    for i in range(n - 1 - int(direct), -1, -1):
        _sum_into(c, src[i], carries[i][0], tgt[i])'''),
        ('    if force == "cuccaro":','''    if c.tags[-1][1] == "CENTRE":
        return add_gidney(c,src,tgt,cin)
    if force == "cuccaro":''')])
    change('core.py',[
        ('        self.free = list(self.free if spares is None else spares)','''        if spares is None and self.tags[-1][1] == "DIV1":
            spares = [self.rare] + self.free
        self.free = list(self.free if spares is None else spares)'''),
        ('    bank = c.free + c.extra + list(extra)','''    bank = c.free + c.extra + list(extra)
    if c.tags[-1][1] == "DIV1":
        bank = [c.rare] + bank''')])
    change('scale.py',[
        ('    c.x(a); i = c.and_compute(a, g); c.x(a)','''    # g XOR P[9] is i = [k=8]. No product or new debt.
    i = c.alloc()[0]
    c.swap(c.rare,i)
    c.cx(g,i)
    c.free_([c.rare])
    c.free.insert(0,c.free.pop())''')])
    (HERE/'candidate.patch').write_text(''.join(diff),encoding='utf-8',newline='\n')

def run(*args):
    with (D/(args[0].removesuffix('.py')+'.log')).open('wb') as f:
        p=subprocess.run([sys.executable,'-B',*args],cwd=D,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        print((D/(args[0].removesuffix('.py')+'.log')).read_text()[-2500:])
        p.check_returncode()
    print('passed',*args,flush=True)

if __name__=='__main__':
    prepare()
    run('build.py')
    run('ledger.py')
    stages=json.loads((D/'output/stages.json').read_text())
    print({k:v for k,v in stages.items() if k!='stages'},flush=True)
    if '--build-only' not in sys.argv:
        run('proof_rewrites.py')
        run('domain.py','output')
        run('audit_cost.py','output')
        run('branches.py','output/invsqrt.kmx')
