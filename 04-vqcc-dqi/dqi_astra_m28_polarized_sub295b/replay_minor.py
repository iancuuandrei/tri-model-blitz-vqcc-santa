# SPDX-License-Identifier: Apache-2.0
"""Re-run the published m4 62-term search using native C++ and the checked field library."""
from pathlib import Path
import random,json,ast,subprocess,hashlib
from polar24 import gf,add
here=Path(__file__).resolve().parent
src=here/'vendor/jet/runs/20261119T020200Z-return-payments'
work=here/'tmp/minor'
work.mkdir(exist_ok=True,parents=True)
expected=json.loads((src/'minorcircuit_22187.json').read_text())
params=expected['args']
d=json.loads((src/params['input']).read_text())
rows=d['constraint_rows'];weights=d['rhs'];n=d['nullity']
assert n+24<=64
# Compile only the original solver's elimination function. Its imports are tied to the Linux ABI.
fn=next(x for x in ast.parse((src/'minor_circuit_search.py').read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='solve')
class Lift:
    xor=staticmethod(add)
scope=dict(lift=Lift)
exec(compile(ast.Module(body=[fn],type_ignores=[]),'m4 elimination','exec'),scope)
with (work/'constraints.txt').open('w',newline='\n') as f:
    print(len(rows)+1,file=f)
    for x,w in zip(rows,weights,strict=True):print(x,x|(w<<n),file=f)
    print(0,0,file=f)
exe=work/'solver.exe'
subprocess.run(['g++','-std=c++20','-O3','-march=native','-static',str(src/'minor_circuits.cpp'),'-o',str(exe)],cwd=work,check=True)
run=subprocess.run([str(exe),'constraints.txt','sets.txt',str(params['degree']),str(params['limit'])],cwd=work,text=True,capture_output=True,check=True)
best=weights;rng=random.Random(params['seed'])
for line in (work/'sets.txt').read_text().splitlines():
    lo,hi=map(int,line.split())
    for _ in range(params['trials']):
        w=scope['solve'](rows,weights,lo|(hi<<64),rng)
        if sum(map(bool,w))<sum(map(bool,best)):best=w
terms=[[*pair,t] for pair,t in zip(d['sample_features'],best,strict=True) if t]
assert terms==expected['terms'] and len(terms)==62
for i in range(12):
    for j in range(12):
        square=gf.mul(1<<j,1<<j)
        assert add(w for a,b,w in terms if a>>i&1 and b>>j&1)==gf.mul(1<<i,1<<j)|(gf.mul(1<<i,square)<<12)
print(json.dumps(dict(census=run.stdout.strip(),basis_cases=144,rank=len(terms),terms_equal=True,source_sha256=hashlib.sha256((src/'minor_circuits.cpp').read_bytes()).hexdigest()),indent=2))

