# SPDX-License-Identifier: Apache-2.0
from evaluate95 import *
import shutil
checkenv()
src=HERE.parent/'chem_astra_gpu95_beta_cliff_and_plsb_sweetspot'
f=src/'runs/signed11/b5'
orig=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
parent='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
pin='c136826c265a7355557d3de838e8c561b04b76c4c6aceca417a03f79789d2d1e'
assert digest(orig/'state.json')==parent and digest(f/'state.json')==pin
assert digest(f/'run.json')=='520a865cbe6d8f04d77ec246e9f3a3113d206ce47fd9c510d68324b18f387125'
assert digest(f/'cpu.json')=='5777fde8f1fc3c8162e559bfb44ffffbb5a42d46d181ac2fb53e4c87ff91ec35'
a,b=states.read(orig),states.read(f)
rec=json.loads((f/'run.json').read_text())
assert rec['source']==parent and rec['shape']==[11,127,37] and rec['steps']==15000 and rec['beta']==1.e-5
assert all(np.array_equal(a[k],b[k]) for k in ('edges','tie'))
out=HERE/'runs/start77'
out.mkdir(parents=True)
for nm in ['run.json','state.json',*(k+'.npy' for k in b)]:
    shutil.copyfile(f/nm,out/nm)
v=load()[0]; raw=Raw();raw.dual()
evaluate(out,raw,v)
cpu=json.loads((out/'cpu.json').read_text())
assert cpu['official']==json.loads((f/'cpu.json').read_text())['official']
savejson(HERE/'inputs96.json',dict(ancestor=str(orig),source=str(f),parent=parent,state=pin,source_cpu=digest(f/'cpu.json'),input=PINS,cache=digest(HERE/'fci_cache/receipt.json'),reproduced=True,process=cpu_info()))

