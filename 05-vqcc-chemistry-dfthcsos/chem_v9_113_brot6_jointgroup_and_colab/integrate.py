# SPDX-License-Identifier: Apache-2.0
from prepare_kit import *
ref=w.parents[1]/'data/official/verifiers/dfthcsos'
for name in ['__init__.py','scoreinfra/__init__.py','scoreinfra/reference.py','scoreinfra/dfthc_math.py','scoreinfra/costs_prepare.py','FeMoCo76o113e.fixed_shifts.npz','FeMoCo76o113e.fcidump']:
    dst=target/'dfthcsos'/name
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(ref/name,dst)
    pins['dfthcsos/'+name]=['official/verifiers/dfthcsos/'+name,sha(ref/name)]
shutil.copyfile(ref.parent/'LICENSE.txt',target/'dfthcsos/LICENSE.txt')
copy(lab(106)/'NOTICE','NOTICE106')
checks=json.loads((target/'raw_replay.json').read_text())
checks['checks']=[{**a,'file':Path(a['file']).name} for a in checks['checks'] if Path(a['file']).name in ('15_95_29_margin.npz','15_95_29_compressed.npz')]
assert len(checks['checks'])==2
(target/'raw_replay.json').write_text(json.dumps(dict(inputs=checks['inputs'],checks=checks['checks']),indent=2)+'\n',newline='\n')
def edit(name,fn):
    p=target/(name+'.py');z=p.read_text(encoding='utf8')
    p.write_text(fn(z),encoding='utf8',newline='\n')
edit('common',lambda z:z[:z.index('def reconstruct_u_vectors')].replace('from types import SimpleNamespace','from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref')+z[z.index('def density('):])
edit('lm_engine',lambda z:'# Modified by #113. SPDX-License-Identifier: Apache-2.0\n'+z.replace('t.backends.cuda.matmul.allow_tf32=False',"t.backends.cuda.matmul.allow_tf32=os.getenv('TITAN_TF32','0')=='1'"))
edit('turbo',lambda z:z.replace('    args.update(source=source',"""    args.update(tf32=os.getenv('TITAN_TF32','0'),source=source""").replace("log('already_done',path=str(prefix));return","log('already_done',path=str(prefix));return prefix").replace("            return\n    base,g0=context()", "            return prefix\n    base,g0=context()").replace("    car=banks(76+np.prod(w.shape[:2]))","    car=banks(76+np.prod(w.shape[:2]))").replace("    save(prefix/'metrics.json',info);log('candidate',**info)","    save(prefix/'metrics.json',info);log('candidate',**info)\n    return prefix"))
edit('fine4',lambda z:'# Modified by #113. SPDX-License-Identifier: Apache-2.0\n'+z.replace('iters=3000','iters=4000'))
(target/'UPSTREAM.json').write_text(json.dumps(pins,indent=2,sort_keys=True)+'\n',newline='\n')
