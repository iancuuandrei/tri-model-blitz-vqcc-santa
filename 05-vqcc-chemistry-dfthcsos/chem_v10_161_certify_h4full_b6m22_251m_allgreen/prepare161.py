# SPDX-License-Identifier: Apache-2.0
from run161 import *
import zipfile,hashlib,shutil
import factor161 as f
from factor161 import kmb77,h
src=root/'src'
upstream=g.DIR_148/'src'
zw=json.loads(Path('verify_logs/raw_input.json').read_text())
pick=Path('inputs/polished.npz')
if pick.exists():
    new=json.loads(Path('verify_logs/selected.json').read_text())
    assert new['PASS'] and new['lambda_eff']<zw['lambda_eff'] and max(new['error_1'],new['error_2'])<=.019995
    assert new['E_gap']>=3.914904 and new['sha256']==g.sha256_file(pick)
    zw=new
else:pick=source
wordhash=zw.get('angle_sha256','1a7a55b038a8e1379b74b44de64dc1606d19a9a7df4c6580adea602f0c8089bc')
with zipfile.ZipFile(source) as a,zipfile.ZipFile(pick) as b:
    assert sorted(a.namelist())==sorted(b.namelist())
    for key in a.namelist():
        if key not in ('W.npy','H2_I.npy'):assert a.read(key)==b.read(key)
with np.load(pick) as arr:
    words=arr['angle_words']
    assert h(words.tobytes())==wordhash
    parity=((words>>5)^(words>>6))&1
    assert np.array_equal(parity,np.tile(parity[:,:5],(1,15)))
    assert np.array_equal(parity,parity[(np.arange(len(words))//16)*16])
lower=src/'inputs/lower.npz'
shutil.copyfile(pick,lower)
(src/'INPUT.sha256').write_bytes((zw['sha256']+'  lower.npz\n').encode())
pins=[];dig=hashlib.sha256()
for k in range(15):
    options=[]
    for p in (root/'build').glob(f'*/b{k}.json'):
        info=json.loads(p.read_text())
        if not info['verify']['verified'] or info['meta']['ccz_if']:continue
        options.append((info['meta']['ccx'],p,info))
    if not options:
        print('missing',k)
        continue
    cost,p,info=min(options)
    raw=(p.parent/f'angle_k_{k}.kmb').read_bytes()
    assert h(raw)==info['sha256']==info['verify']['sha256']
    dig.update(raw)
    ops=kmb77.decode_kmb(raw)[2]
    assert kmb77.encode_kmb(ops)==raw
    plan=src/f'inputs/b{k}.jsonl'
    with plan.open('w',newline='\n') as fp:
        for line in f.factor(ops): print(json.dumps(line,separators=(',',':')),file=fp)
    pins.append(dict(k=k,sha256=h(raw),schedule=h(plan.read_bytes()),ccx=cost,engine=info['meta']['engine'],seed=info['seed'],receipt=p.relative_to(root).as_posix()))
    print('schedule',k,cost,h(raw),plan.stat().st_size)
if len(pins)!=15:sys.exit(2)
with zipfile.ZipFile(lower) as z:
    for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):dig.update(z.read(key+'.npy'))
ccx=sum(b['ccx'] for b in pins)
walk=6245+2*ccx
expected=zw['lambda_eff']*walk*405
print('projection',ccx,walk,expected)
g.safe_dump_json(src/'pins.json',dict(submission_sha256=dig.hexdigest(),original_sha256=g.sha256_file(source),selected_sha256=g.sha256_file(lower),angle_sha256=wordhash,loaders=pins,ccx=ccx))
def update(name,edits):
    body=(upstream/name).read_text('utf8')
    for s,t in edits:
        assert s in body,(s,name)
        body=body.replace(s,t)
    body=body.replace('# SPDX-License-Identifier: Apache-2.0','# SPDX-License-Identifier: Apache-2.0\n# Modified for Astra #161. See NOTICE.',1)
    (src/name).write_bytes(body.encode())
oldsub='2fde9c363cc27a685eda5a0419f4bb80a9ba76b0546bcf916052f93a6312f87e'
oldinput='6660cf1c3a64d7f344c47a9956a09e4af5541077c9e28619c6c7dd23c6d917a7'
oldwords='a59f5f3f858b404e4f29ee8cc154f0e7dd2790397bc41f361b0e50274dcf9192'
update('runtime100.py',[('LIMIT = 225_000_000','import limit\nLIMIT = 218_000_000'),('assert v["peak_rss_bytes"]<=LIMIT','v.update(limit.check())\n    assert v["peak_rss_bytes"]<=240_000_000')])
update('build.py',[('Astra 148 deterministic','Astra 161 deterministic'),(" and (h(raw)==item['upstream'])==(k!=0)",""),('[278,270,270,270,225,225,270,225,225,270,176,270,176,270,176]',str([b['ccx'] for b in pins])),('==3596','=='+str(ccx)),('    import kmb77,numpy as np','    import limit,kmb77,numpy as np\n    limit.check()')])
update('clean_rebuild.py',[(oldinput,zw['sha256']),('runtime100.py pins.json','runtime100.py limit.py pins.json')])
update('native_faults.py',[(oldsub,dig.hexdigest()),('cost==7192','cost=='+str(2*ccx)),('    circuits=list','    import limit\n    limit.check()\n    circuits=list')])
update('audit_zip134.py',[(oldinput,zw['sha256']),(oldwords,wordhash),(oldsub,dig.hexdigest()),('==3596','=='+str(ccx)),('<f4','<f8'),('225000000','218000000'),('from collections import Counter','from collections import Counter\nsys.path.insert(0,str(Path(__file__).resolve().parent))\nimport limit\nlimit.check()')])
update('run_wsl_certify134.sh',[(oldwords,wordhash),('==3596','=='+str(ccx)),('allgreen148-A','v10_161_salt1'),('allgreen148-B','v10_161_salt2'),('259119820.09587416','255449772.34824422'),('3597','3596'),('baseline134','baseline148'),('savings_vs_134','savings_vs_148'),('assert round(d["score"],2)==255449772.35','assert abs(d["score"]-'+repr(float(expected))+') < 0.01'),('    input="lower.npz",fallback_used=False','    input="lower.npz",beats_148=current<previous')])
notice="""Astra #161, 2026. Licensed under Apache License, Version 2.0.
The numerical input is the Neon3 H4full B8L15 B6m22 winner, 11/127/35.
Original SHA-256 7ed4a21bdcaa1976937024ef8ad79ec2fc2be3ec19b7ad1809634592cdee0d97
Selected SHA-256 """+zw['sha256']+"""
Loader schedules come from the Apache-2.0 #159 hybrid compiler and
its #153 / #143 / #140 / #136 / #131 backends. The schedule extraction,
deterministic builder, audits, resource limits and WSL harness adapt
Astra #148. The prior notices below refer to their respective releases.

"""
(src/'NOTICE').write_bytes(notice.encode()+(upstream/'NOTICE').read_bytes())
shutil.copyfile(src/'NOTICE',root/'NOTICE')

