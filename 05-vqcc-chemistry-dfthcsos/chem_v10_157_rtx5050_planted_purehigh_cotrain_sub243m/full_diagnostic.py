# SPDX-License-Identifier: Apache-2.0
"""Diagnostic family from the actual rejected P7 table. No ZIP or score."""
import os
os.environ['RSS_N4']='219000000'
import guard_n4 as guard
guard.setup_apache_paths()
from pathlib import Path
import numpy as np,shutil,json
from dfthcsos.scoreinfra import circuits as c
from faults157 import main as faults
name='diagnostic_P7'
out=Path('compiled')/name
out.mkdir(exist_ok=True,parents=True)
shutil.copyfile('checks/P7_m16_35.npz',out/'submission.npz')
z=np.load(out/'submission.npz')
nodes=[]
for k in range(15):
    p=Path('probe')/(('leader' if k<=8 else 'actual')+f'_P7_m16_35_b{k}')
    report=json.loads(p.with_suffix('.json').read_text())
    v=report['verified']
    assert v['verified'] and v['sha256']==guard.sha256_file(p.with_suffix('.kmb'))
    assert v['ccz_if']==0 and v['mutations_rejected']>=11 and v['shots_per_addr_per_dir']==64
    nodes.append(report['summary'])
    shutil.copyfile(p.with_suffix('.kmb'),out/f'angle_k_{k}.kmb')
circuits=list(c.load_circuits(out))
fam=dict(loaders=nodes,expected_one_way_pass=sum(v['ccx'] for v in nodes),total_ccz_if=0,submission_or_family_sha256=c.submission_sha256(circuits,out/'submission.npz',z['tree_edges']))
guard.safe_dump_json(f'receipts/{name}.compiled.json',dict(status='VERIFIED',family=fam))
print(fam['expected_one_way_pass'],fam['submission_or_family_sha256'],flush=True)
del circuits
faults(out,guard.VERIFIER_DIR/'dfthcsos',guard.KICKMIX_DIR,Path('receipts')/(name+'.native.json'))
