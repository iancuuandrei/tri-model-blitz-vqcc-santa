# SPDX-License-Identifier: Apache-2.0
"""Recover conditional charges for one specific emitted file and reconcile each gate type."""
from pathlib import Path
import json,sys,hashlib,statistics,subprocess
from account import compile_counts
from portable_profile import replay
from validate import SALTS
root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_text())
def main():
    build=read('stack/lowering.json')
    member=Path(build['selected'])
    out='receipts/charges'
    compile_counts(str(member),root/out)
    if not (root/'tmp/guard_replay.exe').is_file():
        subprocess.run(['rustc','--edition=2021','-O','guard_replay.rs','-o','tmp/guard_replay.exe'],cwd=root,check=True)
    data=[]
    for i,salt in enumerate(SALTS[:3]):
        item=replay(out,member.with_suffix('.resources.json'),f'receipts/full/official-{i}.json',salt)
        data.append(item)
        (root/out/f'draw-{i}.json').write_text(json.dumps(item,indent=2))
    names=[s['stage'] for s in data[0]['table']]
    mean={name:statistics.mean(x['table'][i]['charged'] for x in data) for i,name in enumerate(names)}
    groups={k:sum(v for stage,v in mean.items() if stage.removesuffix('_return') in st) for k,st in dict(S1={'extract','terminal'},S2={'synthesis'},S3={'converter'},S4={'chien'}).items()}
    assert abs(sum(groups.values())-statistics.mean(x['total'] for x in data))<1e-8
    print(groups)
    (root/out/'groups.json').write_text(json.dumps(dict(mean=mean,groups=groups),indent=2))
if __name__=='__main__':main()

