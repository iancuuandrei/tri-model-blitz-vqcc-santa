# SPDX-License-Identifier: Apache-2.0
"""Check the alternative restoration even where relax98 already passed."""
import os,sys,json
os.environ['SHAPE144']=shape=sys.argv[1]
assert not os.environ['CUDA_VISIBLE_DEVICES']
os.environ['SEARCH144']=os.environ['CPU_SEARCH144']='1'
import engine144 as eng
import soft144
soft144.install()
import fit144,regrow98
from pathlib import Path
name=shape+'_'+sys.argv[2]
src=json.loads(Path('extensions',name+'_joint','best.json').read_text())
dest=Path('extensions',name+'_regrow','best.json')
if not dest.exists():regrow98.run(src['path'],name+'_regrow',2)
eng.stats(name+'_regrow')
r=json.loads(dest.read_text())
print(r['official'],flush=True)
