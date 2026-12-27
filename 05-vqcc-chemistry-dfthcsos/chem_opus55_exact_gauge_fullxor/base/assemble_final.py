# SPDX-License-Identifier: Apache-2.0
"""Assemble a family: baseline coded plans + chosen 3|8 plans, all against one table."""
import sys,shutil,json
from pathlib import Path
import numpy as np
from synth import deadmask
def assemble(dest,choices):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    pack=dict(np.load('plans_baseline/factor.npz'))
    orig=np.load('guarded.npz')['angle_words']
    w=pack['angle_words']
    assert not np.any((w!=orig)&~deadmask(orig,pack['tree_edges']))
    for k in range(15):
        src=Path(choices.get(str(k),f'plans_baseline/angle_k_{k}.plan'))
        shutil.copyfile(src,dest/f'angle_k_{k}.plan')
    np.savez(dest/'factor.npz',**pack)
    (dest/'choices.json').write_text(json.dumps(choices,indent=2)+'\n')
if __name__=='__main__':assemble(sys.argv[1],json.loads(sys.argv[2]))
