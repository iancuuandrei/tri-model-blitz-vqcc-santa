"""Regenerate the candidate support, arithmetic fit, care sets and selected classifier family.
Run in a separate extraction when exploring new fits. LP tie-breaking can vary by HiGHS version.
"""
import json,sys,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def support():
    from v3_model import load
    k,q,D,P=load(5)
    z=np.bincount(P+(1<<18),minlength=1<<19)>0
    data=np.packbits(z,bitorder='little').tobytes()
    p=Path('legal_p.bin')
    if p.exists():assert data==p.read_bytes()
    else:p.write_bytes(data)
    print('legal P codes',int(z.sum()))
def phases():
    from choose import compute
    from fit_bit7 import oracle
    from round_pack import solve
    from refit_pack import refit
    compute(5,6,6,0,2,'mid',nlist=(32,))
    spec=json.loads(Path('choice_5_6_6_0_2_mid_0_32.json').read_text())
    h,slack=oracle(spec)
    solve(spec,h,slack,2,6,1)
    refit('split_g2_h6_r32_m1.json')
def nets():
    from synth_v3 import synth
    from small_nets import all_small,packed_tab
    from screen_v3 import table,adjust
    synth(4,adjust(table(4,5,14),13,-1),ROOT/'netsF4')
    all_small(5,packed_tab(json.loads(Path('refit_32.json').read_text())),ROOT/'nets36')
if __name__=='__main__':
    for action in sys.argv[1:] or ('support','phases','nets'):
        {'support':support,'phases':phases,'nets':nets}[action]()
