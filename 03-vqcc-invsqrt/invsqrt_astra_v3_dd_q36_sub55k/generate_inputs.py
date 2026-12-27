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
def seeds():
    """Recreate inherited frame candidates from their partial truth tables."""
    from synth_m7_all_progs import synth_fast,verify_prog,synth_min_and_1out
    from small_nets import packed_tab
    from synth_v3 import make_specs
    programs=ROOT/'m7_progs'
    specs=json.loads((programs/'main_specs.json').read_text())
    wanted=['y3_pre16','y3_xor_y4_pre15','y4_xor_y5_pre14','y5_post14','y4_end','ret_v4','y6_v6_0','y6_v6_1']
    for nm in wanted:
        ins=specs[nm]['inputs']
        truth={int(k):int(v) for k,v in specs[nm]['care'].items()}
        if nm=='y3_xor_y4_pre15':
            pr=synth_min_and_1out(len(ins),truth,max_k=3,conf_limit=240000)
            if pr is None:raise RuntimeError('No three-AND framing solution within the conflict budget')
        else:
            pr=synth_fast(len(ins),truth)
        verify_prog(pr,len(ins),truth)
        pr['inputs']=ins
        (programs/f'{nm}.prog.json').write_text(json.dumps(pr))
        print('seed',nm,len(pr['gates']),flush=True)
    tab=packed_tab(json.loads((ROOT/'refit_32.json').read_text()))
    for nm,ins,X,y in make_specs(5,tab):
        if nm!='v5_xor_y5':continue
        truth={int(k):int(v) for k,v in zip(X.astype('i8')@(1<<np.arange(len(ins))),y)}
        pr=synth_fast(len(ins),truth)
        verify_prog(pr,len(ins),truth)
        pr['inputs']=ins
        (programs/f'{nm}.prog.json').write_text(json.dumps(pr))
        print('seed',nm,len(pr['gates']),flush=True)
def nets():
    from synth_v3 import synth
    from small_nets import all_small,packed_tab
    from screen_v3 import table,adjust
    synth(4,adjust(table(4,5,14),13,-1),ROOT/'netsF4')
    all_small(5,packed_tab(json.loads(Path('refit_32.json').read_text())),ROOT/'nets36')
if __name__=='__main__':
    for action in sys.argv[1:] or ('support','phases','seeds','nets'):
        {'support':support,'phases':phases,'seeds':seeds,'nets':nets}[action]()
