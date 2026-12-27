# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('../invsqrt_astra_blitz_q36_fusion/certificate.py').read_text()
s=src[:src.index('def rebind')]
s=s.replace('from numeric import reference','from model import ref as reference').replace('check(int(slack.min()) == 62523662, "margin mismatch")','check(int(slack.min()) == int(json.loads((SOURCE.parent/"vqk.json").read_text())["min_margin_units"]), "validator mismatch")')
s=s.replace('np.argpartition(slack, 1400)[:1400]','np.argpartition(slack, 512)[:512]').replace('np.arange(512),','np.arange(256),').replace('print("unwrapped", report, flush=True)','print("unwrapped", report["sum_bounds"], flush=True)')
s=s.replace('    records = []','''    # The free constant may not be achievable with a particular orientation.
    # Record a second upper bound for the actual complement mask.
    oriented=a[:-1].copy()
    ops,_,_,_=B.load(SOURCE)
    for k,i in enumerate(inds):
        if ops[i].angle >= (1<<63):oriented[k]-=1
    fixed_mask=witness(oriented,e,t,u,pool)
    print('fixed-mask bound',fixed_mask['upper_floor'],flush=True)
    records = []''')
s=s.replace('        full=optimum,','        full=optimum,\n        fixed_mask=fixed_mask,')
s=s.replace('    rows = [d["full"]] + d["restricted"]','    rows = [d["full"],d["fixed_mask"]] + d["restricted"]')
s=s.replace('    proof = set()','''    ops,_,_,_=B.load(SOURCE)
    amat=a.copy()
    for k,i in enumerate(inds):
        if ops[i].angle >= (1<<63):amat[k]-=1
    amat[-1]=0
    proof = set()''').replace('acc[k] += w * s * int(a[k, i])','acc[k] += w * s * int((amat if rec is d["fixed_mask"] else a)[k,i])')
s=s.replace('        margin_floor=d["full"]["upper_floor"],','        margin_floor=d["full"]["upper_floor"],\n        fixed_mask_bound=d["fixed_mask"]["upper_floor"],')
s+="""
if __name__=='__main__':
    for job in sys.argv[1:]:
        SOURCE=ROOT/job/'invsqrt.kmx'
        DEST=SOURCE.parent/'angle_certificate.json'
        try:
            if '--verify' not in sys.argv:
                build_certificate()
            verify()
        except Exception:
            import traceback;traceback.print_exc()
            raise
"""
s=s.replace('    for job in sys.argv[1:]:','    for job in (x for x in sys.argv[1:] if x!="--verify"):')
Path('certificate.py').write_text(s,newline='\n')
