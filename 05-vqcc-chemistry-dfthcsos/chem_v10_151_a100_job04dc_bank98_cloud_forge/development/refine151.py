# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from build151 import extract,generate
f=Path('banks.in')
t=f.read_text()
t=t.replace('def initial_order(',extract('hybrid96','schedule').replace('    left=list','    from scipy.optimize import milp, LinearConstraint, Bounds\n    left=list')+'\n\ndef initial_order(')
t=t.replace("    perm=soften_order(e,h,first,spec,","""    if not smoke:
        count=sum(z['mode']=='omega' for z in spec)
        try:
            first=schedule(e,h,count,1,'hybrid')
        except (ValueError,RuntimeError,AssertionError) as exc:
            say('leaf matching fallback',repr(exc))
        first=soften_order(e,h,first,spec,dict(improve=8,steps=9200,seed=seed+17))
    perm=soften_order(e,h,first,spec,""")
t=t.replace('    _,res=backend.call(\'refit\',state,1 if smoke else 6)\n    w,hi=res[\'w\'],res[\'hi\']',"""    if alpha==0. or alpha==.013:
        _,res=backend.call('refit',state,1 if smoke else 6)
        w,hi=res['w'],res['hi']""")
t=t.replace('    for j in range(rounds+1):\n        state=q,e,w,hi',"""    initial_alpha=alpha
    for j in range(rounds+1):
        alpha=initial_alpha*(.28 if j in (5,8) else 1.)
        state=q,e,w,hi""")
t=t.replace('    audit(q,spec)\n    return q,e,w,hi',"""    # Exact coordinate and two-rotation search on the independent leaders.
    protected=np.zeros(75,bool)
    for ch in spec:protected[zone(ch)]=True
    if not protected.all():
        candidate,_,f=co.polish_one(H,q[:76],e,rounds=4,protected=protected)
        if f<err:q[:76]=candidate
    audit(q,spec)
    return q,e,w,hi""")
f.write_text(t)
f=Path("run.in")
t=f.read_text().replace('    if not args.smoke:\n        for i,(alpha,eta) in enumerate(((.013,3e-7),(.004,8e-8),(.028,3e-8))):',"""    if not args.smoke:
        for i,eta in enumerate((1.2e-6,5e-7,1.5e-7,8.e-7,2.e-7,6.e-8)):
            e1=min(ledger.rows.values(),key=key)['metrics']['e1_mHa']
            alpha=(.11 if e1>21.5 else .045 if e1>19.65 else .016 if e1>18.3 else .004)
            if i>=4:alpha=(.013 if i==4 else .028)""").replace("state,spec=ledger.step(f'fit_{i}',lambda:fit(eta,260,.01987))","""state,spec=ledger.step(f'fit_{i}',lambda:fit(eta,260,.01987))
            if ledger.rows[f'fit_{i}']['metrics']['passes']:break
            if i>=1 and min(v['metrics']['e2_mHa'] for v in ledger.rows.values())>24:break""")
t=t.replace("    if args.smoke or any(z['metrics']['passes'] for z in ledger.rows.values()):","""    if args.smoke or any(z['metrics']['passes'] for z in ledger.rows.values()):""")
t=t.replace("    base,_=ledger.best()", "    base,_=ledger.best()\n    if args.smoke and not task['rescue']:base=(q,e,w,hi)")
t=t.replace("    if args.cpu:os.environ['COUPLED_GPU']='0'","    if args.cpu:os.environ['COUPLED_GPU']='0'\n    if args.smoke:os.environ['CUDA_VISIBLE_DEVICES']=''")
t=t.replace('    if args.worker and not args.cpu:strict_gpu()',"""    if args.worker and not args.cpu:strict_gpu()""")
t=t.replace('    if args.smoke:\n        args.out=',"""    if args.smoke:
        args.out=""")
t=t.replace('    args=cli.parse_args()',"""    args,other=cli.parse_known_args()
    if other:say('ignoring extra queue arguments',other)""")
f.write_text(t)
generate()
