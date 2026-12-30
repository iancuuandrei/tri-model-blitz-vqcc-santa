# SPDX-License-Identifier: Apache-2.0
# Hybrid revision: enter the aligned chart at 6.
"""Deploy the padding-based isolated-zero correction inside the actual held package."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;out=Path(sys.argv[sys.argv.index('--out')+1]);slot=17
if '--head-slot' in sys.argv:
    i=sys.argv.index('--head-slot');slot=int(sys.argv[i+1]);del sys.argv[i:i+2]
negative='--negative-seed' in sys.argv
if negative:sys.argv.remove('--negative-seed')
mode=0
if '--isolated-bits' in sys.argv:
    i=sys.argv.index('--isolated-bits');mode=int(sys.argv[i+1]);del sys.argv[i:i+2]
    assert 1<=mode<=24
omit='--omit-head-phase' in sys.argv
if omit:sys.argv.remove('--omit-head-phase')
ec=out/'code/confluent_ext.py';s=ec.read_text()
if '--terminal-guard' in sys.argv:
    sys.argv.remove('--terminal-guard')
    assert '--native-seed' in sys.argv
    comp=out/'code/component.py';driver=comp.read_text();anchor='inst = CE.install(V7)'
    assert driver.count(anchor)==1
    driver=driver.replace(anchor,"sys.path.insert(0,"+repr(str(HERE))+")\nimport terminal_guard\nterminal_guard.patch(CODE/'endnode.py')\n"+anchor)
    comp.write_text(driver)
    witness='        Tail.zero_xor(b, heads[sl + 1], z)'
    assert s.count(witness)==1
    s=s.replace(witness,witness+'\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)')
handoff='--ripple-mask-handoff' in sys.argv
if handoff:
    assert mode==24
    sys.argv.remove('--ripple-mask-handoff')
norm_pay='--norm-pay' in sys.argv
if norm_pay:
    sys.argv.remove('--norm-pay');sys.path.insert(0,str(HERE))
    import norm_zero_payment
    drop='--negative-norm-pay' in sys.argv
    if drop:sys.argv.remove('--negative-norm-pay')
    free='--free-norm-pay' in sys.argv
    if free:sys.argv.remove('--free-norm-pay')
    s=norm_zero_payment.patch(s,drop,free)
if '--jet-prefix' in sys.argv:
    i=sys.argv.index('--jet-prefix');last=int(sys.argv[i+1]);del sys.argv[i:i+2]
    assert last in range(1,17,2)
    base='            Synthesis.emit_closing(builder, old_N, old_D, old_P, rec)'
    assert s.count(base)==1
    s=s.replace(base,f'            if rec.node_index in range(1, {last+1}, 2):\n                guard.closing(builder, old_N, old_D, old_P, rec)\n            else:\n    '+base)
if '--first-tail' in sys.argv:
    i=sys.argv.index('--first-tail');first=int(sys.argv[i+1]);del sys.argv[i:i+2]
    assert first in (1,3,5,7,9,11,13,15,17,19)
    for old,new in (('FIRST_TEST = 19',f'FIRST_TEST = {first}'),('RIPPLE_SLOTS = tuple(range(31, 16, -2))',f'RIPPLE_SLOTS = tuple(range(31, {max(0,first-3)}, -2))')):
        assert s.count(old)==1
        s=s.replace(old,new)
q='        synthesis = []'
r="        N0, D0 = record['end_out']"
assert s.count(q)==s.count(r)==1
if '--native-seed' in sys.argv:
    sys.argv.remove('--native-seed')
    assert not mode and not omit
else:
    s=s.replace(q,f"        sys.path.insert(0,{str(HERE)!r});import ripple_seed\n        ripple_seed.apply(builder,Tail,heads,N,D,{slot})\n"+q)
    s=s.replace(r,r+f"\n        import ripple_seed\n        ripple_seed.apply(builder,Tail,heads,N0,D0,{slot},True,{negative})")
if omit:
    a='add_scaled(builder, h[12:], h[:12], t_); builder.cz(mask, h); add_scaled(builder, h[12:], h[:12], t_)'
    assert s.count(a)==1
    s=s.replace(a,"add_scaled(builder, h[12:], h[:12], t_); builder.cz(mask, h)\n                if sl=="+str(slot)+":ripple_seed.drop_payment(builder,Tail,heads,sl,h,mask)\n                add_scaled(builder, h[12:], h[:12], t_)")
if mode:
    needle='import ripple_seed\n        ripple_seed.apply'
    assert s.count(needle)==2
    s=s.replace(needle,"import ripple_seed\n        ripple_seed.selected=ripple_seed.isolated_only("+str(mode)+")\n        ripple_seed.apply")
if handoff:
    sys.path.insert(0,str(HERE))
    # Read the small source as text here: kickmix loads only after V7.configure().
    witness='        Tail.zero_xor(b, heads[sl + 1], z)'
    assert s.count(witness)==1
    s=s.replace(witness,witness+'\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)')
    s=s.replace('ripple_seed.selected=ripple_seed.isolated_only(24)','import ripple_mask_handoff as _rm;ripple_seed.selected=_rm.selected')
ec.write_text(s)
p=HERE.parent/'20261119T020200Z-return-payments/build_carry.py'
rank62='--rank62' in sys.argv
if rank62:sys.argv.remove('--rank62')
if '--field63' in sys.argv or '--low-endpoint' in sys.argv or rank62:
    low='--low-endpoint' in sys.argv or rank62
    for opt in ('--low-endpoint','--field63'):
        if opt in sys.argv:sys.argv.remove(opt)
    sys.argv.extend(['--nodes','7,8,9,10,11,12,13,14,15,16' if rank62 else '9,10,11,12,13,14,15,16','--pair-terms','minorcircuit_22187.json' if rank62 else 'pairex_21990_steps1143.json'])
    p=p.parent/('build_whole_lowendpoint.py' if low else 'build_whole_aligned.py')
exec(compile(p.read_text(),str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
