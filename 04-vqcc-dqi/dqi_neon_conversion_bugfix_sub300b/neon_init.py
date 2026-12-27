# SPDX-License-Identifier: Apache-2.0
"""Configure the freshly prepared clean-source m4 workspace with neon_stack_core (ALL 6 STRIKES)."""
from pathlib import Path
import sys
import prepare

home = Path(__file__).resolve().parent
folder = home / sys.argv[1]
assert folder.parent == home

# 1. Wire neon_stack_core into code/component.py (aliased as fusion_core for scalar_events!)
src = folder / 'code/component.py'
text = src.read_text()
text = prepare.replace(text, 'close_sources()', 'trace.stamp("v7 loaded")')
text = prepare.replace(
    text,
    'b = trace.Meter(km.CircuitBuilder(), a.out); b.set_max_qubits(a.maxq)',
    """close_sources()
import neon_stack_core as fusion_core
sys.modules["fusion_core"] = fusion_core
fusion_core.install(V7, CE, inst, a.out)
b = trace.Meter(km.CircuitBuilder(), a.out); b.set_max_qubits(int(os.getenv('WIDTH','889')))""",
)
text = prepare.replace(
    text,
    'b.complete()',
    """b.complete()
fusion_core.report(a.out)""",
)
prepare.write(src, text)

# 2. Replace m4 call-number tracker with semantic scalar_events
hook = folder / 'fixed_input/runs/20261118T032100Z-dqi-outer-splice/build_held_handoffs.py'
prepare.write(
    hook,
    prepare.replace(
        hook.read_text(),
        'import atexit,held_scalar_handoffs;atexit.register(held_scalar_handoffs.install',
        'import atexit,scalar_events;atexit.register(scalar_events.install',
    ),
)

# 3. Patch phase_lift into emit_pairwalk.py restore_divide (if not already patched)
walk = folder / 'fixed_input/runs/20261118T033800Z-dqi-block-source/emit_pairwalk.py'
wtxt = walk.read_text()
if 'import phase_lift as lift' not in wtxt:
    wtxt = prepare.replace(
        wtxt,
        '    ni=O._inverse_norm(b,s,2048);adjs=',
        """    import phase_lift as lift
    pays=[(w,h.old_target_mask) for (w,r),h in zip(rets,heads)]
    ni=lift.norm_paid(b,s,pays,2048)
    inverse_debts=O.Prior.inverse_twelve_deferred(b,ni)
    ar._repay_norm_source_masks(b,s,inverse_debts,2048)
    adjs=""",
    )
    wtxt = prepare.replace(
        wtxt,
        'CE.quotient_phase_multi(O,b,s,ni,[(w,head.old_target_mask) for (w,r),head in zip(rets,heads)],2048)',
        'lift.emit(b,s,ni,pays,2048)',
    )
    prepare.write(walk, wtxt)

# 4. Enable --free-norm-pay in run.py
rp = folder / 'run.py'
rtxt = rp.read_text()
if '--free-norm-pay' not in rtxt:
    rtxt = prepare.replace(rtxt, '--norm-pay --first-tail', '--norm-pay --free-norm-pay --first-tail')
    prepare.write(rp, rtxt)

print('Configured neon_stack_core cleanly in', folder)
