# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
src=Path('cachedd147.py').read_text()
src=src.replace('if d_cur in observed:step_bud=-observed[d_cur]',"""if d_cur in observed and d_cur<=71:step_bud=-observed[d_cur]
            elif d_cur==72:rng=np.random.default_rng(pose_seed)
            if step_bud>0:step_bud=max(step_bud,32000000)""")
src=src.replace('    n_stream = 0','''    # The final bank contains only the address with low bits 000.
    # Extend the 184-bit paired high vectors to the full 185-bit domain.
    # Work in that domain directly instead of retaining the post-prefix lift.
    import os
    extra=int(os.environ.get("EXTRA147","1"))
    if extra:
        assert H_full==185 and H_steer==184 and W_cnt==96
        H_steer=H_full
        mask_steer=(1<<185)-1
        T_post=None
        free_steer=list(base.values())
        rand=np.random.default_rng(extra)
        pairs=[(o,a,b,F|(int(rand.integers(2))<<184),G|(int(rand.integers(2))<<184)) for o,a,b,F,G in pairs]
        # Align the anchor extensions with the original pool, preserving their span.
        Bp=d._lookup({j:v&((1<<184)-1) for j,v in live.items()})
        anchors_steer=[dot(d._solve(Bp,z),live) for z in anchors_steer]
        print('FULL',len(d._span(list(live.values())+free_steer+[z for j in unemitted for z in pairs[j][3:]])),flush=True)
    n_stream = 0''')
src=src.replace('    while unemitted:\n        next_low=', '    while unemitted:\n        next_low=')
src=src.replace('                raise ValueError("missed zero-stall prefix")','                raise ValueError("missed zero-stall prefix")')
src=src.replace('    while unemitted:\n        next_low=len(stack)', '''    while unemitted:
        next_low=len(stack)''')
src=src.replace('if next_low < 4 and (not unemitted or unemitted[0]>=neligible or next_low==3):','if next_low < 4 and (unemitted[0]>=neligible or next_low==3):')
Path('full147.py').write_text(src)
b=Path('used147.py').read_text().replace('from cachedd147','from full147').replace("os.environ['TRACE147']='d'+str(alt)","os.environ['TRACE147']='d155';os.environ['EXTRA147']=str(alt)")
Path('try147.py').write_text(b)
