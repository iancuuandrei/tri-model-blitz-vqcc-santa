# SPDX-License-Identifier: Apache-2.0
"""Defer two low functions until enough paired products have been emitted."""
from pathlib import Path
src=Path('lock144.py').read_text()
a=src.index('    _, low_plan = eng112.LOW[0]')
b=src.index('    slots = []',a)
src=src[:a]+'''    from select147 import menu
    choice=menu(pairs_raw,free_steer,H_steer)
    print("subset",seed,choice,flush=True)
    assert choice and choice[0]>=3 and choice[1]==10
    dr,n,neligible,planid,prefix,eligible=choice
    _,low_plan=eng112.LOW[planid]
'''+src[b:]
src=src.replace('for am, bm, z in low_plan:', 'for am, bm, z in low_plan[:2]:')
a=src.index('    ord_arr = ')
b=src.index('    H_sub_steer',a)
src=src[:a]+'''    order=list(prefix)+[i for i in eligible if i not in prefix]+[i for i in range(W_cnt) if i not in eligible]
    assert len(set(order))==len(order)==W_cnt
    pairs=[pairs_raw[i] for i in order]
''' +src[b:]
src=src.replace('if u is None or v is None:\\n                still','if u is None or v is None or ll.reduce(am)[0] or ll.reduce(bm)[0]:\\n                still')
src=src.replace('            else:\n                if debug:\n                    print(f"    [cache89] lock MISS', '            else:\n                raise ValueError("missed zero-stall prefix")\n                if debug:\n                    print(f"    [cache89] lock MISS')
src=src.replace('    while unemitted:\n        if try_emit_ready(T_post):','''    while unemitted:
        next_low=len(stack)
        if next_low < 4 and (not unemitted or unemitted[0]>=neligible or next_low==3):
            # Each deferred low AND replaces a high wire outside the residual span.
            before=len(live)
            live_proj=[v&mask_steer for v in live.values()]
            R_vecs=free_steer+[z&mask_steer for pi in unemitted for z in pairs[pi][3:]]
            keep_basis=d._intersect_spans(live_proj,R_vecs,H_steer)
            protect=anchors_steer+keep_basis
            print("DEFER",next_low,len(unemitted),len(keep_basis),len(live),flush=True)
            assert len(d._span(protect+free_steer))<len(live)
            release_high(protect)
            am,bm,z=low_plan[next_low]
            am,bm=dot(am,[1,2,4]+slots),dot(bm,[1,2,4]+slots)
            t=e.scratch(am,bm,"low")
            stack.append((t,am,bm));slots.append(1<<t)
            assert ll.add(z,1<<t) and len(live)==before-1
            continue
        if try_emit_ready(T_post):''')
src=src.replace('    recomp_w = recomps','    assert len(stack)==4\n    recomp_w = recomps')
Path('delayed147.py').write_text('# Modified for #147, Apache-2.0\n'+src)
src=Path('build147.py').read_text().replace('from lock144','from delayed147').replace('if alt:args.update(seed=alt,max_ccz=0,prefix_budget=88000000)',"""if alt:args.update(seed=alt%10000,pose_seed=alt,max_ccz=0,prefix_budget=170000000,n_pref_lock=10,allow_stalls=False,debug=True,max_gap_lock=28)""")
Path('long147.py').write_text(src)
