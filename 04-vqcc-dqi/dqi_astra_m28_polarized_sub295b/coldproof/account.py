# SPDX-License-Identifier: Apache-2.0
"""Compute exact charged counts by stage without editing a circuit.
Reads a local source build in place. The only generated diagnostic is a classical
dependency program. No quantum operands or external KMB are copied into it.
"""
import json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
def inputs(name):
    path=root/name
    assert path.resolve().is_relative_to(root)
    return path,json.loads(path.with_suffix('.resources.json').read_text()),None

def compile_counts(name,out):
    import post as p
    path,r,_=inputs(name)
    assert p.digest(path)==r['sha256']
    k=p.K.read(str(path))
    ops=k.op_types
    stream=p.ED.Source(k)
    deps=set()
    out.mkdir(exist_ok=True,parents=True)
    by_stage=[]
    for row in r['stages']:
        a,z=row['start'],row['stop']
        start=stream.at(a)
        end=stream.at(z)
        by_stage.append((row,start,end))
    model={}
    for row,start,end in reversed(by_stage):
        a,z=row['start'],row['stop']
        stage=row['stage']
        t=ops[a:z]
        draws=int(np.count_nonzero(((t&127)==80)|((t&127)==18)))
        static=Counter()
        lines=[]
        if not deps and (not row['conditional_T'] or stage=='chien'):
            if stage!='chien':
                static.update({key:row.get(key,0) for key in ('CCX','CCZ','CSWAP')})
            assert not deps,(stage,sorted(deps)[:20])
            lines=['R q0']*draws
        else:
            # Backward-slice only predicates of charged nonlinear operations.
            # HMR, reset and unused random events advance the identical RNG stream.
            mask=((t&64)>0)|((t&127)==1)|((t&127)==18)|((t&48)==48)
            itb=iter(k.stream('b0')[start['b0']:end['b0']][::-1].tolist())
            ic=iter(k.stream('bc')[start['bc']:end['bc']][(t[t&128!=0]>=128)&mask[t&128!=0]][::-1].tolist())
            active=0; stack=[]
            for typ in t[mask][::-1].tolist():
                base=typ&127
                control=next(ic) if typ&128 else None
                bit=next(itb) if typ&64 else None
                if typ==1:stack.append((len(lines),active)); continue
                if typ==129:
                    last,was=stack.pop()
                    if was!=active:
                        lines.insert(last,'POP_CONDITION')
                        lines.append(f'PUSH_CONDITION b{control}')
                        deps.add(control)
                    continue
                if base==18:
                    lines.append('R q0')
                    continue
                if base in (48,49,50):
                    if stage=='chien':continue
                    if control is None and not stack:
                        static[p.K.NAMES[base]]+=1
                        continue
                    line=p.K.NAMES[base]+' q0 q1 q2'
                elif bit in deps:
                    if control is None and not stack and base!=66:deps.discard(bit)
                    line=('HMR q0' if base==80 else p.K.NAMES[base])+' b'+str(bit)
                else:
                    if base==80:lines.append('R q0')
                    continue
                if control is not None:
                    deps.add(control)
                    line+=f' if b{control}'
                lines.append(line); active+=1
            assert not stack;print('carry',len(deps),sorted(deps)[:5])
            assert next(itb,None)==next(ic,None)==None
            lines.reverse()
        (out/(stage+'.kmx')).write_text('\n'.join(lines)+'\n')
        model[stage]=dict(fixed=dict(static),draws=draws,operations=len(lines))
        print(stage,len(lines),draws,dict(static),flush=True)
    assert all(i>=4095*12 for i in deps),sorted(deps)[:12]
    (out/'model.json').write_text(json.dumps(dict(digest=r['sha256'],model=model),indent=2))
