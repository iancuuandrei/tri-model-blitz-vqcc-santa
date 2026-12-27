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
    if name=='parent':
        base=root.parent/'dqi_astra_q889_grand_fusion'
        obj=json.loads((base/'results.json').read_text())
        return base/'dqi.kmb',obj['resources'],obj['verified']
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

def account(name,out,receipt):
    import kickmix as km
    from dqi import verify_submission_dqi as official
    path,r,verified=inputs(name)
    if receipt is not None: verified=json.loads(Path(receipt).read_text())
    digest=verified['circuit_sha256']
    model=json.loads((out/'model.json').read_text())
    assert digest==r['sha256']==model['digest']
    trials=verified['verified_shots']
    assert trials==102400
    salt=verified.get('salt','')
    seed=official._initial_seed(digest,salt)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(8*(trials//256),dtype=np.uint64).reshape(-1,2,4)
    routines={s:km.Circuit((out/(s+'.kmx')).read_text().replace('PUSH_CONDITION b','PUSH_CONDITION if b')) for s,d in model['model'].items() if d['operations']}
    paid={s:Counter({k:v*trials for k,v in item['fixed'].items()}) for s,item in model['model'].items()}
    keys=['CCX','CCZ','CSWAP']
    for i,rs in enumerate(seeds):
        sim=km.Simulator(batch_size=256,counting_operations=True,seed=int.from_bytes(rs[1],'little'))
        for row in r['stages']:
            s=row['stage']
            if s not in routines:continue
            sim.clear_operation_statistics()
            sim.do(routines[s])
            stats=dict(sim.operation_statistics())
            paid[s].update({k:stats.get(k,0) for k in keys})
    remainder=Counter({k:verified['shot_operation_counts'][k] for k in keys})
    for s,values in paid.items():remainder.subtract(values)
    print('independently inferred scan by type',remainder,flush=True)
    # Every active position has one CCZ. A checked position always
    # contributes five pair products, with one saved per parity relation.
    # Only the remaining five CCX and CCZ are mask-controlled on those cells.
    scan_report=json.loads((root/'stack/trace_scan.json').read_text())
    extra=remainder['CCX']-10*remainder['CCZ']+scan_report['checks']*trials
    assert remainder['CSWAP']==0 and extra%5==0
    assert 0<=extra<=5*(4026*trials-remainder['CCZ'])
    assert 0<remainder['CCZ']<=4026*trials
    paid['chien']=remainder
    table=[]
    for r0 in r['stages']:
        s=r0['stage']
        count=sum(paid[s].values())
        assert r0['unconditional_T']*trials<=count<=r0['static_T']*trials
        table.append(dict(stage=s,static=r0['static_T'],gate_shots=dict(paid[s]),charged=count/trials))
    total=sum(sum(e['gate_shots'].values()) for e in table)
    assert total/trials==verified['toffoli_count']
    print('matched',total/trials,flush=True)
    (out/'charged.json').write_text(json.dumps(dict(digest=digest,shots=trials,salt=salt,table=table,total=total/trials),indent=2))
if __name__=='__main__':
    mode,name,folder,*args=sys.argv[1:]
    out=(root/folder).resolve()
    assert out.is_relative_to(root)
    if mode=='compile':compile_counts(name,out)
    elif mode=='audit':account(name,out,args[0] if args else None)
    else:raise ValueError(mode)

