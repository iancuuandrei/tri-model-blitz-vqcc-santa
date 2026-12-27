# SPDX-License-Identifier: Apache-2.0
"""Exact column scheduling for freshly generated IR.

Inspired by Shreyansh's six-wire cache. No public block positions, wire lists
or netlists are consulted. A second CCX is eligible only after a backwards
proof of both controls. Collapse the columns of the replay into a live basis.
"""
from pathlib import Path
import itertools,json,bisect,sys
from collections import Counter
import post as p
from post import ROOT,K,ED,np,dump,digest
from find_pairs import pairs
import specialize as spec

def ones(x):
    while x:
        a=x&-x
        yield a.bit_length()-1
        x^=a

def basis(xs):
    cols=[]
    table={}
    packed=[]
    for y in xs:
        x=y
        entry=0
        while x:
            m=x.bit_length()-1
            if m not in table:
                bit=1<<len(cols)
                table[m]=(x,bit^entry)
                cols.append(y)
                entry=bit
                break
            v,code=table[m]
            x^=v;entry^=code
        packed.append(entry)
        test=0
        for i in ones(entry):test^=cols[i]
        assert test==y
    return cols,packed

def reduce_rank(xs,limit):
    # At each step select the hyperplane with the greatest number of
    # surviving columns. For a single rank drop this is an exhaustive search.
    keep=list(range(len(xs)))
    while keep:
        b,coords=basis([xs[i] for i in keep])
        if len(b)<=limit:return keep,b,coords
        if len(b)>16:keep=keep[:16];continue
        code=max(range(1,1<<len(b)),key=lambda h:sum((v&h).bit_count()%2==0 for v in coords))
        keep=[i for i,v in zip(keep,coords) if not (v&code).bit_count()%2]
    return [],[],[]

def pullback(history,t):
    v=1<<t
    for op,a,b,c in reversed(history):
        if op==33:
            if v>>a&1:v^=1<<b
        elif op==34:
            if ((v>>a)^(v>>b))&1:v^=(1<<a)|(1<<b)
        elif op==49:
            if (v>>a|v>>b)&1:return 0
        elif op!=17:return 0
    return v

def groups(k,events):
    src=ED.Source(k)
    def events_in(block):
        a,b=block[0][1],block[-1][1]+1
        cnt=src.at(a)
        seq=[]
        at={e[1]:e for e in block}
        good=[]
        for i,op in enumerate(k.op_types[a:b].tolist(),a):
            if op==49:
                j=cnt['q3'];cnt['q3']+=1
                u,v,w=(int(src.src[n][j]) for n in ('qqq0','qqq1','qqq2'))
                if i in at:
                    assert [u,v,w]==at[i][5:]
                    image=pullback(seq,w)
                    if image:good.append((at[i],image))
                seq.append((op,u,v,w))
            elif op in (33,34):
                j=cnt['q2'];cnt['q2']+=1
                seq.append((op,int(src.src['qq0'][j]),int(src.src['qq1'][j]),0))
            elif op!=17:return []
        return good
    block=[]
    for e in events:
        if block and (e[1]-block[-1][1]>160 or e[0]>=block[0][1]):
            g=events_in(block)
            if g:yield block[0][1],g
            block=[]
        block.append(e)
    if block:
        g=events_in(block)
        if g:yield block[0][1],g

def plan(k,events,macros,cap):
    reserved=sorted((r['start'],r['stop']) for r in macros)
    taken=set()
    end=[-1 for i in range(cap)]
    plans=[]
    for before,g in groups(k,events):
        start=min(e[0] for e,v in g)
        stop=max(e[1] for e,v in g)
        if any(e[0] in taken or e[1] in taken for e,v in g):continue
        if any((lo<=before<hi) or (before<=lo<=stop) or any(lo<=r[0]<hi for r,v in g) for lo,hi in reserved):continue
        need=6 if any(lo<=before and start<hi for lo,hi in reserved) else 0
        reg=[j for j in range(need,cap) if end[j]<start]
        if not reg:continue
        keep,B,codes=reduce_rank([v for e,v in g],len(reg))
        if not keep:continue
        wires=reg[:len(B)]
        for j in wires:end[j]=before
        members=[g[i][0] for i in keep]
        for r in members:taken.update(r[:2])
        plans.append(dict(at=before,from_op=start,to_op=stop,qubits=[889+j for j in wires],basis=[list(ones(v)) for v in B],
                          codes=codes,members=members,size=len(members),rank=len(B)))
    return plans

def edits(plans,next_bit):
    cmds=[]
    for group in plans:
        reg=group['qubits']
        mask=list(range(next_bit,next_bit+len(reg)))
        next_bit+=len(reg)
        prefix=[]
        for r,targets,m in zip(reg,group['basis'],mask,strict=True):
            for t in targets:prefix.append(f'CX q{r} q{t}')
            prefix.append(f'HMR q{r} b{m}')
        cmds.append((group['at'],0,'insert '+str(group['at'])+' => '+'; '.join(prefix)))
        for (i,j,a,b,t,d,e,f),code in zip(group['members'],group['codes'],strict=True):
            add=[f'CX q{t} q{reg[idx]}' for idx in ones(code)]
            left=add+[f'CCX q{a} q{b} q{t}']+add
            right=[f'CZ q{d} q{e} if b{mask[idx]}' for idx in ones(code)]
            assert right
            cmds.append((i,1,'replace '+str(i)+' => '+'; '.join(left)))
            cmds.append((j,1,'replace '+str(j)+' => '+'; '.join(right)))
    return cmds

def main(folder,name,emit):
    path=folder/name
    out=folder/'ablation'
    out.mkdir(exist_ok=True)
    events,data=pairs(path)
    k,meta,ir,cases=spec.plan(path,expected=0)
    cases=[c for c in cases if c['need']==895]
    draws={}
    curves={}
    for q in (1,5,6,9,10,11):
        row=plan(k,events,[],q)
        curves[str(889+q)]=sum(x['size'] for x in row)
    # Trade a wider reciprocal for its 42-column replay when only one
    # five-gate improvement blocks the additional six clean cache wires.
    initial=plan(k,events,cases,11)
    cuts=set()
    for g in initial:
        overlap=[r for r in cases if r['start']<=g['at'] and g['from_op']<r['stop']]
        if g['rank']==5 and g['size']==9 and len(overlap)==1:
            cuts.add(overlap[0]['start'])
    reduced=[r for r in cases if r['start'] not in cuts]
    proposal=plan(k,events,reduced,11)
    def benefit(strategy,blocks):
        return sum(g['size'] for g in strategy)+sum(m['saving'] for m in blocks)
    if benefit(proposal,reduced)>benefit(initial,cases):
        plans,cases=proposal,reduced
    else:plans=initial
    savings=sum(g['size'] for g in plans)
    inv=sum(c['saving'] for c in cases)
    stats=dict(parent=data['sha256'],controls_proved=len(events),phase_only=False,
        cache_only_by_Q=curves,inverse_blocks=len(cases),inverse_saving=inv,cache_saving=savings,
        total_savings=savings+inv,combined_static_T=data['static_T']-savings-inv,combined_width=900,
        rank_histogram=dict(Counter(g['rank'] for g in plans)),cache_groups=len(plans))
    dump(out/'plan.json',dict(stats=stats,plans=plans,macros=[{k:v for k,v in c.items() if k!='binding'} for c in cases]))
    print(stats,flush=True)
    if not emit:return
    ops=[]
    scratch=0
    for c in cases:
        q,b=c['binding']
        s=spec.substitute(c['old'],c['new'],q,b,c['aux'],k.num_bits,ir,meta)
        scratch=max(scratch,ir[c['new']].num_bits)
        ops.append((c['start'],1,f"replace {c['start']}:{c['stop']} => {s}"))
    ops+=edits(plans,k.num_bits+scratch)
    script='\n'.join(x for i,typ,x in sorted(ops))+'\n'
    (out/'changes.qed').write_text(script)
    output=out/'q900.kmb'
    ED.edit_file(path,script,output)
    p.ledger(output,folder)
    built=json.loads(output.with_suffix('.resources.json').read_text())
    assert built['static_T']==stats['combined_static_T'] and built['Q']==900
    print('emitted',built['sha256'],flush=True)
if __name__=='__main__':
    folder=ROOT/sys.argv[1]
    assert folder.name in ('fusion','stack') and folder.parent==ROOT
    main(folder,'local/first.kmb' if folder.name=='stack' else 'width_final/q889.kmb','--emit' in sys.argv)

