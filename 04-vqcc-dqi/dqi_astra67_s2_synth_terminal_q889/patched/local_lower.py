# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Fresh local IR only. Restrict planning to the small terminal return stage.

All inputs start out unknown. The plan is recalculated from this build and is
never transferred across builds. The verification applies to the whole circuit.
"""
from pathlib import Path
import inspect,json,sys,types,gc
from collections import Counter
import post as p
from post import ROOT,K,ED,RT,MO,MF,dump,digest,np
F=ROOT/('stack' if __name__=='__main__' and 'stack' in sys.argv else 'fusion')
D=F/'local'
sys.path.insert(0,str(F/'code'))
import retain,andmerge,rankmerge

def project(path,view):
    k=K.read(str(path))
    report=json.loads(path.with_suffix('.resources.json').read_text())
    r=next(i for i in report['stages'] if i['stage']=='terminal_return')
    qnames=[' q'+str(i) for i in range(k.num_qubits)]
    pos=[]
    with view.open('w',newline='\n') as f:
        for i in sorted(p.LA.register_qubits(k)):
            f.write('APPEND_TO_REGISTER q%d r0\n'%i)
            pos.append(-1)
        for i,t,qs in RT.ops_stream(k,r['start'],r['stop']):
            if t==K.PUSH_CONDITION:s='PUSH_CONDITION b0'
            elif t==K.POP_CONDITION:s='POP_CONDITION'
            elif qs is not None:
                which=qs if t&48!=16 else (qs,)
                s=K.NAMES[t&127]+''.join(qnames[q] for q in which)+(' b0' if t&64 else '')+(' if b0' if t&128 else '')
            else:continue
            f.write(s+'\n')
            pos.append(i)
    return pos,k.num_bits

def edit(path,dst,pos,repl,post):
    edits=[]
    for j,body in sorted(repl.items()):
        i=pos[j]
        assert i>=0
        edits.append(f'replace {i} => '+ '; '.join(x.strip() for x in body) if body else f'delete {i}')
    for j,body in sorted(post.items()):
        assert pos[j]>=0
        edits.append(f'insert {pos[j]+1} => '+'; '.join(x.strip() for x in body))
    if not edits:return path
    script='\n'.join(edits)+'\n'
    dst.with_suffix('.qed').write_text(script)
    ED.edit_file(path,script,dst)
    p.ledger(dst,F)
    return dst

def conservative_inputs():
    # Keep the planner's idle-window rules while assigning a distinct variable
    # to every incoming ancilla until an unconditional reset is observed.
    source=inspect.getsource(retain.scan)
    old='for q in regq: h[q] = rnd(64)'
    assert source.count(old)==1
    exec(compile(source.replace(old,'for i in range(889): h["q"+str(i)] = rnd(64)'),'<unknown input at stage boundary>','exec'),vars(retain))

def main():
    D.mkdir(exist_ok=True)
    raw=F/'full.kmb'
    assert (F/'fusion_counts.json').exists()
    p.ledger(raw,F)
    if F.name=='stack':
        from apply_jet import apply
        raw=apply(raw,F)
    conservative_inputs()
    view=D/'raw.view'
    pos,bits=project(raw,view)
    reg=retain.read_registers(view)
    assert len(reg)==840
    occ,idle,n=retain.scan(view,reg)
    assert n==len(pos)
    repl,extra,st=retain.plan(occ,idle,bits,n_lines=n,extra=[],max_hops=8)
    print('retention',st,flush=True)
    log=dict(source=digest(raw),region='terminal_return',retain=st)
    path=edit(raw,D/'retained.kmb',pos,repl,extra)
    a=D/'retained.view'
    pos,_=project(path,a)
    chosen,cen=andmerge.plan(a)
    out=D/'merged.view'
    removed=andmerge.apply(a,chosen,out)
    sizes={j:(3 if (cls,role) in [('t2free',1),('t1free',2)] else 0)
          for p1,p2,cls in chosen for j,role in ((p1,1),(p2,2))}
    amap={}
    with out.open() as f:
        j=0
        for index in sorted(sizes):
            for _ in range(index-j):next(f)
            amap[index]=[next(f) for _ in range(sizes[index])]
            j=index+1
    path=edit(path,D/'merged.kmb',pos,amap,{})
    log.update(merged=removed,census=cen)
    print('merged',removed,flush=True)
    # Re-project after AND edits so indices still name actual binary operations.
    rankview=D/'rank.view'
    pos,_=project(path,rankview)
    edits,census=rankmerge.plan(rankview)
    check,_=rankmerge.plan(rankview,seed=550889)
    assert edits==check
    log['rankmerge']=census
    print('rankmerge',census,flush=True)
    if edits:
        lines=rankview.read_text().splitlines(keepends=True)
        for i,body in edits.items():
            assert lines[i].startswith('CCX ') and ' if ' not in lines[i]
            edits[i]=body.replace(chr(0)+'KEEP'+chr(0),lines[i]).splitlines()
        path=edit(path,D/'rank.kmb',pos,edits,{})
    def region():
        return next(r for r in json.loads(path.with_suffix('.resources.json').read_text())['stages'] if r['stage']=='terminal_return')
    stat,rows=p.measure_runs(path,[region()])
    log['measure_first']=stat
    if rows:
        rec=MF.apply_rewrite(str(path),str(D/'first.kmb'),rows)
        dump(D/'first.json',rec)
        path=D/'first.kmb'
        p.ledger(path,F)
    k=K.read(str(path))
    r=region()
    hits=RT.analyse(k,r['start'],r['stop'])['sites']
    selected,skip=MO.select(k,hits)
    lines,bits=MO.edit_lines(selected,k.num_bits)
    log['measure_out']=dict(selected=len(selected),excluded=dict(skip),bits=bits)
    if bits:
        ED.edit_file(path,'\n'.join(lines)+'\n',D/'out.kmb')
        path=D/'out.kmb'
        p.ledger(path,F)
    log.update(selected=path.relative_to(ROOT).as_posix(),sha256=digest(path))
    dump(F/'lowering.json',log)
    print('lowered',log,flush=True)

if __name__=='__main__':main()

