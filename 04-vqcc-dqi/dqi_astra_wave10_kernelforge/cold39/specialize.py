# SPDX-License-Identifier: Apache-2.0
"""Specialize the source compiler's own inverse blocks using native Kickmix IR.

This pass accepts only the compiler output and its source-derived post-pass children.
No third party gate stream, precomputed edit list, or public circuit is an input.
"""
from pathlib import Path
import argparse, csv, gc, json, os, re, sys
from collections import Counter
import post as p
from post import K, ED, ROOT, dump, digest

D=ROOT/'macros'
F=ROOT/'fusion'
PAIR={'fresh61':'fresh59','defer66':'defer61','keep66':'keep61'}
def load(path):return json.loads(path.read_text())
def matches(raw,code):
    start=0
    while (j:=raw.find(code,start))>=0:
        yield j
        start=j+len(code)

def name_for(key):
    if key.startswith('qqq'):return 'q3'
    if key.startswith('qq'):return 'q2'
    if key=='q0':return 'q1'
    return key

def bijection(old,src,i,stop):
    # All operands and all condition bits must correspond under one bijection.
    begin=src.at(i)
    end=src.at(stop)
    q={};b={}
    for key in ED.U32:
        idx=name_for(key)
        local=old.stream(key)
        data=src.src[key][begin[idx]:end[idx]]
        assert len(local)==len(data)
        table=q if key.startswith('q') else b
        for a,z in zip(local.tolist(),data.tolist()):
            if table.setdefault(a,z)!=z:return None
    if len(set(q.values()))!=len(q) or len(set(b.values()))!=len(b):return None
    if len(q)!=old.num_qubits or len(b)!=old.num_bits:return None
    return q,b

def substitute(old,new,q,b,extra,first_bit,ir,meta):
    inp=meta[old];out=meta[new]
    qm={z:q[a] for a,z in zip(inp['inputs']+inp['live'],out['inputs']+out['live'],strict=True)}
    bm={z:b[a] for a,z in zip(inp['mask'],out['mask'],strict=True)}
    rest=sorted((set(q.values())|set(extra))-set(qm.values()))
    for i in range(out['Q']):
        if i not in qm:qm[i]=rest.pop(0)
    assert not rest and len(qm)==len(set(qm.values()))==out['Q']
    for i in range(ir[new].num_bits):
        if i not in bm:bm[i]=first_bit+i
    dec=K.Decoder(ir[new])
    def mapwire(m):
        kind,val=m.groups()
        return kind+str((qm if kind=='q' else bm)[int(val)])
    return '; '.join(re.sub(r'([qb])(\d+)',mapwire,dec.text(i)) for i in range(len(ir[new].op_types)))


def plan(path,expected=2):
    meta=load(D/'interfaces.json')
    ir={name:K.read(str(D/(name+'.kmb'))) for name in meta}
    k=K.read(str(path))
    original=load(path.with_suffix('.resources.json'))
    assert digest(path)==original['sha256']
    assert k.num_qubits==889
    # The converter has 865 live wires. Scratch IDs must be proven per site.
    # Both forward scalar sites end a scratch lifetime on explicit resets.
    # The reverse scalar follows conditional cleanup and uses six new slots.
    assert all(r['entry']==865 for r in original['stages'] if r['stage'] in ('converter','converter_return'))
    raw=k.op_types.tobytes()
    found=[]
    for old in PAIR:
        code=ir[old].op_types.tobytes()
        found.extend((i,i+len(code),old) for i in matches(raw,code))
    from clean_slots import Scratch
    clean=Scratch(k)
    source=ED.Source(k)
    cases=[]
    for i,end,old in sorted(found):
        if i<source.pos:raise ValueError(('overlap',i,old))
        m=bijection(ir[old],source,i,end)
        if not m:continue
        q,b=m
        new=PAIR[old]
        stage=next(r['stage'] for r in original['stages'] if r['start']<=i<end<=r['stop'])
        if old=='fresh61' and stage=='converter':
            assert all(q[j]<865 for j in range(12))
            extra=clean.slots(i,set(q.values()))
            assert not set(extra) & set(q.values())
            assert len(extra)==6
        else:
            # Six additional clean physical qubits. Free these at the end of
            # each block, so they can be used again by any later replacement.
            extra=list(range(889,895))
        cases.append(dict(start=i,stop=end,old=old,new=new,stage=stage,
                  need=max(889,max(extra)+1),saving=meta[old]['T']-meta[new]['T'],
                  aux=extra,source=[q[j] for j in range(12)],binding=m))
    print("Bijections",Counter((c['stage'],c['old']) for c in cases),flush=True)
    assert sum(c['need']==889 for c in cases)==expected
    return k,meta,ir,cases

def main(which,widths):
    assert (F/'fusion_counts.json').is_file()
    if which=='raw':path=F/'full.kmb'
    elif which=='merged':
        path=F/'post_0_8/merged.kmb'
        if not path.with_suffix('.resources.json').exists():p.ledger(path,F)
    elif which=='retained':path=ROOT/(F/'candidate.txt').read_text().strip()
    else:path=ROOT/load(F/'lowering.json')['selected']
    assert path.resolve().is_relative_to(F)
    dest=F/('width_'+which)
    dest.mkdir(exist_ok=True)
    k,meta,ir,cases=plan(path)
    report=dict(parent=digest(path),name=path.name,matches=[{k:v for k,v in c.items() if k!='binding'}for c in cases])
    dump(dest/'bindings.json',report)
    for width in widths:
        chosen=[c for c in cases if c['need']<=width]
        lines=[]
        for c in chosen:
            q,b=c['binding']
            ops=substitute(c['old'],c['new'],q,b,c['aux'],k.num_bits,ir,meta)
            lines.append(f"replace {c['start']}:{c['stop']} => {ops}")
        stem=dest/f'q{width}'
        script='\n'.join(lines)+'\n'
        stem.with_suffix('.qed').write_text(script)
        output=stem.with_suffix('.kmb')
        ED.edit_file(path,script,output)
        stats=p.ledger(output,F)
        rec=load(output.with_suffix('.resources.json'))
        assert rec['Q']==width and rec['static_T']==k.counts['qqq']-sum(c['saving']for c in chosen)
        print('specialized',width,len(chosen),rec['static_T'],rec['sha256'],flush=True)
    return dest

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('which',choices=['raw','retained','final','merged'])
    ap.add_argument('widths',nargs='*',type=int)
    args=ap.parse_args()
    main(args.which,args.widths)
