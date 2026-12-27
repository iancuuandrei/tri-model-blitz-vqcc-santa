#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained fixed-width delta/d inverse-square-root circuit."""
import os,hashlib,json,sys,argparse
from pathlib import Path
from collections import Counter
import numpy as np
from correction import correct
from endpoint import endpoint,mainstage
from primitives import K,circuit,front,report
ROOT=Path(__file__).resolve().parent
ENGINE_SHA='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
VERIFIER_SHA='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def angles(m,drop):
    record=json.loads((ROOT/'angles'/f'm{m}.json').read_text())[drop]
    assert record['input_count']==3133452 and record['margin']>0
    units=[0]*drop+[1<<(i+28) for i in range(drop,36)]
    for i,dx in enumerate(record['delta'],drop):units[i]+=dx
    return units
def make(m,drop):
    c=circuit(m)
    F,v,P=front(c,m,g1=3)
    U=correct(c,m,P)
    Y,rem=mainstage(c,v,U)
    stages=report(c)
    rev=K.Circ.mirror_blocks(c.ops,c.blocks)
    n=len(c.ops)
    endpoint(c,v,Y,F,angles(m,drop))
    stages.append(dict(stage='END',in_use=c.live,peak=c.stage_peaks['END'],forward=c.toffolis_exp(c.ops[n:]),undo=0))
    c.ops.extend(rev)
    assert c.peak==29+m and c.next==c.peak
    assert sum(x['forward']+x['undo'] for x in stages)==c.toffolis_exp()
    return c,stages
def simplify(ops):
    """Cancel commuting Clifford and Toffoli pairs, with conditions and measurements as fences."""
    out=[]
    for o in ops:
        g,*args=o.split()
        if 'if' in args or g not in ('X','CX','CCX','CSWAP'):
            out.append((o,None,None));continue
        reads=set(args[:-1]) if g!='CSWAP' else set(args)
        writes=set(args[-1:]) if g!='CSWAP' else set(args[1:])
        for i in range(len(out)-1,-1,-1):
            prev,r,w=out[i]
            if prev==o:
                del out[i]
                break
            if r is None or reads&w or writes&r:out.append((o,reads,writes));break
        else:out.append((o,reads,writes))
    return [s for s,_,_ in out]
def compile_binary(p):
    official=Path(os.environ.get('VQCC_OFFICIAL',ROOT.parents[1]/'data/official'))
    sys.path.insert(0,str(official/'kickmix'))
    import kickmix as km
    assert sha(km.__file__)==ENGINE_SHA
    x=km.Circuit.from_file(str(p),format='kmx')
    dest=p.with_suffix('.kmb')
    x.to_file(str(dest),format='kmb')
    assert km.Circuit.from_file(str(dest),format='kmb')==x
    return dict(kmb_sha256=sha(dest),ops=len(x),Q=x.num_qubits)
def generate(m,folder,drop=0,text_only=False):
    work=(ROOT/folder/f'm{m}').resolve()
    assert work.is_relative_to(ROOT)
    work.mkdir(parents=True,exist_ok=True)
    c,stages=make(m,drop)
    lines=K.kmx_text(c,list(range(22))).splitlines()
    raw=work/'parent.kmx'
    raw.write_text('\n'.join(lines)+'\n',encoding='ascii',newline='\n')
    opt=lines
    while True:
        after=simplify(opt)
        if len(opt)==len(after):break
        opt=after
    p=work/'invsqrt.kmx'
    p.write_text('\n'.join(opt)+'\n',encoding='ascii',newline='\n')
    charged=lambda v:sum(s.startswith(('CCX ','CSWAP ','CCZ ')) for s in v)
    summary=dict(m=m,Q=c.peak,width_cap=c.cap,rotations=33-drop,raw_ops=len(lines)-23,ops=len(opt)-23,
                 kmx_sha256=sha(p),parent_sha256=sha(raw),stages=stages,
                 carry_use=dict(Counter(row[-1] for row in c.logs)),mean_toffoli_estimate=c.toffolis_exp()-(charged(lines)-charged(opt)),
                 charged_pairs_removed=(charged(lines)-charged(opt))//2)
    if not text_only:summary.update(compile_binary(p))
    (work/'build.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)
    return p
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--m',type=int,choices=(5,6),nargs='+',default=[6,5])
    ap.add_argument('--folder',default='output')
    ap.add_argument('--drop',type=int,default=0)
    ap.add_argument('--text-only',action='store_true')
    args=ap.parse_args()
    for m in args.m:generate(m,args.folder,args.drop,args.text_only)
