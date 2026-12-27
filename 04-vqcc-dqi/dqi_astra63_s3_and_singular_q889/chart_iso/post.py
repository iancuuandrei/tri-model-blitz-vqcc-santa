# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Stream the m4 optimizers into qhdl's v2 writer, retaining exact operation IDs.
Only quantum ops and control-block boundaries are needed for the m4 planning
views.  No view is used as a circuit.  Every edit applies to the full input.
"""
from pathlib import Path
import argparse, csv, gc, hashlib, json, os, sys, time
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('QHDL_OFFICIAL_ROOT',os.environ.get('OFFICIAL',str(ROOT/'external/official')))
os.environ.setdefault('QHDL_WORK',str(ROOT/'qhdl/work'))
os.environ.setdefault('QHDL_OUTPUTS',str(ROOT/'receipts'))
os.environ.setdefault('QHDL_DATASET',str(ROOT/'qhdl/no_public_circuits'))
tools=ROOT/'vendor/scripts'
sys.path.insert(0,str(tools))
import qhdl_kmb as K
import qhdl_edit as ED
import qhdl_retain as RT
import qhdl_measure_out as MO
import qhdl_measure_first as MF
import qhdl_lifetime_allocator as LA
import register_allocator as RA
def dump(file,data):
    Path(file).write_text(json.dumps(data,indent=2,default=lambda x:x.item())+'\n')
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def frames(k):
    t=k.op_types
    return np.flatnonzero(((t&0x30)!=0)|(t==K.PUSH_CONDITION)|(t==K.POP_CONDITION))
def extract_view(k,path):
    """Reuse qhdl's operand decoder. Dummy outcome IDs are never emitted."""
    qq=[' q'+str(i) for i in range(k.num_qubits)]
    pos=frames(k)
    with path.open('w',newline='\n',buffering=2**20) as f:
        for i in sorted(LA.register_qubits(k)):f.write(f'APPEND_TO_REGISTER q{i} r0\n')
        line=0
        start=int(pos[0])
        last=int(pos[-1])+1
        for i,t,qs in RT.ops_stream(k,start,last):
            if t==K.PUSH_CONDITION:f.write('PUSH_CONDITION b0\n')
            elif t==K.POP_CONDITION:f.write('POP_CONDITION\n')
            elif qs is not None:
                op=K.NAMES[t&127]
                if (t&0x30)==0x20:s=qq[qs[0]]+qq[qs[1]]
                elif (t&0x30)==0x10:s=qq[qs]
                else:s=qq[qs[0]]+qq[qs[1]]+qq[qs[2]]
                f.write(op+s+(' b0' if t&64 else '')+(' if b0' if t&128 else '')+'\n')
            else:continue
            line+=1
    assert line==len(pos)
    print('projected',line,'operations',flush=True)
def ledger(path,folder,alloc=False):
    k=K.read(str(path))
    t=k.op_types
    marks=[(int(idx),tag[7:]) for idx,tag in zip(np.flatnonzero(t==K.INFO_TAG),k.info_tags()) if tag.startswith('hybrid/')]
    spans=json.loads((folder/'stages.json').read_text())
    assert [s['stage'] for s in spans]==[m[1] for m in marks]
    assert np.count_nonzero(t[:marks[0][0]]&0x30)==0
    peak=max(s['peak'] for s in spans)
    stat=[]
    depth=K.condition_depth(t)
    for j,(i,name) in enumerate(marks):
        z=marks[j+1][0] if j+1<len(marks) else len(t)
        x=t[i:z]
        ix=np.flatnonzero((x&0x30)==0x30)
        gated=(x[ix]&128!=0)|(depth[ix+i]>0)
        counts=Counter(K.NAMES[int(v)&127] for v in x[ix])
        stat.append(dict(**spans[j],start=i,stop=z,static_T=int(len(ix)),unconditional_T=int(sum(~gated)),
            conditional_T=int(sum(gated)),ops=int(z-i),hmr=int(np.count_nonzero((x&127)==K.HMR)),**counts))
    del depth
    assert sum(r['static_T'] for r in stat)==int(np.count_nonzero((t&0x30)==0x30))
    zp=sum(int(np.count_nonzero((t[i:i+1000000]&127)==K.Z_POW)) for i in range(0,len(t),1000000))
    assert k.num_qubits==peak==889 and max(k.num_qubits,k.num_bits)-1<699050 and not zp
    report=dict(file=path.name,sha256=digest(path),Q=k.num_qubits,emitter_peak=peak,ops=len(t),
                num_bits=k.num_bits,bytes=path.stat().st_size,Z_POW=zp,
                static_T=sum(r['static_T'] for r in stat),stages=stat)
    dst=path.with_suffix('.resources.json')
    dump(dst,report)
    print('ledger',path.name,k.num_qubits,report['static_T'],flush=True)
    if not alloc:return stat
    # qhdl gives the exact peak of this reset-interval model. A scratch wire
    # whose zero state has not been proven is conservatively considered live.
    resets,depth=LA.reset_ops(k)
    ops,qs,segments=K.op_qubits(k)
    del segments,depth
    regs=LA.register_qubits(k)
    # Keep every reference to a wire together, with qhdl doing the actual
    # interval construction and colouring. Avoid a 70M-entry global sort.
    parts=[]
    for lo in range(0,k.num_qubits,64):
        j=np.flatnonzero((qs>=lo)&(qs<lo+64))
        if not len(j):continue
        order=j[np.lexsort((ops[j],qs[j]))]
        iv=LA.build_intervals(k,ops,qs,order,resets)
        parts.append({key:iv[key].copy() for key in ('logical','s','e','is_first','is_last')})
        del iv,j,order
    iv={key:np.concatenate([v[key] for v in parts]) for key in parts[0]}
    del ops,qs,parts,resets
    gc.collect()
    prof=LA.live_profile(iv,len(t),regs,True)
    colors=LA.colour(iv,len(t),regs,True)
    q=int(max(colors))+1
    report['qhdl']=dict(recolour_Q=q,model_peak=int(prof.max()),intervals=len(colors),register_gaps=True)
    for r in stat:r['qhdl_peak']=int(prof[r['start']:r['stop']].max())
    # Independent Google allocator comparison at every stage's maximum cut.
    # This is a lower bound for these lifetimes, not for all possible circuits.
    bound=[RA.RegisterSpan('base',840,0,len(stat),True)]
    for j,r in enumerate(stat):
        if r['peak']>840:bound.append(RA.RegisterSpan(r['stage'],r['peak']-840,j,j+1))
    layout=RA.allocate_registers(bound,'best')
    RA.verify_allocation(layout)
    assert layout.peak_qubits==peak
    report['google_stage_envelope']=dict(peak=layout.peak_qubits,offsets=layout.offsets,naive=layout.naive_total_qubits)
    dump(dst,report)
    print('qhdl recolouring',report['qhdl'],flush=True)
    if q<k.num_qubits:
        del iv,prof,colors
        gc.collect()
        sys.argv=['qhdl_lifetime_allocator',str(path),str(path.with_suffix('.narrow.kmb')),'--register-gaps','--report',str(path.with_suffix('.narrow.json'))]
        LA.main()
    return stat

def rewrite(src,dst,repl,post):
    k=K.read(str(src))
    to=frames(k)
    reg=len(LA.register_qubits(k))
    lines=[]
    for j,body in sorted(repl.items()):
        assert j>=reg
        i=int(to[j-reg])
        assert k.op_types[i]==0x31
        if not body:lines.append(f'delete {i}')
        else:lines.append(f'replace {i} => '+ '; '.join(x.strip() for x in body))
    for j,body in sorted(post.items()):
        assert j>=reg
        i=int(to[j-reg])+1
        lines.append(f'insert {i} => '+ '; '.join(x.strip() for x in body))
    if not lines:return src
    txt='\n'.join(lines)+'\n'
    dst.with_suffix('.qed').write_text(txt)
    del k,to
    res=ED.edit_file(src,txt,dst)
    print('qhdl edits',len(lines),res['new_sha'][:12],flush=True)
    return dst

def optimize(folder,qextra,hops):
    sys.path.insert(0,str(folder/'code'))
    import retain,andmerge,rankmerge
    original=folder/'full.kmb'
    k=K.read(str(original))
    ledger(original,folder)
    out=folder/f'post_{qextra}_{hops}'
    out.mkdir(exist_ok=False)
    view=out/'quantum.view'
    extract_view(k,view)
    reg=retain.read_registers(view)
    assert len(reg)==840
    occ,idle,n=retain.scan(view,reg)
    extra=[f'q{i}' for i in range(k.num_qubits,k.num_qubits+qextra)]
    repl,post,st=retain.plan(occ,idle,k.num_bits,n_lines=n,extra=extra,max_hops=hops)
    print('retention',st,flush=True)
    dump(out/'retention.json',st)
    if qextra==0:
        # Save only the allocator's symbolic input, never a public gate stream.
        import pickle
        compact={j:v for j,v in occ.items() if len(v)>1}
        with (out/'planning.pkl').open('wb') as f:
            pickle.dump((compact,idle,n,k.num_qubits,k.num_bits,int(k.counts['qqq'])),f,protocol=5)
    del occ,idle
    src=rewrite(original,out/'retained.kmb',repl,post)
    v=out/'retained.view'
    retain.rewrite(view,v,repl,post)
    del repl,post
    chosen,cen=andmerge.plan(v)
    print('andmerge',cen,flush=True)
    w=out/'merged.view'
    removed=andmerge.apply(v,chosen,w)
    sizes={j:(3 if (cls,role) in [('t2free',1),('t1free',2)] else 0)
          for p1,p2,cls in chosen for j,role in ((p1,1),(p2,2))}
    amap={}
    if sizes:
        with w.open() as f:
            j=0
            for index in sorted(sizes):
                for _ in range(index-j):next(f)
                amap[index]=[next(f) for _ in range(sizes[index])]
                j=index+1
    src=rewrite(src,out/'merged.kmb',amap,{})
    edits,rankcen=rankmerge.plan(w)
    print('rankmerge',rankcen,flush=True)
    if edits:
        with w.open() as g:
            j=0
            for i in sorted(edits):
                for _ in range(i-j):next(g)
                orig=next(g)
                assert orig.startswith('CCX ') and ' if ' not in orig
                edits[i]=edits[i].replace('\0KEEP\0',orig).splitlines()
                j=i+1
        src=rewrite(src,out/'dqi.kmb',edits,{})
    dump(out/'post.json',dict(input=original.name,output=src.name,retention=st,andmerge=cen,
                               removed=removed,rankmerge=rankcen))
    stat=ledger(src,folder)
    a=sum(x['static_T'] for x in stat)
    assert a==int(k.counts['qqq'])-st['toffolis_saved']-removed-rankcen.get('toffolis_removed',0)
    print('ready',src,flush=True)

def sweep(folder,hops):
    import pickle
    sys.path.insert(0,str(folder/'code'))
    import retain
    out=folder/f'post_0_{hops}'
    with (out/'planning.pkl').open('rb') as f:
        occ,idle,n,q0,bits,raw=pickle.load(f)
    r=json.loads((ROOT/'scoring.json').read_text())['repetition_k0_to_k6'][0]
    best=None
    rows=[]
    for q in range(885,941):
        if q<q0:
            rows.append(dict(Q=q,status='below native allocation',saved='',T='',Q2T='',zero_error_static_price=''))
            continue
        extra=[f'q{i}' for i in range(q0,q)]
        _,_,st=retain.plan(occ,idle,bits,n_lines=n,extra=extra,max_hops=hops)
        t=raw-st['toffolis_saved']
        row=dict(Q=q,status='native retention plan',saved=st['toffolis_saved'],T=t,Q2T=q*q*t,zero_error_static_price=r*q*q*t)
        rows.append(row)
        if best is None or row['Q2T']<best['Q2T']:best=row
        if q%5==0:print('planned',q,st['toffolis_saved'],flush=True)
    with (out/'sweep.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    dump(out/'sweep_minimum.json',dict(scope='Pre-merge retention plans, static T, spare budget charged. Conditional execution and failed shots are excluded.',best=best))
    print('best plan',best,flush=True)

def measure_runs(path,stat):
    # Use qhdl's slicer positions, keeping whole compiler stages separate.
    # No claim about candidates straddling a stage boundary.
    import tempfile
    k=K.read(str(path))
    src=ED.Source(k)
    rows=[]
    batches=[]
    for region in stat:
        if not region['unconditional_T']:continue
        a,z=region['start'],region['stop']
        s=src.at(a)
        t=src.at(z)
        span={}
        for key in ED.U32:
            i='q3' if key.startswith('qqq') else 'q2' if key.startswith('qq') else 'q1' if key=='q0' else key
            span[key]=src.src[key][s[i]:t[i]]
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as td:
            tmp=Path(td)/'block.kmb'
            K.write_kmb(tmp,k.op_types[a:z],span,tags=src.tags[s['tag']:t['tag']],num_qubits=k.num_qubits,num_bits=k.num_bits)
            scan=MF.scan(str(tmp),width=False)
            for entry in scan.pop('rows'):
                if entry['ccx']:
                    entry['first_write']+=a
                    entry['hmr']+=a
                    rows.append(entry)
            scan.pop('circuit')
            scan['region']=region['stage']
            batches.append(scan)
            print('measure-first',region['stage'],scan['toffoli_saving_static'],flush=True)
    return dict(scope='within stages',stages=batches,ccx_sites=len(rows),toffoli_saving_static=sum(s['ccx'] for s in rows)),rows

def screen(path,folder,resume=False):
    if resume:
        prev=json.loads(path.with_suffix('.resources.json').read_text())
        assert prev['sha256']==digest(path)
        stat=prev['stages']
        scan=json.loads(path.with_suffix('.measure_first.json').read_text())
        assert not scan['ccx_sites']
        rows=[]
    else:
        stat=ledger(path,folder,True)
        gc.collect()
        scan,rows=measure_runs(path,stat)
        dump(path.with_suffix('.measure_first.json'),scan)
    print('measure-first',scan['toffoli_saving_static'],flush=True)
    if scan['ccx_sites']:
        result=MF.apply_rewrite(str(path),str(path.with_suffix('.mf.kmb')),rows)
        dump(path.with_suffix('.measure_first_rewrite.json'),result)
    del rows
    k=K.read(str(path))
    regions=json.loads(path.with_suffix('.sites.json').read_text()) if resume else []
    assert not any(row['measure_out'] for row in regions)
    chosen=[]
    for r in stat:
        if not r['unconditional_T']:continue
        lo,hi=r['start'],r['stop']
        if any(old['region']==r['stage'] and old['ops']==[lo,hi] for old in regions):continue
        hits=RT.analyse(k,lo,hi)['sites']
        info=RT.summarise(hits,lo,hi,r['stage'])
        selected,skip=MO.select(k,hits)
        info.update(measure_out=len(selected),skipped=dict(skip))
        regions.append(info)
        chosen.extend(selected)
        dump(path.with_suffix('.sites.json'),regions)
        print(info,flush=True)
    lines,bits=MO.edit_lines(chosen,k.num_bits)
    if bits:
        script='\n'.join(lines)+'\n'
        path.with_suffix('.mo.qed').write_text(script)
        ED.edit_file(path,script,path.with_suffix('.mo.kmb'))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--screen',type=Path)
    ap.add_argument('--resume-screen',action='store_true')
    ap.add_argument('--sweep',action='store_true')
    ap.add_argument('--ledger',type=Path)
    ap.add_argument('--hops',type=int,default=8)
    ap.add_argument('--extra',type=int,default=0)
    a=ap.parse_args()
    if a.sweep:sweep(a.folder,a.hops)
    elif a.screen:screen(a.screen,a.folder,a.resume_screen)
    elif a.ledger:ledger(a.ledger,a.folder,True)
    else:optimize(a.folder,a.extra,a.hops)
