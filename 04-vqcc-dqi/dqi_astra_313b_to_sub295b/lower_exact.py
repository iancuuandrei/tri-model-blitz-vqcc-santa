# SPDX-License-Identifier: Apache-2.0
"""Exact bounded symbolic scan + the original m4 interval scheduler. Operates only on this build."""
import sys,os,ctypes,collections,json,csv,hashlib,time,gc,shutil
from pathlib import Path
import numpy as np
import post as p
ROOT=p.ROOT
F=ROOT/'fusion'
D=F/'local'
sys.path.insert(0,str(F/'code'))
import retain
def scan(k,name,bound):
    path=D/(name+'.facts')
    module=ctypes.CDLL(str(ROOT/('scan.dll' if os.name=='nt' else 'scan.so')))
    runner=module.analyse
    ptr=ctypes.c_void_p
    runner.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]+[ptr]*8+[ctypes.c_int]
    runner.restype=ctypes.c_int
    regs=np.zeros(k.num_qubits,dtype=np.int32)
    regs[list(p.LA.register_qubits(k))]=1
    assert regs.sum()==840
    views=[k.op_types]+[k.stream(q) for q in p.K.STREAMS[:6]]+[regs]
    epochs=runner(os.fsencode(path),len(k.op_types),k.num_qubits,*[x.ctypes.data for x in views],bound)
    assert epochs>0,epochs
    occ=collections.defaultdict(list)
    idle=collections.defaultdict(list)
    merge=[]
    qs=['q'+str(i) for i in range(k.num_qubits)]
    with path.open() as f:
        for line in f:
            if line[0]=='p':
                ix,op,l,r,t=map(int,line.split()[1:])
                occ[ix].append((op,qs[l],qs[r],qs[t]))
            elif line[0]=='w':
                q,lo,hi,hop=map(int,line.split()[1:])
                idle[qs[q]].append((lo,hi,hop))
            else:merge.append(tuple(map(int,line.split()[1:])))
    print('scan',name,epochs,'epochs,',len(occ),'groups,',sum(map(len,idle.values())),'intervals,',len(merge),'merges')
    return occ,idle,merge

def schedule(k,occ,idle,width):
    extra=['q'+str(i) for i in range(k.num_qubits,width)]
    edits,post,info=retain.plan(occ,idle,k.num_bits,n_lines=len(k.op_types),extra=extra,max_hops=8)
    return edits,post,info

def rewrite(path,k,name,edits,post):
    lines=[]
    for i,body in sorted(edits.items()):
        assert k.op_types[i]==0x31
        if not body:lines.append(f'delete {i}')
        else:lines.append(f'replace {i} => '+ '; '.join(x.strip() for x in body))
    for j,body in sorted(post.items()):
        lines.append(f'insert {j+1} => '+ '; '.join(x.strip() for x in body))
    if not lines:return path
    txt='\n'.join(lines)+'\n'
    (D/(name+'.qed')).write_text(txt)
    dst=D/(name+'.kmb')
    p.ED.edit_file(path,txt,dst)
    return dst

def merge_plan(k,occ,merge):
    ops={i:[a,b,t]for values in occ.values() for i,a,b,t in values}
    repl={};cnt=0
    for i,j,t,u,choice in merge:
        if i in repl or j in repl:continue
        if t==u:
            repl[i]=repl[j]=[];cnt+=2
        else:
            keep,drop=(i,j) if choice==1 else (j,i)
            cx=f'CX q{t} q{u}'
            repl[keep]=[cx,'CCX '+' '.join(ops[keep][0:2])+f' q{t}',cx]
            repl[drop]=[];cnt+=1
    return repl,cnt

def main():
    D.mkdir(exist_ok=True)
    stats=json.loads((F/'wires.json').read_text())
    assert stats['num_qubits']==889
    src=F/'full.kmb'
    assert (F/'fusion_counts.json').is_file()
    k=p.K.read(str(src))
    assert k.counts['qqq']==stats['static_toffoli_like']
    initial=k.counts['qqq']
    info=dict(raw_hash=p.digest(src),static=initial)
    occ,idle,merges=scan(k,'raw',2800)
    edits,post,decision=schedule(k,occ,idle,889)
    print('retention',decision,flush=True)
    info['retention']=decision
    path=rewrite(src,k,'retained',edits,post)
    del k;gc.collect()
    k=p.K.read(str(path))
    occ2,idle2,m=scan(k,'retained',3100)
    edits,drop=merge_plan(k,occ2,m)
    print('merges',drop,flush=True)
    path=rewrite(path,k,'merged',edits,{})
    info['merged']=drop
    del k;gc.collect()
    k=p.K.read(str(path))
    # One more exact scan with different epoch boundaries to expose straddling pairs.
    hits,slots,m=scan(k,'merged',3300)
    edits,post,last=schedule(k,hits,slots,889)
    print('additional retention',last,flush=True)
    path=rewrite(path,k,'packed',edits,post)
    info['additional']=last
    del k;gc.collect()
    k=p.K.read(str(path))
    assert k.counts['qqq']==initial-decision['toffolis_saved']-drop-last['toffolis_saved']
    assert k.num_qubits==889
    dst=D/'pre_measure.kmb'
    if dst.exists():
        assert p.digest(dst)==p.digest(path)
    else:shutil.copyfile(path,dst)
    p.ledger(dst,F)
    info.update(final=p.digest(dst),T=k.counts['qqq'],Q=k.num_qubits,source=path.relative_to(ROOT).as_posix())
    p.dump(D/'result.json',info)
    print('Packed',info,flush=True)
    # Price extra retention on top of the selected member, conditioning on a
    # fixed sampler workload. All retained gates are unconditional.
    fresh,available,m=scan(k,'final',2800)
    budgets=[]
    for width in range(889,906):
        _,_,cost=schedule(k,fresh,available,width)
        budgets.append(dict(Q=width,**cost))
    p.dump(D/'widths.json',budgets)
    print('widths',[r['toffolis_saved'] for r in budgets],flush=True)

if __name__=='__main__':main()
