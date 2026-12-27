# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Retain repeated products on scratch across the two extraction traversals.
Fingerprints only propose. Exact interval checks authorize each rewrite.
"""
from pathlib import Path
import json,sys,subprocess
from collections import Counter
import post as p
from post import ROOT,K,ED,RT
def certify(k,j,i,ctrl,wire,last):
    # A reset must be the last actual access, to a completely untouched wire.
    # No assumptions on input words, including original scratch values.
    if last<0 or int(k.op_types[last]) not in (80,18):return False
    if p.np.count_nonzero(k.op_types[:last]==129)!=p.np.count_nonzero(k.op_types[:last]==1):return False
    if sum((int(x)==129)-(int(x)==1) for x in k.op_types[last:j] if int(x) in (1,129)):return False
    if any(wire in (tuple(w) if isinstance(w,(list,tuple)) else (w,)) for _,_,w in RT.ops_stream(k,last+1,j)):return False
    q=[2<<h for h in range(k.num_qubits)]
    mapping={}
    origin=None
    for op,t,ws in RT.ops_stream(k,j,i+1):
        if ws is None:continue
        regs=(ws,) if t&48==16 else tuple(ws)
        if wire in regs:return False
        if t==49:
            x,y,z=regs
            key=tuple(sorted((q[x],q[y])))
            if op==j:
                assert list(regs)==ctrl[:3]
                origin=key
            if op==i:
                assert list(regs)==ctrl[3:]
                return origin==key
            if key not in mapping:mapping[key]=2<<(k.num_qubits+len(mapping))
            q[z]^=mapping[key]
        elif t==33:q[regs[1]]^=q[regs[0]]
        elif t==17:q[regs[0]]^=1
        elif t==34:
            x,y=regs
            q[x],q[y]=q[y],q[x]
        elif t in (18,80):q[regs[0]]=0
        elif t&127 not in (16,32,48):return False
    return False

def run(folder):
    low=folder/'lowering.json'
    log=json.loads(low.read_text())
    path=ROOT/log['selected']
    assert path.is_relative_to(ROOT/'stack') and p.digest(path)==log['sha256']
    k=K.read(str(path))
    report=ROOT/'receipts'/'cache11'
    report.mkdir(exist_ok=True)
    with (report/'proposals.txt').open('wb') as out,(report/'counts.txt').open('wb') as err:
        subprocess.run([str(ROOT/'tmp/cache.exe'),str(path)],stdout=out,stderr=err,check=True)
    selected=[]
    end=-1
    stages=Counter()
    for line in (report/'proposals.txt').read_text().splitlines():
        s,*cols=line.split('[')[0].split()
        if s not in ('extract','extract_return'):continue
        j,i,*ctrl=map(int,cols)
        ctrl=ctrl[:6]
        if j<=end:continue
        for wire in json.loads('['+line.split('[')[1]):
            # Track the physical reset without interpreting other gates as release.
            last=-1
            qidx=int(p.np.count_nonzero((k.op_types[:j]&48)==16))
            starts=k.stream('q0')[max(0,qidx-30000):qidx]
            ids=p.np.flatnonzero(starts==wire)
            if not len(ids):continue
            chunk=k.op_types[max(0,j-300000):j]
            match=p.np.flatnonzero((chunk&48)==16)
            r=len(starts)-int(ids[-1])
            if r>len(match):continue
            last=int(match[-r])+j-len(chunk)
            if p.np.any((k.op_types[j:i+1]&127)==1):continue
            if not certify(k,j,i,ctrl,wire,last):continue
            a,b,t,u,v,w=ctrl
            bit=int(k.num_bits)+len(selected)
            selected.append(dict(stage=s,previous_reset=last,first=j,last=i,cache=wire,mask=bit,
             controls=ctrl,edits=[f'replace {j} => CX q{t} q{wire}; CCX q{a} q{b} q{t}; CX q{t} q{wire}',
             f'replace {i} => CX q{wire} q{w}; HMR q{wire} b{bit}; CZ q{u} q{v} if b{bit}']))
            end=i
            stages[s]+=1
            break
    p.dump(report/'certified.json',selected)
    if not selected:
        p.dump(report/'certified.json',[])
        log['cached']={}
        p.dump(low,log)
        print('No verified repeated products. Keeping the unchanged lowered candidate.')
        return
    dst=path.with_name('cached.kmb')
    script='\n'.join(e for s in selected for e in s['edits'])+'\n'
    ED.edit_file(path,script,dst)
    p.ledger(dst,folder)
    prev=json.loads(path.with_suffix('.resources.json').read_text())
    after=json.loads(dst.with_suffix('.resources.json').read_text())
    assert after['static_T']==prev['static_T']-len(selected) and after['Q']==889
    log.update(pre_cache=log['selected'],pre_cache_sha=log['sha256'],cached=dict(stages),
               selected=dst.relative_to(ROOT).as_posix(),sha256=after['sha256'])
    print('Exact verified intervals',dict(stages),after['sha256'])
    p.dump(low,log)
if __name__=='__main__':run(ROOT/'stack')
