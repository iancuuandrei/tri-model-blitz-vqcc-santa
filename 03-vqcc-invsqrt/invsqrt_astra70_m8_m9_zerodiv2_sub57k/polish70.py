# SPDX-License-Identifier: Apache-2.0
"""Finish the #70 tuned circuits with a width-aware #56 affine pass.
Only full-domain certified identities are retained."""
from circuit70 import *
from affine70 import find,rewrite,certify
from ledger import Tagged,expanded
from collections import Counter
import os,gc
os.environ.setdefault('QHDL_SCRIPTS',str(BASE.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts'))
def polish(name,i,out):
    s,f=read(name,i)
    c,data=make(s,f,tuned=True)
    simulate(c,data)
    path=BASE/out;path.mkdir(exist_ok=True)
    forward=[];tags=['header']*23
    for (a,key,_),(b,_,_) in zip(c.tags,c.tags[1:]+[(len(c.ops)-len(c.rev(c.ops[:c.tags[-1][0]])),None,None)]):
        forward.append((key,c.ops[a:b]))
    for key,ops in forward:tags.extend([(key,0)]*expanded(c,ops))
    for key,ops in reversed(forward[:-1]):tags.extend([(key,1)]*expanded(c,c.rev(ops)))
    text=K.kmx_text(c,list(range(22)))
    raw=text.splitlines()
    assert len(tags)==len(raw)
    hits=find(raw,c.cap)
    print(out,'hits',len(hits),flush=True)
    pre=path/'test.kmx'
    pre.write_bytes(text.encode('ascii'))
    try:
        # Stock qhdl BitSim on disjoint exhaustive witness partitions.
        for start in range(1,N+1,550000):
            rows=np.arange(start,min(start+550000,N+1),dtype=np.int64)
            hits=certify(pre,hits,c.cap,rows)
            gc.collect();check()
    finally:pre.unlink(missing_ok=True)
    print(out,'proved',len(hits),check(),flush=True)
    clean='\n'.join(rewrite(raw,hits,c.cap))+'\n'
    removed=Counter(tags[j] for j in hits)
    new=[]
    for st,l,p,a,b in data['stages']:
        new.append([st,l,p,a-removed[st,0],b-removed[st,1]])
    raw=clean.encode('ascii');kmb=encode(clean)
    (path/'invsqrt.kmx').write_bytes(raw)
    (path/'invsqrt.kmb').write_bytes(kmb)
    fixed=sum(op[0]=='ZP' and not op[2]%(1<<61) and (op[2]>>61)&1 for op in c.ops)
    data['products']-=len(hits)
    assert sum(a+b for st,l,p,a,b in new)==data['products']
    data.update(operations=len(clean.splitlines())-23,kmx_sha256=hashlib.sha256(raw).hexdigest(),
                raw_stages=data['stages'],stages=new,affine_removals=[(k,i,n) for (k,i),n in removed.items()],
                affine_proof=dict(domain=N,hits=hits,pre_sha256=hashlib.sha256(text.encode()).hexdigest()),
                kmb_sha256=hashlib.sha256(kmb).hexdigest(),kmb_bytes=len(kmb),direct_T=fixed,rotations=f['rotations'],
                analytical=data['peak']*(data['products']+fixed/4+f['charge']),peak_build_rss=check())
    (path/'build.json').write_text(json.dumps(data,indent=2)+'\n')
    print(out,data['kmb_sha256'],data['operations'],data['analytical'],data['stages'],flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        name,i,out=job.split('/')
        polish(name,int(i),out)
