# SPDX-License-Identifier: Apache-2.0
"""Gate-level, bit-sliced reachable-state replay. No salt or file-format simulator."""
from common import *
from synth import packed
import gzip

def state(q):
    addr=np.arange(len(q))
    return ([packed((addr>>i)&1) for i in range(11)] +
        [packed((v>>j)&1) for v in q.T for j in range(7)]+[0]*(117-7*q.shape[1]))

def replay(ops,x,y,mask,pub):
    w=x.copy();phase=[]
    for op in ops:
        name=op[0];a=op[1]
        if name=='CX':w[op[2]]^=w[a]
        elif name=='CCX':w[op[3]]^=w[a]&w[op[2]]
        elif name=='X':w[a]^=mask
        elif name=='HMR':
            if a<pub or op[2]!=len(phase):return False
            phase.append(w[a]);w[a]=0
        elif name=='CZ':phase[op[3]]^=w[a]&w[op[2]]
        elif name=='Z':phase[op[2]]^=w[a]
        elif name=='NEG':phase[a]^=mask
        else:raise ValueError(name)
    return w==y and not any(phase)
def verify_trace(ops,prev,post):
    n,j=prev.shape;pub=11+7*j;mask=(1<<n)-1
    x,y=state(prev),state(post)
    nq=pub
    for op in ops:
        wires=op[1:-1] if op[0] in ('NEG','HMR','Z','CZ') else op[1:]
        if not wires:continue
        assert min(wires)>=0 and max(wires)<128 and len(set(wires))==len(wires)
        nq=max(nq,max(wires)+1)
    assert replay(ops,x,y,mask,pub) and replay(ops,y,x,mask,pub)
    # Independent negative controls and actual gate deletions. The first low product and
    # its phase repair have nonempty support even on short final banks.
    errors=0
    for op,left,right in [(('X',11),x,y),(('X',0),y,x),(('X',nq-1),x,y),(('Z',0,0),y,x)]:
        assert not replay(ops+[op],left,right,mask,pub)
        errors+=1
    for name,left,right in [('CCX',x,y),('CZ',y,x)]:
        k=next(i for i,v in enumerate(ops) if v[0]==name and v[1]<11 and v[2]<11)
        assert not replay(ops[:k]+ops[k+1:],left,right,mask,pub)
        errors+=1
    return dict(nq=nq,ccx=sum(g[0]=='CCX' for g in ops),hmr=sum(g[0]=='HMR' for g in ops),
        gates=len(ops),checked=2*n,mutations=errors,killed=errors)
def record(tag,ops,prev,post,info):
    v=verify_trace(ops,prev,post)
    assert 'ccx' not in info or info['ccx']==v['ccx']
    assert v['ccx']==info['low']+info['high']+info['writes']
    desc=dict(info,**v)
    obj=dict(ops=ops,prev=prev.tolist(),post=post.tolist(),stats=desc)
    raw=json.dumps(obj,default=lambda t:t.item(),separators=(',',':')).encode()
    file='proof/'+tag+'.json.gz'
    Path(file).write_bytes(gzip.compress(raw,compresslevel=2,mtime=0))
    return dict(desc,trace=file,trace_sha256=sha(file),peak=rss())
def recheck(p):
    z=json.loads(gzip.decompress(Path(p).read_bytes()))
    r=verify_trace(z['ops'],np.array(z['prev'],'u1'),np.array(z['post'],'u1'))
    assert all(r[k]==z['stats'][k] for k in r)
    return r
