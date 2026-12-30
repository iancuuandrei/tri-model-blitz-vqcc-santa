# SPDX-License-Identifier: Apache-2.0
# Schedule validation excerpt from #148.
from run161 import *
from factor161 import kmb77,h,factor
def bits(m):
    while m:
        yield (m&-m).bit_length()-1
        m&=m-1
def linear(m,t):
    assert not m>>t&1
    return [('X',t) if i==128 else ('CX',i,t) for i in bits(m)]
def compile_plan(path):
    for line in path.read_text().splitlines():
        tag,*args=json.loads(line)
        if tag=='product':
            a,b,t=args[:3]
            u,v,w=[int(x,16) for x in args[3:]]
            assert (u>>a)&1 and (v>>b)&1 and (w>>t)&1
            assert not (v>>a)&1 and not (u|v)&w
            pre=[('CX',t,i) for i in bits(w^(1<<t))]
            pre+=linear(u^(1<<a),a)+linear(v^(1<<b),b)
            yield from pre
            yield ('CCX',a,b,t)
            yield from reversed(pre)
        elif tag=='add':
            x,w=args
            for t in bits(int(w,16)):yield from linear(1<<x,t)
        else:
            assert tag=='erase'
            q,b,poly=args
            yield ('HMR',q,b)
            for term in poly:yield (('NEG','Z','CZ')[len(term)],*term,b)

for p in Path("build").glob("*/*.kmb"):
    raw=p.read_bytes()
    k=int(p.stem.split("_")[-1])
    ops=kmb77.decode_kmb(raw)[2]
    plan=Path("work")/f"test{k}.jsonl"
    with plan.open("w",newline="\n") as fp:
        for line in factor(ops): print(json.dumps(line,separators=(",",":")),file=fp)
    assert kmb77.encode_kmb(list(compile_plan(plan)))==raw
    print(k,"OK",limit.check())
