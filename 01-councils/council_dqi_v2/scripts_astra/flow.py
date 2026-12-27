"""Whole-projection reverse phase sweep, linear re-timing and free-host cuts."""
from certify import *
import struct
def backwards():
    # Keep only 1/2 million dependency words resident. Chunks are re-read in reverse.
    import tempfile
    r=readreplay();pos=r['projected_clock'];depth=0
    cuts={h:st for st,l,h,t,u,a in stages()}
    rng=Random(8919)
    token=rng.getrandbits
    # A nonzero projected witness proves the target reaches a barrier.
    # A zero would require a separate exact proof before a rewrite.
    w=[token(80) for _ in range(889)]
    candidates=[]
    counts=Counter()
    ng=0
    with tempfile.TemporaryFile(dir=BASE) as f:
        marks=[]
        for chunk in chunks():
            marks.append((f.tell(),len(chunk)));chunk.tofile(f)
        for start,count in reversed(marks):
            f.seek(start)
            buf=vector('I');buf.fromfile(f,count)
            for v in reversed(buf):
                if pos in cuts:st=cuts[pos]
                pos-=1
                op=v>>20;y=(v>>10)&1023;z=v&1023
                if op in (ALLOC,FREE,X,Z,MX):continue
                if op==BEGIN:depth-=1;continue
                if op==END:depth+=1;continue
                if op==CX and not depth:w[y]^=w[z];continue
                if op==SWAP and not depth:w[y],w[z]=w[z],w[y];continue
                if op in (HMR,RESET) and not depth:w[z]=0;continue
                if op<1024:
                    counts[st]+=1
                    if not w[z]:candidates.append((pos,st,depth,op,y,z))
                    w[y]^=token(80);w[op]^=token(80)
                elif op<3072:
                    w[y]^=token(80);w[op&1023]^=token(80);w[z]^=token(80)
                elif op in (CX,MCX):
                    if w[z]:w[y]^=token(80)
                elif op in (CZ,MSWAP,SWAP):
                    w[y]^=token(80);w[z]^=token(80)
                elif op in (HMR,RESET):w[z]^=token(80)
                else:raise ValueError(v)
            check()
    assert depth==0 and pos==0
    print('reverse phase',counts,len(candidates),Counter(z[1] for z in candidates))
    return dict(raw=counts,candidates=candidates)
def transport(it,source,x,y,z):
    # One unit vector through the affine region, allowing arbitrary free CNOTs/swap.
    # Stop at an unconditional reset or any dependency on nonlinear/phase controls.
    w=bit[source]
    for v in it:
        op=v>>20;b0=(v>>10)&1023;c=v&1023
        if op==CX:
            if w&bit[b0]:w^=bit[c]
        elif op==SWAP:
            if bool(w&bit[b0])!=bool(w&bit[c]):w^=bit[b0]|bit[c]
        elif op in (ALLOC,FREE,X,MX):continue
        elif op<1024:
            if w&(bit[op]|bit[b0]):return False
        elif op<3072:
            if w&(bit[op&1023]|bit[b0]|bit[c]):return False
        elif op in (BEGIN,END):return False
        elif op in (MCX,CZ,MSWAP):
            if w&(bit[b0]|bit[c]):return False
        elif w&bit[c]:return False
    if w&(bit[x]|bit[y]):return False
    return 'delete2' if w==bit[z] else 'merge'
def move():
    rows=list(csv.DictReader((OUT/'certified.csv').open()))
    seq=sorted(rows,key=lambda a:int(a['begin']))
    buf=Buffer()
    status=Counter()
    for row in seq:
        x,y,z,a,b0,c=(int(row[k]) for k in ('x1','y1','z1','x2','y2','z2'))
        i,j=int(row['begin']),int(row['end'])
        if row['guardfree']=='0':continue
        v=buf.span(i+1,j)
        f=transport(v,z,a,b0,c)
        r=transport(reversed(v),c,x,y,z)
        if f or r:status[(row['stage'],f,r)]+=1
    print('affine merges',status)
    return [(*k,v) for k,v in status.items()]
def capacity():
    rows=list(csv.DictReader((OUT/'certified.csv').open()))
    anchors={int(r[k]) for k in ('begin','end') for r in rows}
    answers={}
    live=S;depth=t=0
    last=[-1]*50;recent=0
    # Last clock with at most k free wires. Ignore t outside non-Clifford region.
    for a in chunks():
        for v in a:
            op=v>>20;y=(v>>10)&1023;z=v&1023
            if op<3072:live|=bit[op&1023]|bit[y]|bit[z]
            elif op in (CX,CZ,MCX,SWAP,MSWAP):live|=bit[y]|bit[z]
            elif op in (HMR,RESET,MX,X,Z):live|=bit[z]
            elif op==BEGIN:depth+=1
            elif op==END:depth-=1
            elif op==FREE:live&=~bit[z]
            cap=889-live.bit_count()
            assert 0<=cap<=49
            last[cap]=t
            if t in anchors:answers[t]=tuple(last)
            if op==HMR and not depth:live&=~bit[z]
            t+=1
        check()
    counts=Counter()
    intervals=defaultdict(list)
    for row in rows:
        l,r=int(row['begin']),int(row['end'])
        n=next(i for i,s in enumerate(answers[r]) if s>=l)
        counts[row['first_stage'],row['stage'],n]+=1
        intervals[row['stage']].append((l,r,n))
    print('min cut',counts)
    cuts={}
    for st,iv in intervals.items():
        cuts[st]=Counter(n for _,_,n in iv)
    # Optimize intervals with arbitrary instantaneous migration. Each segment
    # uses its actual minimum capacity. Endpoints are inclusive.
    starts=defaultdict(list)
    for row in rows:starts[int(row['begin'])].append((int(row['end']),row['stage']))
    opts={}
    for units in (0,1,2,4,6,12,24,48,64,256):
        count=Counter()
        prev=-1;active=[]
        for t in sorted(anchors):
            gap=min((i for i,j in enumerate(answers[t]) if j>prev),default=49)
            while len(active)>gap+units:
                chosen=max(active);active.remove(chosen);count[chosen[1]]-=1
            for e in starts[t]:active.append(e);count[e[1]]+=1
            now=next(i for i,j in enumerate(answers[t]) if j==t)
            while len(active)>now+units:
                chosen=max(active);active.remove(chosen);count[chosen[1]]-=1
            active=[e for e in active if e[0]>t]
            prev=t
        opts[units]=dict(maximum=sum(count.values()),one_assignment=dict(count))
    print('moving cache capacities',opts)
    return dict(minimum_by_endpoint=[(*k,v) for k,v in counts.items()],ceilings=opts)
if __name__=='__main__':
    data=dict(phase=backwards(),affine=move(),capacity=capacity())
    dump('flow.json',data)
