"""Replay a dependency projection after the rebinding log, in fixed-size chunks."""
from liveness import *
from lower import unpackgate
import algebra,certify,flow,liveness,common
from bisect import bisect_left,bisect_right
from itertools import accumulate
D=OUT/'release'
D.mkdir(exist_ok=True)
with gzip.open(OUT/'edits.json.gz','rt') as f: changes={int(k):v for k,v in json.load(f).items()}
with archive(EVID) as e:
    archive_rows=json.loads(e.read('release/dqi.resources.json'))['stages']
    raw_rows=json.loads(e.read('release/stack/full.resources.json'))['stages']
locations=sorted(changes)
deltas=[len(changes[a][1])-changes[a][0]+a for a in locations]
shifts=list(accumulate(deltas,initial=0))
def remap(t):
    old=bisect_left(locations,t)
    if old and changes[locations[old-1]][0]>t:return None
    return t+shifts[old]
def release_stages():
    cur=0
    for (st,l,r,t,u,bits0),row in zip(stages(),archive_rows,strict=True):
        assert row['stage']==st
        yield st,remap(l),remap(r),cur,cur+row['static_T'],bits0
        cur+=row['static_T']
    assert cur==327469
def released():
    it=iter(locations);pos=next(it);t=skip=0
    for buf in chunks():
        b0=t+len(buf)
        if b0<=pos and skip<=t:yield buf
        else:
            out=vector('I')
            k=max(t,skip)
            while pos<b0:
                assert k<=pos
                out.extend(buf[k-t:pos-t])
                skip,rep,_=changes[pos]
                out.extend(rep);k=skip;pos=next(it,1<<60)
            if k<b0:out.extend(buf[k-t:])
            if out:yield out
        t=b0
def overlay():
    # Physical accesses after lowering, per unchanged call and per replacement
    # macro. Distinguish event touches from allocation activity of the emitter.
    clocks=defaultdict(list)
    subsumed=[];parents={}
    for i,j,file,fn,line,l,r,tl,tr,en,st in getcalls():
        a,b0=remap(l),remap(r)
        if a is None or b0 is None:
            subsumed.append(i);continue
        if a==b0:subsumed.append(i);continue
        parents[i]=[st,a,b0]
        clocks[a].append(i);clocks[b0].append(-i)
    for k,entry in enumerate(json.loads((OUT/'rebindings.json').read_text())['jets']):
        l=entry['begin'];r=entry['end'];n=1000000+k
        a,b0=remap(l),remap(r);st='converter' if k else 'terminal'
        parents[n]=[st,a,b0]
        clocks[a].append(n);clocks[b0].append(-n)
    for k,(st,l,r,_,_,_) in enumerate(release_stages()):
        n=2000000+k
        parents[n]=[st,l,r]
        clocks[l].append(n);clocks[r].append(-n)
    entry={st:b0 for st,*_,b0 in stages()}
    order=iter(sorted(clocks));p=next(order)
    start={};used=0;T=0;t=0
    f=gzip.open(D/'calls.tsv.gz','wt',encoding='ascii',compresslevel=3)
    f.write('id\tstage\tlo\thi\tcharged_static\ttouched_hex\tunused_S_ranges\tunused_stage_state_ranges\n')
    def edge(p):
        nonlocal used
        for n in start:start[n][0]|=used
        used=0
        for i in sorted(clocks[p]):
            if i<0:
                w,prior=start.pop(-i)
                st,l,r=parents[-i]
                avail=entry[st]&~w
                if -i>=2000000:
                    assert T-prior==archive_rows[-i-2000000]['static_T']
                    print(st,T-prior,ranges(avail&S),ranges(avail&~S))
                f.write(f'{-i}\t{st}\t{l}\t{r}\t{T-prior}\t{w:x}\t{ranges(avail&S)}\t{ranges(avail&~S)}\n')
            else:start[i]=[0,T]
        return next(order,None)
    for buf in released():
        for v in buf:
            if t==p:p=edge(p)
            op=v>>20
            if op<3072:used|=bit[op&1023]|bit[(v>>10)&1023]|bit[v&1023];T+=1
            elif op in (CX,CZ,SWAP,MCX,MSWAP):used|=bit[(v>>10)&1023]|bit[v&1023]
            elif op in (HMR,RESET,MX,X,Z):used|=bit[v&1023]
            t+=1
        check()
    assert p==t and edge(p)==None and not start and T==327469
    f.close()
    dump('release/skipped_calls.json',dict(inside_replaced_macros_or_deleted=subsumed,interval_count=len(parents),
                                          projected_events=t,static_T=T))
def replay():
    # Reuse the same affine machinery with a distinct output directory.
    timeline=list(release_stages())
    span=lambda:iter(timeline)
    for mod in (algebra,certify,flow):
        mod.OUT=D;mod.stages=span;mod.chunks=released
    flow.readreplay=lambda:dict(projected_clock=timeline[-1][2])
    old=common.OUT
    common.OUT=D
    try:
        algebra.compute(True)
        certify.accept(next(l for st,l,*_ in timeline if st=='terminal_return'))
        phase=flow.backwards()
        dump('flow.json',dict(phase=phase,affine=flow.move()))
    finally:common.OUT=old
if __name__=='__main__':
    if len(sys.argv)==1 or 'masks' in sys.argv:overlay()
    if len(sys.argv)==1 or 'screen' in sys.argv:replay()
