"""Exact source call liveness. This file never opens a circuit."""
from wiremodel import *
from collections import defaultdict, Counter
import csv,gzip
def chunks():
    z=zlib.decompressobj()
    tail=b''
    with (OUT/'quantum.dep.z').open('rb') as f:
        while data:=f.read(131072):
            buf=tail+z.decompress(data)
            n=len(buf)&~3
            a=vector('I');a.frombytes(buf[:n])
            yield a
            tail=buf[n:]
    assert z.eof and not tail
def ranges(w):
    out=[]
    while w:
        i=(w&-w).bit_length()-1
        t=w>>i
        n=(t^(t+1)).bit_length()-1
        out.append(str(i) if n==1 else f'{i}-{i+n-1}')
        w^=((1<<n)-1)<<i
    return ','.join(out) or '-'
def asmask(ls):return sum(1<<int(i) for i in ls)
Q=889
allq=(1<<Q)-1
S=(1<<840)-1
bit=[1<<i for i in range(1024)]
def readreplay():return json.loads((OUT/'replay.json').read_text())
def stages():
    r=readreplay()
    for a,b0 in zip(r['scopes'],r['scopes'][1:]+[dict(clock=r['projected_clock'],T=r['raw_T'])]):
        yield a['stage'],a['clock'],b0['clock'],a['T'],b0['T'],asmask(a['allocated'])
def getcalls():
    with (OUT/'calls.tsv').open(encoding='utf8') as f:
        for i,j,file,fn,line,l,r,tl,tr,entry,stage in csv.reader(list_header(f),delimiter='\t'):
            yield int(i),int(j),file,fn,int(line),int(l),int(r),int(tl),int(tr),int(entry),stage
def list_header(f):next(f);return f
def scan():
    t0=0
    active={}
    start=defaultdict(list);stop=defaultdict(list)
    for i,_,_,_,_,l,r,_,_,_,_ in getcalls():
        start[l].append(i);stop[r].append(i)
    labels={}
    base={}
    for ix,(st,l,r,t,u,live) in enumerate(stages(),1):
        labels[l]=(-ix,st,live,t)
        start[l].append(-ix);stop[r].append(-ix)
        base[st]=live
    delim=iter(sorted(set(start)|set(stop)));cut=next(delim)
    f=gzip.open(OUT/'masks.tsv.gz','wt',encoding='ascii',newline='',compresslevel=3)
    f.write('id\tstage\ttouched_hex\tallocated_or_freed_hex\tidle_S_ranges\tidle_entry_state_ranges\tidle_extra_live_ranges\tvalid_free_entire_ranges\tpeak_allocated\tpeak_interval\tfirst_889_clock\n')
    live=used=life=depth=ts=pos=0
    stage='registers'
    info={}
    peaks={}
    duty=Counter()
    charges=Counter()
    releases=Counter()
    reset=0
    def boundary():
        nonlocal stage,used,life,cut,maxq,maxi,first
        for data in active.values():
            data[1]|=used
            data[2]|=life
            data[3]=max(maxq,data[3]);data[4]=max(maxi,data[4])
            if not data[5]:data[5]=first
        for i in stop.get(pos,()):
            a,tch,alloc,pq,pi,fst,st=active.pop(i)
            idle=a&~(tch|alloc)
            st0=base[st]&~S
            free=allq&~(a|tch|alloc)
            if i<0:
                peaks[st]=dict(peak_allocated=pq,peak_interval=pi,idleS=(idle&S).bit_count(),
                               idle_state=ranges(idle&st0),state_at_entry=ranges(st0),first889=fst,
                               with889T=charges[st],projection_events_at889=duty[st],releases=releases[st])
            f.write(f'{i}\t{st}\t{tch:x}\t{alloc:x}\t{ranges(idle&S)}\t{ranges(idle&st0)}\t{ranges(idle&~(S|st0))}\t{ranges(free)}\t{pq}\t{pi}\t{fst}\n')
        if pos in labels:
            _,stage,a,t=labels[pos]
            assert a==live and t==ts,(pos,stage,t,ts)
        for i in start.get(pos,()):active[i]=[live,0,0,live.bit_count(),interval.bit_count(),0,stage]
        used=life=first=0;maxq=live.bit_count();maxi=interval.bit_count()
        cut=next(delim,None)
    maxq=maxi=first=interval=0
    # S wires are externally live even before their first use. Unconditional HMR and
    # source free end a coherent occupancy interval. Only quantum accesses start one.
    interval=S
    hmr=Counter()
    for chunk in chunks():
        for v in chunk:
            if pos==cut:boundary()
            u=v>>20;y=(v>>10)&1023;z=v&1023
            m=0
            if u<3072:
                m=bit[u&1023]|bit[y]|bit[z]
                ts+=1
                if interval|m==allq: charges[stage]+=1
            elif u in (CX,CZ,SWAP,MCX,MSWAP):m=bit[y]|bit[z]
            elif u in (X,MX,Z,HMR,RESET):m=bit[z]
            elif u==ALLOC:
                assert not live&bit[z]
                live|=bit[z];life|=bit[z]
                if (q0:=live.bit_count())>maxq:maxq=q0
            elif u==FREE:
                assert live&bit[z]
                live^=bit[z];life|=bit[z]
                if interval&bit[z]:releases[stage]+=1
                interval&=~bit[z]
            elif u==BEGIN:depth+=1
            elif u==END:depth-=1
            else:raise ValueError(v)
            if m:
                assert not m&~live,(pos,v)
                used|=m
                interval|=m
                if (q0:=interval.bit_count())>maxi:maxi=q0
                if interval==allq:
                    if not first:first=pos
                    duty[stage]+=1
                if u==HMR:
                    hmr[stage]+=1
                    if not depth:interval&=~bit[z]
            pos+=1
        check()
    assert pos==cut
    boundary()
    f.close()
    assert not active and depth==0 and live==S and ts==327814
    with archive(EVID) as e:
        for row in json.loads(e.read('release/stack/full.resources.json'))['stages']:
            st=row['stage']
            assert hmr[st]==row['hmr'],(st,hmr[st],row['hmr'])
            assert peaks[st]['peak_allocated']==row['peak']
    dump('liveness.json',peaks)
    for st,row in peaks.items():print(st,row)
def stats():
    bykey=defaultdict(list)
    cn={i:(file,fn,tr-tl,entry,st) for i,j,file,fn,line,l,r,tl,tr,entry,st in getcalls()}
    with gzip.open(OUT/'masks.tsv.gz','rt') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            i=int(row['id'])
            if i<0:continue
            file,fn,t,entry,st=cn[i]
            blocked=int(row['touched_hex'],16)|int(row['allocated_or_freed_hex'],16)
            bykey[st,file,fn,t].append((840-(blocked&S).bit_count(),entry,int(row['peak_allocated']),int(row['peak_interval'])))
    with (OUT/'families.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(('stage','file','function','T','count','min_idle_S','max_idle_S','min_entry','max_entry','peak_allocated','peak_interval'))
        for key,a in sorted(bykey.items()):
            idle,en,pq,pi=zip(*a)
            w.writerow((*key,len(a),min(idle),max(idle),min(en),max(en),max(pq),max(pi)))
if __name__=='__main__':scan();stats()
