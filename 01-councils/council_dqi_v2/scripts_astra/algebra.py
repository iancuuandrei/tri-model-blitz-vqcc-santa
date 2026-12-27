"""Conservative algebraic screen across the whole quantum projection.
Fingerprints only upper-bound matches. Revalidate each use separately (certify.py).
Every intervening data-dependent write to a value is a fresh atom unless it
is a top-level affine operation, reset, or a formally identified CCX.
"""
from liveness import *
from random import Random
import struct
def spans():
    byid={i:(file,fn) for i,j,file,fn,line,l,r,tl,tr,entry,st in getcalls()}
    keep={}
    for i,j,file,fn,line,l,r,tl,tr,entry,st in getcalls():
        if fn!='accumulate_product':continue
        n=tr-tl
        if n not in (42,62,84,99,153,166,186):continue
        if n==42 and byid.get(j,('',''))[0] in ('phase_inverse12.py','quotient_phase62.py'):continue
        keep[tl]=(tr,i,n,st,l,r)
    return keep
def compute(lowered=False):
    blocks={} if lowered else spans()
    stages0=list(stages())
    stages1={l:(st,k) for k,(st,l,r,tl,tr,a) in enumerate(stages0)}
    todos=iter(stages1);next1=next(todos)
    print('block census',Counter(row[2] for row in blocks.values()))
    rng=Random(1707)
    tok=rng.getrandbits
    # Bit 0 is the affine offset. No hash collision can authorize a replacement.
    qv=[tok(80)<<1 for _ in range(Q)]
    # Most entries are distinct. Store one compact integer per ordered pair.
    pairs={}
    base=1<<81
    last=[-1]*Q
    clean=[False]*840+[True]*49
    free=set(range(840,Q))
    live=0
    role=[-1]*Q
    seen=[-1]*Q
    last_use=[None]*Q
    guards=0;guards_idx=0
    phases=Counter()
    stagecnt=defaultdict(Counter)
    sep=0
    dup=[]
    phase=[]
    signature=(OUT/'factors.tsv').open('w',encoding='ascii',buffering=262144,newline='')
    signature.write('block\tstage\traw_T_index\tclock\tu\tv\tcond\n')
    pos=T=0
    block_end=0
    scope='registers'
    first=0
    mark=0
    debt={}
    for events in chunks():
        for v in events:
            if pos==next1:
                scope,si=stages1[pos]
                next1=next(todos,None)
                first=pos
                cnt=stagecnt[scope]
                print(scope,pos,T,check(),flush=True)
            op=v>>20;y=(v>>10)&1023;z=v&1023
            if op==CX:
                last[y]=last[z]=pos
                role[y]=pos
                clean[z]=False
                if guards:qv[z]=tok(80)<<1
                else:qv[z]^=qv[y]
            elif op==SWAP:
                last[y]=last[z]=pos
                role[y]=role[z]=pos
                if guards:qv[z]=tok(80)<<1;qv[y]=tok(80)<<1;clean[z]=clean[y]=False
                else:qv[z],qv[y]=qv[y],qv[z];clean[z],clean[y]=clean[y],clean[z]
            elif op==CZ:
                last[y]=last[z]=role[y]=role[z]=pos
            elif op==Z:last[z]=role[z]=pos
            elif op==MX or op==X:
                last[z]=pos;clean[z]=False
                if op==X and not guards:qv[z]^=1
                else:qv[z]=tok(80)<<1
            elif op==MCX or op==MSWAP:
                last[y]=last[z]=role[y]=pos
                clean[z]=False;qv[z]=tok(80)<<1
                if op==MSWAP:qv[y]=tok(80)<<1;clean[y]=False;role[z]=pos
            elif op==BEGIN:guards+=1;guards_idx=pos
            elif op==END:guards-=1;guards_idx=pos
            elif op==ALLOC:
                live|=bit[z]
                free.discard(z)
            elif op==FREE:
                live&=~bit[z]
                free.add(z)
            elif op in (HMR,RESET):
                if op==HMR:
                    cnt['hmr']+=1
                    if seen[z]>role[z] and not guards:
                        j,a,b1,guarded,st0=last_use[z]
                        phase.append((scope,j,pos,a,b1,z,guarded,st0))
                        cnt['hmr_immediate_last_ccx']+=1
                role[z]=last[z]=pos
                clean[z]=not guards
                qv[z]=(tok(80)<<1) if guards else 0
            elif op<3072:
                x=op&1023;k=v>>30
                last[x]=last[y]=last[z]=role[x]=role[y]=pos
                cnt[('CCX','CCZ','CSWAP')[k]]+=1
                if guards:cnt['guarded']+=1
                if T in blocks:block_end,blocki,n,_,_,_=blocks[T]
                if k==0:
                    u,w=qv[x],qv[y]
                    if T<block_end:signature.write(f'{blocki}\t{scope}\t{T}\t{pos}\t{u:x}\t{w:x}\t{guards}\n')
                    if guards:qv[z]=tok(80)<<1
                    else:
                        if w<u:u,w=w,u
                        code=(u<<81)|w
                        prior=pairs.get(code)
                        if prior is not None:
                            j=prior&67108863
                            gate=(prior>>26)&1073741823
                            a=gate>>20;c=(gate>>10)&1023;d=gate&1023
                            token=prior>>56
                            oldscope=next(st for st,l,r,*_ in stages0 if l<=j<r)
                            cnt['duplicates']+=1
                            if j<first:cnt['cross']+=1
                            if guards_idx<=j:cnt['no_scope_change']+=1
                            pool=0;unalloc=0
                            for h in range(840,Q):
                                if last[h]<j and (clean[h] or h in free):
                                    pool|=bit[h]
                                    if h in free:unalloc|=bit[h]
                            if any(clean[:840]):
                                for h in range(840):
                                    if last[h]<j and clean[h]:pool|=bit[h]
                            if pool:cnt['host']+=1
                            m1=(role[d]<=j and d not in (x,y,z))
                            m2=(role[z]<=j and z not in (a,c,d))
                            if m1 or m2:cnt['merge']+=1
                            dup.append((scope,oldscope,j,pos,a,c,d,x,y,z,hex(pool),hex(unalloc),int(m1),int(m2),int(guards_idx<=j)))
                        else:token=tok(80)<<1
                        if u in (0,1) or u==w:cnt['linear']+=1
                        pairs[code]=(token<<56)|(v<<26)|pos
                        qv[z]^=token
                    clean[z]=False
                    seen[z]=pos
                    last_use[z]=(pos,x,y,guards,scope)
                elif k==1:role[z]=pos
                else:
                    role[z]=pos;clean[y]=clean[z]=False
                    qv[y]=tok(80)<<1;qv[z]=tok(80)<<1
                T+=1
            else:raise ValueError(v)
            pos+=1
        check()
    signature.close()
    assert T==(327469 if lowered else 327814) and guards==0
    with archive(EVID) as e:
        for row in json.loads(e.read('release/dqi.resources.json' if lowered else 'release/stack/full.resources.json'))['stages']:
            st=row['stage'];d=stagecnt[st]
            for k in ('CCX','CCZ','CSWAP','hmr'):assert d[k]==row.get(k,0),(st,k,d[k],row.get(k,0))
            assert row['conditional_T']==d['guarded'],(st,row['conditional_T'],d['guarded'])
    with (OUT/'matches.csv').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow('stage first_stage begin end x1 y1 z1 x2 y2 z2 pool unalloc merge1 merge2 guardfree'.split())
        wr.writerows(dup)
    dump('phase_candidates.json',phase)
    dump('formal.json',stagecnt)
    print(dict(stagecnt),len(dup),len(phase))
if __name__=='__main__':compute()
