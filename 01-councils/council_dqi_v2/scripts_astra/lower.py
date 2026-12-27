"""Rebind #47 lowerings on a non-executable projection. Drops all classical data.
Writes a sparse dependency edit log keyed by raw dependency clock, not a program.
"""
from certify import *
from project import unpack
import tempfile,sys,inspect
def unpackgate(v):
    u=v>>20
    a=u&1023;b0=(v>>10)&1023;c=v&1023
    if u<3072:return (v>>30, (a,b0,c))
    if u in (CX,CZ,SWAP,MCX,MSWAP):return (u,(b0,c))
    if u in (BEGIN,END):return (u,())
    return (u,(c,))
def packed(op,args):
    v=op
    if op>=3072:v<<=10*(2-len(args))
    for a in args:v=v<<10|a
    return v
NAMES={0:'CCX',1:'CCZ',2:'CSWAP',CX:'CX',CZ:'CZ',SWAP:'SWAP',X:'X',Z:'Z',HMR:'HMR',RESET:'R',
       MX:'X',MCX:'CX',MSWAP:'SWAP',BEGIN:'PUSH_CONDITION',END:'POP_CONDITION'}
def view(v):
    k,q=unpackgate(v)
    return NAMES[k]+''.join(' q'+str(w) for w in q)+(' if b0' if k in (MX,MCX,MSWAP) else ' b0' if k in (BEGIN,HMR) else '')+'\n'
def parse(s):
    op,*args=s.split()
    q=[int(x[1:]) for x in args if x.startswith('q')]
    return packed({'CCX':0,'CZ':CZ,'HMR':HMR,'CX':CX}[op],q)
def terminal(root,start,buf,edits,report):
    sys.path.insert(0,str(root/'stack/code'))
    import retain,andmerge
    src=inspect.getsource(retain.scan)
    exec(compile(src.replace('for q in regq: h[q] = rnd(64)','for i in range(889): h["q"+str(i)] = rnd(64)'),'<local>', 'exec'),retain.__dict__)
    file=root/'terminal.dep'
    indices=vector('i',[-1]*840)
    with file.open('w',newline='\n') as f:
        for i in range(840):f.write(f'APPEND_TO_REGISTER q{i} r0\n')
        for i,v in enumerate(buf):
            if v>>20 not in (ALLOC,FREE):
                indices.append(start+i);f.write(view(v))
    occ,idle,n=retain.scan(file,retain.read_registers(file))
    repl,after,st=retain.plan(occ,idle,97515,n_lines=n,extra=[],max_hops=8)
    print('retention',st,flush=True)
    assert st['hosted']==22 and st['duplicate_pairs']==106 and not st['hops'] and not after
    ret=root/'ret.dep'
    retain.rewrite(file,ret,repl,after)
    idx=vector('i')
    for j,c in enumerate(indices):
        if j in repl:
            edits[c]=(c+1,[parse(line) for line in repl[j]],'retain')
            idx.extend([c]*len(repl[j]))
        else:idx.append(c)
    chosen,census=andmerge.plan(ret)
    print('merges',census)
    assert len(chosen)==3
    for j,k,kind in chosen:
        assert kind=='t2free'
        a=idx[j];b=idx[k]
        assert a not in edits and b not in edits
        g=buf[a-start];w=buf[b-start]
        assert g>>30==w>>30==0
        cx=packed(CX,(g&1023,w&1023))
        edits[a]=(a+1,[cx,g,cx],'merge');edits[b]=(b+1,[],'merge')
    report['retain']=st;report['merge']=census
def macros(root):
    sys.path.insert(0,str(root))
    import jet_macros as jet
    for i in (-1,*range(1,8)):
        xs=[]
        for fast in (False,True):
            b,m=jet.border(fast) if i<0 else jet.hermite(i,fast)
            xs.append(vector('I',(v for v in b.vec if v>>20 not in (ALLOC,FREE))))
        yield i,*xs
def code(v):
    op=v>>20
    return (op>>10) if op<3072 else op-3069
def jets(root,buf,edits,report):
    boundaries={s:(l,r) for s,l,r,*_ in stages()}
    last=None
    for i,old,new in macros(root):
        st='terminal' if i<0 else 'converter'
        if last!=st:
            l,r=boundaries[st]
            # Each selected macro occurs in the final 1M dependency events of its stage.
            start=max(l,r-1000000)
            v=buf.span(start,r)
            idx=vector('I',(j for j,x in enumerate(v) if x>>20 not in (ALLOC,FREE)))
            opcodes=bytes(code(v[j]) for j in idx)
            last=st
        tokens=bytes(map(code,old))
        at=opcodes.find(tokens)
        found=[]
        while at!=-1:
            ren={}
            for j,x in enumerate(old):
                a,qs=unpackgate(x);b,rs=unpackgate(v[idx[at+j]])
                assert a==b
                if any(ren.setdefault(q,r)!=r for q,r in zip(qs,rs)):break
            else:
                if len(set(ren.values()))==len(ren):
                    found.append((at,ren))
            at=opcodes.find(tokens,at+1)
        assert len(found)==1,(st,i,found)
        at,ren=found[0]
        rep=[]
        for y in new:
            op,qs=unpackgate(y)
            rep.append(packed(op,[ren[q] for q in qs]))
        a=start+idx[at];b=start+idx[at+len(old)-1]+1
        assert set(ren.values())==set(q for w in rep for q in unpackgate(w)[1])
        oldT=sum(w>>30<3 for w in old);newT=sum(w>>30<3 for w in rep)
        report['jets'].append(dict(macro=i,begin=a,end=b,before=oldT,after=newT,wire_set=ranges(asmask(ren.values()))))
        edits[a]=(b,rep,'jet')
        print('jet',i,a,b,oldT,newT)
def cache(edits,report):
    with archive(EVID) as e:
        certs=json.loads(e.read('release/cache11/certified.json'))
        sols=e.read('release/cache11/proposals.txt').decode().splitlines()
    matched=list(csv.DictReader((OUT/'certified.csv').open()))
    ns=[]
    for st in ('extract','extract_return'):
        orig=[row for row in matched if row['stage']==row['first_stage']==st]
        ref=[r.split() for r in sols if r.split()[0]==st]
        assert len(orig)==len(ref)
        for r,v in zip(orig,ref):
            assert [r[k] for k in ('x1','y1','z1','x2','y2','z2')]==v[3:9]
            c=next((x for x in certs if x['first']==int(v[1])),None)
            if not c:continue
            i,j=int(r['begin']),int(r['end']);h=c['cache']
            assert (1<<h)&int(r['pool'],16)
            a,b,z,u,w,t=c['controls']
            x=packed(CX,(z,h))
            edits[i]=(i+1,[x,packed(0,(a,b,z)),x],'cache11')
            edits[j]=(j+1,[packed(CX,(h,t)),packed(HMR,[h]),packed(CZ,(u,w))],'cache11')
            ns.append(dict(begin=i,end=j,host=h,official_pair=[c['first'],c['last']]))
    assert len(ns)==5
    report['cache11']=ns
def patch(root):
    buf=Buffer();edits={};report={'jets':[]}
    jets(root,buf,edits,report)
    for st,l,r,t,u,_ in stages():
        if st=='terminal_return':terminal(root,l,buf.span(l,r),edits,report)
    cache(edits,report)
    anchors=sorted(edits)
    assert all(edits[l][0]<=r for l,r in zip(anchors,anchors[1:]))
    with gzip.open(OUT/'edits.json.gz','wt') as f:json.dump(edits,f)
    dump('rebindings.json',report)
    check()
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=BASE,prefix='dependency-') as name:
        root=Path(name).resolve()
        assert root.parent==BASE and root.name.startswith('dependency-')
        unpack(root);patch(root)
