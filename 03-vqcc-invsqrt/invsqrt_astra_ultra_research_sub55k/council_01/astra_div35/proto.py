from env35 import *
import re, types
from collections import Counter
import oracle, affine_erase, clifford, audit_cost, binary
from ledger import Tagged, expanded
def patch_joint():
    code0=(KEY/'vendor/norm_root.py').read_text().splitlines()
    out=[]
    n=0
    for line in (HERE.parent/'astra_norm'/'joint.patch').read_text().splitlines()[2:]:
        if line.startswith('@@'):
            x=int(line.split()[1][1:].split(',')[0])-1
            out.extend(code0[n:x])
            n=x
        elif line.startswith('+'):
            out.append(line[1:])
        else:
            assert line[1:]==code0[n],(n,line,code0[n])
            if not line.startswith('-'):out.append(code0[n])
            n+=1
    code='\n'.join(out+code0[n:])+'\n'
    mod=types.ModuleType('joint')
    exec(compile(code,'joint.py','exec'),mod.__dict__)
    return mod
def centre35(c,X,m):
    lo=2*(9-m)
    cw=X[22-m]
    tgt=X[lo:22-m]
    qs=X[22-m:]
    A.frame(c,cw,tgt)
    c.flip(qs)
    i=len(c.ops)
    A.add(c,[ONE,-1]+qs+[ONE],tgt)
    from stream import splice
    c.ops[i:]=splice(c,c.ops[i:],{-1},cw,lambda q,t:c.x(t))
    c.flip(qs)
    A.frame(c,cw,tgt)
    c.flip(qs)
origplan=NW.plan
def newplan(L,C):
    if (L,C)==(11,4):
        moves=[('place',i) for i in range(1,5)]+[('remove',i) for i in (3,2,1)]
        for op in origplan(7,3)[0]:
            moves.append((op[0],op[1]+4) if len(op)==2 else op)
        moves.append(('ghost',4))
        return moves,NW.run_moves(L,C,moves)
    return origplan(L,C)
NW.plan=newplan
def tail35(f):
    f=f.replace('for j in range(1, 14):','for j in range(1, 15):').replace('for j in range(14, 18):','for j in range(15, 18):').replace('for j in range(7, 14):','for j in range(7, 15):').replace('for j in (14,15,16,17):','for j in (15,16,17):').replace('for j in (17,16,15,14):','for j in (17,16,15):')
    return f
def compile_front(code):
    mod=types.ModuleType('front35')
    exec(compile(code,'front35.py','exec'),mod.__dict__)
    return mod
def emit(code=None,width=35,joint=True,suffix=None,verbose=False):
    if code is None:code=tail35((KEY/'front.py').read_text())
    m=compile_front(code)
    mod=patch_joint() if joint else norm_root
    c=Tape(width)
    c.variant='root'
    X=list(range(22));c.tag('NORM')
    F=mod.st_norm(c,X)
    c.tag('ROOT');root.st_root(c,X,7)
    c.tag('CENTRE');centre35(c,X,7)
    d,v=X[:15],X[15:];c.F,c.v=F,v
    D=m.div1(c,d,v);c.D=D
    c.interface=(F[:],D[:],v[:],c.free[:])
    if verbose:
        print('D',D,'v',v,'F',F,'pool',c.free,'price',c.summary(),flush=True)
        for j,r in enumerate(c.rows,1):print(j,r[4:])
    if suffix is not None:
        return suffix(c,m,F,D,v)
    c.tag('END')
    c.pos=len(c.ops)
    c.ops.extend(c.rev(c.ops))
    return c
def kmx(c):
    fwd=c.ops[:c.pos]
    segs=[(key,fwd[i:j]) for (i,key,_),(j,_,_) in zip(c.tags,c.tags[1:])]
    z=[(key,'F',ops) for key,ops in segs]+[('END','F',c.ops[c.pos:len(c.ops)-len(c.rev(fwd))])]+[(key,'R',c.rev(ops)) for key,ops in reversed(segs)]
    assert [op for _,_,ops in z for op in ops]==c.ops
    lines=K.kmx_text(c,list(range(22))).splitlines()
    tags=['header']*23
    for k,d,ops in z:tags.extend([(k,d)]*expanded(c,ops))
    assert len(lines)==len(tags)
    return [Tagged(s,t) for s,t in zip(lines,tags)],z
def reduce(c,verbose=False):
    lines,parts=kmx(c)
    old=lines
    while True:
        t=build.simplify(lines)
        if len(t)==len(lines):break
        lines=t
    hits=affine_erase.find(lines)
    saves=Counter()
    for i,(typ,ws,line) in hits.items():
        assert line==lines[i]
        saves[lines[i].stage]+=1
        if verbose:print(i,lines[i].stage,typ,ws,line)
    if verbose:print('savings',saves)
    lines=affine_erase.rewrite(lines,hits)
    lines,red=clifford.reduce_circuit(lines)
    if verbose:print(red)
    return '\n'.join(lines)+'\n',saves,parts
def sample(c):
    xs=affine_erase.sample()
    k,n,q,dr,D=ref(xs)
    s=K.Sim(len(xs),c.cap)
    s.set_word(range(22),xs)
    orig=s.q.copy()
    s.run(c.ops,stop=c.pos)
    assert np.array_equal(s.get_word(c.F),k)
    assert np.array_equal(s.get_word(c.D,True),D)
    assert np.array_equal(s.get_word(c.v),q-128)
    assert not np.any(s.q[c.free])
    s.run(c.ops,start=c.pos)
    assert np.array_equal(orig,s.q)
    desired=(np.where(((xs>=16)&(xs<=63))|((xs>=4)&(xs<=7))|(xs==2),1,0)+np.where((xs==2)|(xs==3),4,0)).astype(np.uint64)<<61
    assert np.array_equal(s.ang+(s.sign.astype(np.uint64)<<63),desired)
    print('sample',len(xs),'OK')
if __name__=='__main__':
    c=emit(verbose=True)
    sample(c)
    line,s,p=reduce(c,True)
    print('expected',c.toffolis_exp()-sum(s.values()),'peak',peak())
