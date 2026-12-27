from r2_fuse import *
def example(name,s):
    data=json.loads(Path('r2_amp.json').read_text())
    data.update(json.loads(Path('r2_repair.json').read_text()))
    p=data[name]['config'];tag=p['tag'];m=int(tag[1]);L=p['L'];ps=p['ps'];_,pn,_=SPECS[L];amp=p['amp']
    K=3**L<<(27+amp-pn)
    _,_,sh,_=scale(tag,L);sh-=amp
    A=load(tag)
    def get(x):
        z=A[x-1];k=main_k(x,tag);d=z['d'].astype(np.int64)
        M=pack(z['u'].astype(np.int64)+p.get('bias',0),tag,k,L,ps,'center',amp,True)
        D=d<<s;H=(K+(D>>1))//D;S=(M<H*D).astype(np.int64)
        kr=(k&((1<<(3-ps))-1))|((k>>3)<<(3-ps))
        y,r=do_div(M,m,d,sh,0,p['rule'],True)
        low=y&((1<<(s+sh))-1)
        rem=r&((1<<(m+2-sh))-1)
        code=((((low<<10)|d)<<4|kr)<<6|rem)<<1|S
        return code,(x,d,k,z['p'],M,H,low,rem,S)
    keys=np.empty(N,np.int64)
    for x in chunks():keys[idx(x)]=get(x)[0]
    keys.sort()
    for j in range(0,N-1,BS):
        a,b=keys[j:j+BS],keys[j+1:j+BS+1]
        cand=np.flatnonzero((a[:len(b)]^b)==1)
        if len(cand):
            target=a[cand[0]]>>1;break
    else:return None
    pair={}
    for x in chunks():
        code,vals=get(x)
        for i in np.flatnonzero((code>>1)==target):pair[int(vals[-1][i])]=[int(t[i]) for t in vals]
    assert len(pair)==2
    print(name,pair,peak(),flush=True)
    return pair
def champion():
    z=load('c7');P=np.zeros(1<<19,bool);P[z['p']]=True
    neg=[];seen=set()
    for i in range(-262144,262144):
        if P[i]:neg.append(i)
    p=np.asarray(neg,dtype=np.int64)
    from hsearch import spec as hspec
    u=2*p+hspec(8,13,4,-3,0)[(p>>7)+2048]
    dup=int(len(p)-len(np.unique(u>>1)))
    i=np.flatnonzero(np.diff(u>>1)==0)
    return dict(present=len(p),dropped_low_duplicate=dup,examples=[p[j:j+2].tolist() for j in i[:3]])
if __name__=='__main__':
    out={}
    for name,s in [('d5L2p2',17),('d6L2p2b-1',15),('a6L4p1b-1',15),('d4L3p2',19)]:
        out[name]=example(name,s)
    sys.path.insert(0,str(CHAMP))
    out['c7']=champion()
    print(out['c7'])
    save('witness',out)