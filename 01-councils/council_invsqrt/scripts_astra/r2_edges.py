from r2_fuse import *
def repeats(arr,mix):
    arr.sort()
    if not mix:return int(np.sum(arr[1:]==arr[:-1]))
    return sum(int(np.sum((arr[j:min(j+65536,N-1)]^arr[j+1:min(j+65537,N)])==1)) for j in range(0,N-1,65536))
def check(item,s):
    p=item['config'];tag=p['tag'];m=int(tag[1]);L=p['L'];ps=p['ps'];_,pn,_=SPECS[L];amp=p['amp']
    K=3**L<<(27+amp-pn)
    _,_,sh,_=scale(tag,L);sh-=amp
    assert ps and p['raw_k'] and not p['gray']
    A=load(tag)
    code=np.empty(N,np.int64);yd=np.empty(N,np.int64);ydk=np.empty(N,np.int64);yfull=np.empty(N,np.int64)
    for x in chunks():
        I=idx(x);z=A[I];k=main_k(x,tag)
        d=z['d'].astype(np.int64)
        M=pack(z['u'].astype(np.int64)+p.get('bias',0),tag,k,L,ps,'center',amp,True)
        D=d<<s;H=(K+(D>>1))//D;S=(M<H*D).astype(np.int64)
        assert np.all(abs(M-H*D)<D)
        kr=(k&((1<<(3-ps))-1))|((k>>3)<<(3-ps))
        code[I]=(M<<16)|(d<<4)|kr
        y,r=do_div(M,m,d,sh,0,p['rule'],True)
        low=y&((1<<(s+sh))-1)
        key=(low<<10)|d
        yd[I]=(key<<1)|S
        ydk[I]=(((key<<4)|kr)<<1)|S
        yfull[I]=((((key<<4)|kr)<<6)|(r&((1<<(m+2-sh))-1)))<<1|S
    del A,z
    out=dict(tag=tag,L=L,ps=ps,s=s,input_alias=repeats(code,False),ysign=repeats(yd,True),yksign=repeats(ydk,True),all_except_S=repeats(yfull,True),peak=peak())
    print(out,flush=True)
    return out
if __name__=='__main__':
    data=json.loads(Path('r2_amp.json').read_text())
    data.update(json.loads(Path('r2_repair.json').read_text()))
    out={}
    for name,s in [('d5L2p1',17),('d5L2p2',17),('d6L2p2b-1',15),('d6L2p1b-1',15),('d5L3p2',18),('d4L3p2',19),('d4L2p2',19),('a6L4p1b-1',15),('a6L4p2b-2',15)]:
        out[name]=check(data[name],s)
        save('edges',out)