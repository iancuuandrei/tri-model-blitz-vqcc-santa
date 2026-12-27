"""Two longer affine suffixes. The entry bias belongs to the prefix."""
from suffix import *
def main():
    km=kickmix()
    profiles=[]
    for p,firstj,bias in [(26,14,0),(27,13,10)]:
        Q=p+7
        js,cuts=schedule(p,27,(7,22))
        begin=int(np.flatnonzero(js==firstj)[0])
        width=p+3-begin
        endwidth=p+3-len(js)
        ops=[]
        for i in range(begin,len(js)):
            j=int(js[i])
            w=p+3-i
            d=p+1-j
            assert w-1 in (d+1,d+2)
            if w-1==d+2:ops+=[cx(d,d+1),cx(w-1,d+1),flip(d+1)]
            ops+=[flip(d)]
        text=HEADER+f'X q{Q-1}\nX q{Q-1}\n'+'\n'.join(ops)+'\n'
        c=km.Circuit(text); rev=km.Circuit('\n'.join(ops[::-1])+'\n')
        assert c.num_qubits==Q and c.operation_statistics().num_toffoli_like==0
        data={};cycles=0
        reg=km.array([km.q(i) for i in range(Q)])
        sh=np.arange(Q,dtype=U)[:,None]
        s=km.Simulator(batch_size=8192,seed=0,counting_operations=True,debug_print=False)
        seen=np.empty(N,U)
        for xs in chunks(8192):
            k,n=scale(xs)
            t=(n*9)<<(p-24)
            y=np.full_like(xs,3<<39)
            h=np.zeros_like(n)
            for i,(j,cut) in enumerate(zip(js,cuts)):
                j=int(j)
                if i<begin:
                    b=(t<=cut).astype(I)
                    t+=(2*(2*b-1)*t+(t>>j)+(1<<(j-1)))>>j
                else:
                    if i==begin:
                        v=t-(1<<p)-1-bias
                        assert v.min()>=-(1<<(width-1)) and v.max()<(1<<(width-1))
                        a=((k<<(p+3))|(h<<width)|(v&((1<<width)-1))).astype(U)
                    b=(v<0).astype(I)
                    v+=(2*b-1)*(1<<(p+1-j))
                    lim=1<<(p+1-i)
                    cycles+=int(((v< -lim)|(v>=lim)).sum())
                    v=(v+lim)%(2*lim)-lim
                h=h*2+b
                y+=((2*b-1)*y+(1<<(j-1)))>>j
            expected=((k<<(p+3))|(h<<endwidth)|(v&((1<<endwidth)-1))).astype(U)
            seen[int(xs[0])-1:int(xs[-1])]=expected
            if len(xs)!=8192:s=km.Simulator(batch_size=len(xs),seed=0,counting_operations=True,debug_print=False)
            state=((a[None,:]>>sh)&1)!=0
            s.clear_for_shot();s.write_across_shots(reg,state);s.do(c)
            assert np.array_equal(s.read_across_shots(reg),((expected[None,:]>>sh)&1)!=0)
            s.do(rev)
            assert np.array_equal(s.read_across_shots(reg),state)
            theta=y.astype(U)<<(13+k).astype(U)
            check(data,xs,theta,reference(xs))
        seen.sort(kind='quicksort')
        collisions=int((seen[1:]==seen[:-1]).sum())
        assert data['fails']==0 and collisions==0
        data.update(Q=Q,p=p,firstj=firstj,bias=bias,entry_width=width,final_width=endwidth,
            decisions=len(js)-begin,collisions=collisions,wraps_including_final=cycles,
            kmx_sha256=hashlib.sha256(text.encode()).hexdigest(),native_errors=0,inverse_errors=0,
            products=0,affine_ops=len(ops),affine_kmx=ops)
        profiles.append(data)
        print({k:v for k,v in data.items() if not isinstance(v,list)},flush=True)
    # A wider rectangle remains a witness for the original, exactly rounded suffix.
    xs=np.array([1048590,1048831,1113808,1114064],I)
    _,_,_,h,u=reference_trace(xs)
    assert h.tolist()==[13473,13473,12970,12970] and u.tolist()==[-7837,7584,-7837,7584]
    target,tol=reference(xs)
    mv=(int(target[0])-int(target[1])-int(target[2])+int(target[3]))&MASK
    mixed=min(mv,(1<<64)-mv)
    assert mixed>tol.sum()
    rect=dict(xs=xs.tolist(),prefix=h.tolist(),u=u.tolist(),target=target.tolist(),tol=tol.tolist(),
              mixed=mixed,total=int(tol.sum()),factor=mixed/int(tol.sum()))
    save('extension',dict(profiles=profiles,rectangle_exact_suffix=rect,method='full numerical phases, native entry-to-exit suffix and inverse only',module_sha256=digest(km.__file__)),['common.py','bkm.py','extension.py','suffix.py','flat.json','gates.py'])
if __name__=='__main__':main()
