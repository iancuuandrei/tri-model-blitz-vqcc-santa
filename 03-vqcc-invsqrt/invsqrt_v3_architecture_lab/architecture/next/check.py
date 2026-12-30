"""Final all-domain verification of both scale encodings, including original low classes."""
from transfer import *
from scale_probe import words, testx
def check(mode):
    st=0
    before=np.empty(N,np.int64);after=np.empty(N,np.int64)
    lo=2**62;worst=0;bad=0;invalid=0
    t=json.loads((HERE/'selector.json').read_text())
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        if mode=='fusion':
            k,q,p,u,_,_=oracle.words(x,'root')
            v=u^idle.folded_bit(q,u,k)
            def bit(key):
                return ((v if key[0]=='u' else q)>>int(key[1:]))&1
            g=(sum(bit(s) for s in t['affine'])&1)^(bit(t['control'])&(sum(bit(s) for s in t['other_input'])&1))
        else:
            k,q,p,v=words(x)
            g=np.minimum(k,7)&1
        z=v+(k>=4)*(2*g-1)
        y,r=main(q,z)
        if mode=='fusion':sl=direct(*phase(x,y,k))
        else:sl=testx(x,k,q,p,z)
        bad+=int(np.sum(sl<=0))
        invalid+=int(np.count_nonzero((z<-(1<<19))|(z>=(1<<19))|((z^p)<0)|(y<1<<25)|(y>=1<<26)))
        if sl.min()<lo:lo=int(sl.min());worst=int(x[sl.argmin()])
        f=np.minimum(k,7)&3
        idx=slice(i,i+len(x))
        before[idx]=(f<<27)+((q&127)<<20)+(z&1048575)
        after[idx]=(f<<30)+((q&7)<<27)+((y&33554431)<<2)+(r&3)
        st+=int(np.count_nonzero(z!=v))
    before.sort();after.sort()
    duplicates=[int((np.diff(a)==0).sum()) for a in [before,after]]
    print(mode,st,lo,worst,bad,invalid,duplicates,flush=True)
    assert st==16383 and not bad and not invalid and duplicates==[0,0]
    return dict(model=mode,domain=N,displacements=st,slack=lo,worst_x=worst,phase_errors=bad,invalid=invalid,duplicate_before=duplicates[0],duplicate_after=duplicates[1])
if __name__=='__main__':
    out=[]
    for mode in ('linear','fusion'):
        out.append(check(mode))
        (HERE/'check.json').write_text(json.dumps(out,indent=2)+'\n')
