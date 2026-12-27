# SPDX-License-Identifier: Apache-2.0
"""Single-loader selector controls for J=5,6,7 on the actual fitted table."""
from final12 import read
from flow import *
from triplet import table
from nine import solution,labels
def verify(buf,q,J,k,tag):
    fn=Path(tag+'.kmb');fn.write_bytes(buf)
    c=kmb.Circuit.from_file(fn,11,7,J)
    x=cols(q[:,J*(k-1):J*k],7);y=cols(q[:,J*k:J*(k+1)],7)
    gates=prove.parse(c)
    f=chainproof.simulate(gates,len(q),x,y,c.num_qubits)
    g=chainproof.simulate(gates,len(q),y,x,c.num_qubits)
    assert f==g and f[0]==c.count
    return dict(sha256=hashfile(fn),qubits=c.num_qubits,nbits=c.num_bits,ccx=f[0],hmr=f[1],forward=True,reverse=True)
def trip(z,J,k):
    A=len(z['angle_words']);H=(A+7)//8
    a=np.arange(8*H);h=a>>3;clean=(h<192)
    prefix=([3,5,6,7,192] if H>204 else [3,192])
    v=np.stack([(h&m)==m for m in prefix]+[clean&((h&m)!=0)for m in [8,16,32,1,2,4]],-1)[:,:J].astype(np.int64)
    q=z['angle_words'].copy();s=np.zeros((A,76),np.int64)
    for i in reversed(range(75)):
        p,c=z['tree_edges'][i]
        t=q[:,i]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^v[:A,i%J]
        q[:,i]=t^(flip<<6)
        s[:,p]^=flip
    assert np.max(abs(decode(q,z['tree_edges'])-(1-2*s[:,:1])*decode(z['angle_words'],z['tree_edges'])))<1e-13
    d=deltas(q,J)[k]
    D=np.pad(d,((0,len(a)-A),(0,0)))
    terms,r,vals=plan(D,7,3,717+k*139)
    extras={11+7*j+6:sum(int(bit)<<i for i,bit in enumerate(v[::8,j])) for j in range(J)}
    base,events,stats=table(H,J,terms,0,extras)
    w=Writer(11,7,3,H,J)
    buf=w.emit(base,events,vals,terms)
    return dict(rank=r,pairs=len(terms),**stats),buf,q
def pilots(src,name,k=1):
    z=read(src+'.npz');out=[]
    for J in [5,6,7]:
        for mode in ('3+8','4+7','nine'):
            if mode=='nine' and J!=5:continue
            rec=dict(mode=mode,J=J,k=k)
            try:
                if mode=='3+8':row,buf,q=trip(z,J,k)
                elif mode=='4+7':
                    y,G=signs(z,J,4)
                    q=y['angle_words']
                    row,buf=synth_stream(deltas(q,J)[k],k,4,G)
                else:
                    v,G=labels(len(z['angle_words']),J)
                    q=plant(z,J,v)['angle_words']
                    row,buf=solution(deltas(q,J)[k],k,G,10)
                proof=verify(buf,q,J,k,name+str(J)+mode.replace('+',''))
                rec.update(row);rec.update(proof)
            except ValueError as exc:
                rec.update(error=str(exc))
            print('PILOT',rec,flush=True)
            out.append(rec)
            Path(name+'.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':pilots(*sys.argv[1:3])

