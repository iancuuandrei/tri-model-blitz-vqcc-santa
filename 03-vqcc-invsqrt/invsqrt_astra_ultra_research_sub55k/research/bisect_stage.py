# SPDX-License-Identifier: Apache-2.0
from common import *
def inspect(tag):
    sys.path.insert(0,str(BASE/'work'/tag));import core
    from build import make
    from angles import fit
    c,r=make(fit());s=core.K.Sim(6,36);x=np.array([4,7,10,16,64,256]);s.set_word(range(22),x)
    def advance(i,j):
        for k in range(i,j):
            try:s.run([c.ops[k]])
            except Exception as e:
                print(e,'op',k,'range',i,j,'x',x[s.q[c.ops[k][3]]])
                s.check=False;s.run([c.ops[k]]);s.check=True
    pairs={};cur=0;rev=len(c.ops)
    for (i,key,n),(j,*_) in zip(c.tags,c.tags[1:]):
        assert cur==i
        o=c.rev(c.ops[i:j]);pairs[key]=(s.q.copy(),rev-len(o),rev)
        assert o==c.ops[rev-len(o):rev]
        rev-=len(o);advance(i,j);cur=j
    pairs['END']=(s.q.copy(),cur,rev)
    for k in list(pairs)[::-1]:
        t,i,j=pairs[k];advance(i,j)
        print(k,i,j,'mismatch first',np.flatnonzero(s.q[:,0]^t[:,0]).tolist(),'others',[np.flatnonzero(s.q[:,b]^t[:,b]).tolist()for b in (1,3)])
    print('wrong',x[np.any(s.q!=0,axis=0)],x[s.sign])
if __name__=='__main__':inspect(sys.argv[1])
