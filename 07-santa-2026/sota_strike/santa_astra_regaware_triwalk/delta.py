from portfolio import *
def dsp(k,fn):
    P,B=read();S,T,L,R=P[k]
    v=list(S)+[None]*(R-len(S));old={};n={}
    for i,(o,a,b,c) in enumerate(B[k]):
        x,y=v[a],v[b]
        z=x+y if o=='+' else x-y if o=='-' else x*y if o=='*' else x//y
        old[z]=(x,o,y);v[c]=z;n[z]=i
    alt={}
    for l in open(fn).read().splitlines()[1:]:
        o,x,y,z=l.split();alt[int(z)]=(int(x),o,int(y))
    print(len(old),len(alt))
    for label,D,E in [('original',old,alt),('short',alt,old)]:
        print(label)
        for z,(x,o,y) in D.items():
            if z not in E or set([x,y])!=set(E[z][::2]):
                print('%3d %s %d = %d %s %d'%(n.get(z,-1), '+' if z not in E else ' ',z,x,o,y))
    return old,alt,n
if __name__=='__main__': dsp('scored_0258','control_scored_0258_254.dag')