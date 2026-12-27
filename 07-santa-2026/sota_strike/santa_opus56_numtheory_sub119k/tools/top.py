import sys; sys.path.insert(0,'tools')
from elf import *
P=load_puzzles(PUZ); F=load_progs(FRONT,P)
def show(k,prog,frac=0.55):
    p=P[k]; der,order=ssa(p,prog); T=set(p.targets); S=set(p.starts); use={}
    for v,(o,a,b) in der.items():
        for z in {a,b}: use[z]=use.get(z,0)+1
    B=max(t.bit_length() for t in T); print(k,'n',len(der),'starts',p.starts,'L',p.L,'bits',sorted(t.bit_length() for t in T))
    print('small/mid:',' '.join(f'{v.bit_length()}' for v in sorted(der) if v.bit_length()<=B*frac))
    for v in sorted(der):
        if v.bit_length()>B*frac: o,a,b=der[v]; f=lambda z:f"{'T' if z in T else 'S' if z in S else 'm' if z.bit_length()<=B*frac else 'P'}{z.bit_length()}:{z%10000:04d}"; print(' ',f(v),'=',f(a),o,f(b),'uses',use.get(v,0))
if __name__=='__main__': show(sys.argv[1],F[sys.argv[1]])
