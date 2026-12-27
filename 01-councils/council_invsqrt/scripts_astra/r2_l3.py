"""15 product realization of L3, plus smaller-bank variants with explicit sign repairs."""
from r2_encoder import *
def signed_pair(r,a,b):
    x,y,z,t=[(r>>i)&1 for i in range(4)]
    v=y&z;w=x&v
    zh=1^y^z^v^w
    zl=zh^x
    B=(x&(y^z))^(zl&b)
    low=(y^B^w^t,x^B^z^t^v)
    H=zh&a
    high=(t^w^H,y^v^z^t^H)
    # Each expression is the sign coefficient left after measuring the named node.
    signs=[B^(x&(y^z))^(zl&b),H^(zh&a),w^(x&v),v^(y&z)]
    return [high,low],signs
def state(q,us):
    x,y,z,a,b=[q>>i&1 for i in range(5)]
    U,V,W=us>>2,(us>>1)&1,us&1
    B=y&z;F=x&z;C=x&B;A=B^F^C
    l=a^b^((a^A)&(b^A))
    m=b^(a&B)
    h=b&(a^C)
    assert (l,m,h)==(q>=5,q>=14,q>=23)
    H0=l^m^h;H1=m
    assert H0+2*H1==(q+4)//9
    Z=1^H0^H1
    T=h^(Z&U)
    top=(T^H1,T^H0)
    # HMR T, retain B,F,C for the large-bank schedule, release/rebuild in others.
    proof=[T^(b&(a^C))^(Z&U)]
    b1=(1^x)&H0
    b2=b1^((1^y^b1)&(H1^b1))
    b3=(1^z)&b2
    r=(x^H0)+2*(y^H1^b1)+4*(z^b2)+8*(a^H0^b3)
    assert r==(q-9*(H0+2*H1))%16
    lower,s=signed_pair(r,V,W)
    assert [top]+lower==[pair(d,i) for d,i in zip(modes(q,3),(U,V,W))]
    proof.extend(s)
    proof.extend([b3^((1^z)&b2),b2^b1^((1^y^b1)&(H1^b1)),b1^((1^x)&H0)])
    # Conditional cleanup of H. Signs at 00,01,10,11 vanish separately.
    for j,k in product([0,1],repeat=2):
        BB=y&z if j|k else 0
        FF=x&z if j else 0
        CC=x&BB if j else 0
        AA=BB^FF^CC
        p0=a^b^((a^AA)&(b^AA))^b^(a&BB)^(b&(a^CC))
        p1=b^(a&BB)
        proof.append((j&(p0^H0))^(k&(p1^H1)))
    proof.extend([C^(x&B),B^(y&z),F^(x&z)])
    assert not any(proof)
    # 6-clean in-place borrow route. Inverse addition recomputes same carry bits.
    rx,ry,rz=[r>>i&1 for i in range(3)]
    d1=rx&H0
    d2=d1^((ry^d1)&(H1^d1))
    assert (b1,b2,b3)==(d1,d2,rz&d2)
    return 1
def audit():
    n=sum(state(q,i) for q,i in product(range(27),range(8)))
    repay=sum([0,1,3,3])/4
    out=dict(checked=n,sign_coefficients_nonzero=0,masks=n*6,
        products_by_clean={12:6+1+3+5,8:6+1+3+5+repay,7:6+1+4+5+repay,6:6+1+6+5+repay})
    print(out)
    Path('r2_l3.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':audit()