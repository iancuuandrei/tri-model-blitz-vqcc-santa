// SPDX-License-Identifier: Apache-2.0
// One denominator, of degree 35, recovers two simultaneous parity streams.
// This file is a value model only. The output is a polynomial numerator, not a phase circuit.
#include "anchors.cpp"
namespace {
struct DoubleWord { F x[70]{}; F& operator[](int i){return x[i];} F operator[](int i)const{return x[i];} };
DoubleWord ordinary(const Word &d,const Word &z){
    DoubleWord r;
    for(int i=0;i<35;i++){
        r[i+35]^=z[i]; // implicit leading term of D
        for(int j=0;j<35;j++)r[i+j]^=mul(d[i],z[j]);
    }
    return r;
}
Word denominator(const Word &d){
    Word out;
    for(int i=0;i<35;i++)out[i]=mul(d[i],d[i]);
    out[0]^=4;
    return out;
}
// Compute N from the lower 35 coefficients of D*S modulo X^70+4.
// The upper 35 coefficients must vanish for a valid moment sequence.
bool forward(const F *ss,Word &d,Word &num){
    Word left,right,u,v;
    for(int j=0;j<35;j++){
        left[34-j]=ss[j];right[34-j]=ss[35+j];
        u[34-j]=ss[35+j]^mul(4,ss[j]);v[34-j]=ss[35+j]^mul(2,ss[j]);
    }
    if(rank_map(u,v,d)<0)return false;
    auto Dl=ordinary(d,left),Dr=ordinary(d,right);
    for(int i=0;i<35;i++){
        if(Dl[i]!=Dr[35+i])return false;
        num[i]=Dr[i]^mul(4,Dl[35+i]);
    }
    // Independent one-product identity over K_2. N mod A = D mod A * S mod A.
    // S=R+X^35 L. The modulus A divides X^70+4.
    Word p=d;p[0]^=2;
    return same(times(p,v,2),num);
}
bool inverse(const Word &d,const Word &num,F *ss,F &norm){
    auto dn=ordinary(d,num);
    Word ev,od,inv;
    for(int i=0;i<35;++i){ev[i]=dn[2*i];od[i]=dn[2*i+1];}
    if(!reciprocal(denominator(d),4,inv,norm))return false;
    Word l=times(od,inv,4),r=times(ev,inv,4);
    for(int i=0;i<35;++i){ss[2*i]=l[34-i];ss[2*i+1]=r[34-i];}
    return true;
}
}
extern "C" __declspec(dllexport) int one_inverse(int count,const F *entries,const F *ss,const F *dd,F *nums,F *out,F *norms){
    init();
    for(int n=0;n<count;n++,entries+=70,ss+=70,dd+=35,nums+=35,out+=70,norms++){
        Word d,num;
        if(!forward(ss,d,num))return 1;
        if(!std::equal(d.x,d.x+N,dd))return 2;
        if(!inverse(d,num,out,*norms))return 3;
        if(!std::equal(out,out+70,ss))return 4;
        std::copy(num.x,num.x+N,nums);
        F norm=1;
        Word ref;
        for(int i=0;i<N;i++){
            F x=entries[i],g=entries[35+i],w=power(x,70)^4;
            norm=mul(norm,w);
            // Evaluate the rational numerator by synthetic division at each known support point.
            F z=mul(g,w),coef=1;
            for(int j=34;j>=0;j--){
                ref[j]^=mul(z,coef);
                coef=mul(coef,x)^d[j];
            }
            if(coef)return 5;
        }
        if(norm!=*norms||!same(num,ref))return 6;
    }
    return 0;
}
