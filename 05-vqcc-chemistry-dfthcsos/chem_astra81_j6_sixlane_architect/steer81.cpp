// #81. High products for a 256-entry Boolean domain. Independent single-thread routine.
// Solve v = V*c + sum (V*a_i & V*b_i) + W*d. W contains other required directions.
#include <cstdint>
#include <cstring>
#include <bit>
#include <array>
using namespace std;
using U=uint64_t;
struct V{
    U w[4];
    int top()const{for(int j=3;j>=0;--j)if(w[j])return 64*j+63-countl_zero(w[j]);return -1;}
    void operator^=(const V& b){for(int i=0;i<4;i++)w[i]^=b.w[i];}
    V operator&(const V& b)const{return {w[0]&b.w[0],w[1]&b.w[1],w[2]&b.w[2],w[3]&b.w[3]};}
};
struct Eq{
    V vec;
    U tag[6];
    void operator^=(const Eq&b){vec^=b.vec;for(int j=0;j<6;j++)tag[j]^=b.tag[j];}
};
struct Space{
    Eq rows[256];bool active[256]{};
    bool add(Eq&z){
        for(int p;(p=z.vec.top())>=0;){
            if(!active[p]){rows[p]=z;active[p]=true;return true;}
            z^=rows[p];
        }
        return false;
    }
};
extern "C" __declspec(dllexport) int steer(int d,int n,int N,const V*in,U seed,U*out){
    if(d>94 || n>100 || !n)return -1;
    Space initial;
    for(int j=0;j<d;j++){Eq q{in[j],{}};initial.add(q);}
    // The supplied n directions are independent modulo the live space.
    for(int j=1;j<n;j++){Eq q{in[d+j],{}};initial.add(q);}
    auto next=[&](){seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;return seed;};
    for(int tr=0;tr<16;tr++){
        Space s=initial;
        for(int z=0;z<3;z++){
            U a[2]={next(),next()};V f{};
            for(int j=0;j<d;j++)if(a[j>>6]>>(j&63)&1)f^=in[j];
            out[4*z]=a[0];out[4*z+1]=a[1];
            for(int j=0;j<d;j++){
                Eq q{f&in[j],{}};q.tag[2*z+(j>>6)]=1ull<<(j&63);s.add(q);
            }
            Eq target{in[d],{}};
            Space copy=s;
            if(!copy.add(target)){
                for(int l=0;l<=z;l++){
                    out[l*4+2]=target.tag[l*2];out[l*4+3]=target.tag[l*2+1];
                }
                return z+1;
            }
            if(tr<4 && N+3<=(z+2)*d+n)break;
        }
    }
    return -2;
}
// Cache one block. The prefix of live[] contains the immutable anchors.
extern "C" __declspec(dllexport) int fit(int d,int fixed,int n,int N,const V*in,U seed,U*out){
    if(d>94 || n>1500 || fixed>=d)return -1;
    Space target;
    V live[96];
    for(int i=0;i<d;i++){live[i]=in[i];if(i<fixed){Eq q{in[i],{}};target.add(q);}}
    for(int t=0;t<n;t++){Eq q{in[d+t],{}};target.add(q);}
    for(int round=0;round<=d;round++,out+=16){
        Space b;
        V buf[196];
        for(int i=0;i<d;i++){Eq q{live[i],{}};if(!b.add(q))return -2;}
        int nw=0;
        for(int t=0;t<n;t++){
            Eq q{in[d+t],{}};
            if(b.add(q))buf[d-1+nw++]=in[d+t];
            if(nw>=std::max(1,N+3-2*(d-1)))break;
        }
        if(!nw)return round;
        Space cp=target;
        int pos=-1;
        out[0]=out[1]=0;
        for(int i=fixed;i<d;i++){
            Eq q{live[i],{}};
            if(cp.add(q)){
                if(pos==-1){pos=i;cp.rows[q.vec.top()].tag[0]=1;}
                // keep accumulated tag to make phi(original) zero
            }else if(q.tag[0]){out[i/64]|=1ull<<(i%64);live[i]^=live[pos];}
        }
        if(pos<0)return -3;
        out[2]=pos;
        int h=0;
        for(int i=0;i<d;i++)if(i!=pos)buf[h++]=live[i];
        int z=steer(d-1,nw,N,buf,seed+=0x9e3779b97f4a7c15ull,out+4);
        if(z<1)return -4;
        out[3]=z;
        V v{};
        for(int k=0;k<z;k++){
            V f{},g{};
            for(int j=0;j<h;j++){
                if(out[4+4*k+(j/64)]>>(j%64)&1)f^=buf[j];
                if(out[6+4*k+(j/64)]>>(j%64)&1)g^=buf[j];
            }
            v^=f&g;
        }
        live[pos]=v;
    }
    return -5;
}



