// SPDX-License-Identifier: Apache-2.0
// Exact truth-table search for three-step cyclic prefixes on a 6-bit field.
// Bit k denotes 2^k, k=0..62, and all representatives vanish at zero.
#include <cstdint>
#include <array>
#include <set>
#include <algorithm>
#include <cstdio>
#include <cassert>
using W=std::uint64_t;
static W rot(W x){return ((x>>21)|(x<<42))&(~W(0)>>1);}
static int degree(W x){assert(x);return 63-__builtin_clzll(x);}
static int mul6(int x,int y){
    int a=0;
    for(int k=0;k<6;++k){a^=(y&1)?x:0;x=(x<<1)^((x&32)?67:0);y>>=1;}
    return a;
}
static int pow6(int x,int a){
    int t=1;
    for(;a;a>>=1){if(a&1)t=mul6(t,x);x=mul6(x,x);}
    return t;
}
static int tr(int x){
    int w=0;
    for(int i=0;i<6;++i){w^=x;x=mul6(x,x);}
    assert(w<2); return w;
}
static W lin(int c,int inv=0){
    W w=0;
    for(int i=0;i<63;i++)w|=W(tr(mul6(c,pow6(2,inv ? (63-i)%63 : i))))<<i;
    return w;
}
using key12=std::array<W,12>;
struct Space {
    std::array<W,64> row{};
    int n=0;
    void put(W x){
        while(x){
            int k=degree(x);
            if(row[k]) x^=row[k];
            else{
                for(int j=k-1;j>=0;--j)if((x>>j)&1)x^=row[j];
                for(int j=k+1;j<63;++j)if((row[j]>>k)&1)row[j]^=x;
                row[k]=x;++n;return;
            }
        }
    }
    W rem(W x) const{
        for(int i=62;i>=0;--i)if((x>>i)&1)x^=row[i];
        return x;
    }
    void orbit(W x){put(x);put(rot(x));put(rot(rot(x)));}
    template<size_t N> std::array<W,N> key()const{
        assert(n==int(N)); std::array<W,N> z{}; int j=0;
        for(W a:row)if(a)z[j++]=a;
        return z;
    }
};
static W sum(const key12& w,int a){
    W x=0;for(;a;a&=a-1)x^=w[__builtin_ctz(a)];return x;
}
struct Count {
    long long tested=0,raw=0,unique=0,reachable=0,hit=0,primary=0;
};
// For fixed A, the column family b -> (1+rho)(A*b) mod L is
// linear. A useful solution belongs to L+Y but not L. Test the
// augmented remainders for a nonzero vector in their last six bits.
static bool finish(const key12& w,Count& cnt){
    Space S,Y;
    for(W x:w)S.put(x);
    for(int k=0;k<6;++k)Y.put(S.rem(lin(1<<k,1)));
    assert(Y.n==6);
    W tags[64]={},vec[12][12]={},work[12]={};
    int a=0;
    for(int i=0;i<63;++i)if(Y.row[i])tags[i]=W(1)<<(a++);
    Space possible;
    for(int i=0;i<12;++i)for(int j=0;j<i;++j){
        W x=w[i]&w[j];x=S.rem(x^rot(x)); W y=0;
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=Y.row[k];y^=tags[k];}
        // Store the quotient residual in compressed binary coordinates.
        vec[i][j]=vec[j][i]=x;possible.put(x);
    }
    // Eliminate into coefficients of a basis of the residual space.
    // Allocate six low bits to Y, so zero residual with nonzero
    // output tag is exactly the event under test.
    a=0;
    W bits[64]={};
    for(int k=0;k<63;++k)if(possible.row[k])bits[k]=W(64)<<(a++);
    assert(a<=36);
    Space all;
    for(int i=0;i<12;++i)for(int j=0;j<i;++j){
        W x=w[i]&w[j];x=S.rem(x^rot(x)); W y=0;
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=Y.row[k];y^=tags[k];}
        for(int k=62;k>=0;--k)if((x>>k)&1){x^=possible.row[k];y^=bits[k];}
        assert(!x);
        vec[i][j]=vec[j][i]=y;all.put(y);
    }
    if(all.n==possible.n)return false;
    cnt.reachable++;
    for(int t=1;t<4096;++t){
        int j=__builtin_ctz(t);
        for(int k=0;k<12;++k)work[k]^=vec[j][k];
        W piv[48]={};
        for(int k=0;k<12;++k){
            W x=work[k];
            while(x>=64){
                int b=degree(x);
                if(!piv[b]){piv[b]=x;x=0;break;}
                x^=piv[b];
            }
            if(x){
                // Validate hits against all unreduced truth bits.
                int mask=t^(t>>1);
                W m=sum(w,mask);
                for(int z=1;z<4096;++z){
                    W prod=m&sum(w,z);
                    W y=S.rem(prod^rot(prod));
                    if(y && !Y.rem(y))return true;
                }
                assert(false);
            }
        }
    }
    return false;
}
int main(){
    assert(pow6(2,63)==1 && pow6(2,21)!=1 && pow6(2,9)!=1);
    int omega=pow6(2,21);assert(mul6(omega,omega)==(omega^1));
    std::set<int> unseen;
    for(int i=2;i<64;i++)if(i!=omega && i!=(omega^1))unseen.insert(i);
    while(unseen.size()){
        int q=*unseen.begin();std::set<int> orb={q};bool more=true;
        while(more){
            more=false; auto earlier=orb;
            for(int j:earlier){
                orb.insert(j^1);orb.insert(pow6(j,62));orb.insert(mul6(j,j));
            }
            more=earlier.size()!=orb.size();
        }
        for(int j:orb)unseen.erase(j);
        Space X;
        for(int i=0;i<6;i++)X.put(lin(1<<i));
        W gate=lin(1)&lin(q);
        assert(rot(gate)==(lin(omega)&lin(mul6(q,omega))));
        X.orbit(gate);assert(X.n==9);
        auto b=X.key<9>();W table[512]={};
        for(int i=1;i<512;++i)table[i]=table[i&(i-1)]^b[__builtin_ctz(i)];
        std::set<key12> found;
        Count c;
        for(int i=1;i<512;i++)for(int j=i+1;j<512;j++)if((i^j)>j){
            c.tested++;Space T=X;
            T.orbit(table[i]&table[j]);
            if(T.n==12){c.raw++;found.insert(T.key<12>());}
        }
        assert(c.tested==43435);
        c.unique=found.size();
        for(const auto& w:found)if(finish(w,c))c.hit++;
        std::printf("%d %zu %lld %lld %lld %lld %lld\n",q,orb.size(),c.tested,c.raw,c.unique,c.reachable,c.hit);
        std::fflush(stdout);
    }
    return 0;
}
